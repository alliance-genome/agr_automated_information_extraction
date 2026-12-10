# Copyright 2023 Charlie Grivaz
#
# Modified: Ian Longden to get data directly form Alliance databases.
#
# This file was part of Fly Base Annotation Helper
#
# Fly Base Annotation Helper is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Fly Base Annotation Helper is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Fly Base Annotation Helper. If not, see <http://www.gnu.org/licenses/>.
import time
import os
import re
import argparse
import configparser
import sys
import logging
import requests
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from retry import retry
from gene_finding import deep_learning, md_fallback
from utils.abc_utils import load_all_jobs, get_tet_source_id, \
    set_job_started, set_job_success, send_entity_tag_to_abc, \
    set_job_failure, set_blue_api_base_url, default_data_context_for_mod
# get_cached_mod_abbreviation_from_id, get_tet_source_id, set_job_started, set_job_success)
# from agr_literature_service.lit_processing.utils.sqlalchemy_utils import create_postgres_session

parser = argparse.ArgumentParser(description='Extract biological entities from documents using Bert model')
parser.add_argument("-l", "--log_level", type=str,
                    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                    default='INFO', help="Set the logging level")
parser.add_argument("-s", "--stage", action="store_true",
                    help="Only run for on stage.", required=False)
parser.add_argument("-f", "--reference_curie", type=str,
                    help="Only run for this reference.", required=False)
parser.add_argument("-t", "--topic", type=str, default='ATP:0000005',
                    help="Only run for this topic.", required=False)
# FB only, and enforced rather than merely defaulted: the taxon below is
# hardcoded to Drosophila and the entities are FBgn identifiers, so another MOD
# was never runnable here. It also matters for data_context (SCRUM-5697) --
# the constants below encode FlyBase's rule, and WB's rule differs.
parser.add_argument("-m", "--mod_abbreviation", type=str,
                    default="FB", choices=["FB"], help="Only run for FB.")
parser.add_argument("-c", "---config_file", type=str,
                    default="/usr/src/app/bert_entity_extraction/config.ini",
                    help="Config file for FlyBert")

args = parser.parse_args()
if args.stage:
    os.environ["ON_PRODUCTION"] = "no"
else:
    os.environ["ON_PRODUCTION"] = "yes"

config_parser = configparser.ConfigParser()
config_parser.read(args.config_file)

logger = logging.getLogger(__name__)
logger.debug(args)

# get pmid to pmcid pickle dictionary
# with open(config_parser.get('PICKLES','PMC_ids_dict'), "rb") as f:
#    pmid_to_pmcid_dict = pickle.load(f)

EXCEPTIONS_PATH = config_parser.get('PATHS', 'exceptions')

# SCRUM-5697 / SCRUM-6815. data_context on the tags this FlyBase pipeline
# creates: FB's entry in the shared per-MOD table, which is ATP:0000405
# experimental data for both shapes (FlyBase asked for it on everything when
# ATP:0000325 was deprecated, and the backfill moved their stored tags to it).
# The two are named separately because the shapes differ for other MODs (WB and
# ZFIN put entities on ATP:0000406); if this pipeline ever serves another MOD,
# look them up per MOD rather than reusing these.
#
# Keeping them in step with the backfill is load-bearing:
# check_for_duplicate_tags filters on every payload field, so a value here that
# disagrees with the stored one turns every re-sent tag into a new row
# instead of a 409.
DATA_CONTEXT_ENTITY_TAG = default_data_context_for_mod('FB', has_entity=True)
DATA_CONTEXT_TOPIC_TAG = default_data_context_for_mod('FB', has_entity=False)


def create_postgres_engine(db):

    """Connect to database."""
    if args.stage:
        server = os.environ.get(f'{db}_HOST', 'literature-dev.cmnnhlso7wdi.us-east-1.rds.amazonaws.com')
    else:
        server = os.environ.get(f'{db}_HOST', 'literature-prod.cmnnhlso7wdi.us-east-1.rds.amazonaws.com')

    user = os.environ.get(f'{db}_USERNAME', 'postgres')
    password = os.environ.get(f'{db}_PASSWORD')
    if not password:
        logger.debug(f"No password for env {db}_PASSWORD")
    port = os.environ.get(f'{db}_PORT', '5432')
    db = os.environ.get(f'{db}_DATABASE', 'literature')

    # Create our SQL Alchemy engine from our environmental variables.
    engine_var = 'postgresql://' + user + ":" + password + '@' + server + ':' + port + '/' + db
    # future=True is recommended for 2.0-style behavior.
    # But referencefile unit test would fail, so removed it.
    engine = create_engine(engine_var)

    return engine


def create_postgres_session(db):

    engine = create_postgres_engine(db)

    # SQLAlchemy 2.0 recommends using 'autocommit=False' explicitly in sessionmaker
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()

    return session


@retry(requests.exceptions.RequestException, delay=30, backoff=2, tries=5)
def fetch_pmc_xml(pmcid: str) -> str:
    """Fetch the PMC article XML via NCBI eutils efetch and write it to
    ``{PATHS.xml}/{pmcid}.nxml``. Returns the path to the written file.

    Raises ``requests.exceptions.RequestException`` after retries on persistent
    failure; the caller should catch and mark the job failed.

    Replaces the retired OA bulk-tar pipeline (see SCRUM-6123). NCBI removed
    ``/pub/pmc/oa_package/`` from ftp.ncbi.nlm.nih.gov; efetch returns the
    article XML directly in a single GET.
    """
    xml_dir = config_parser.get('PATHS', 'xml')
    os.makedirs(xml_dir, exist_ok=True)
    out_path = os.path.join(xml_dir, f"{pmcid}.nxml")
    pmc_id_num = pmcid.removeprefix("PMC")
    params = {"db": "pmc", "id": pmc_id_num}
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        params["api_key"] = api_key
    email = os.environ.get("NCBI_EMAIL")
    if email:
        params["email"] = email
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(response.content)
    # Stay polite to eutils between calls; same param the OA-API path used.
    time.sleep(config_parser.getint('PARAMETERS', 'sleep_time_between_requests'))
    return out_path


def get_ateam_dicts() -> (dict[str, str], dict[str, str]):
    db = create_postgres_session('PERSISTENT_STORE_DB')
    sql = """SELECT DISTINCT be.primaryexternalid, sa.displaytext
        FROM biologicalentity be
        JOIN slotannotation sa ON be.id = sa.singlegene_id
        JOIN ontologyterm ot ON be.taxon_id = ot.id
        WHERE sa.slotannotationtype  in (
            'GeneSymbolSlotAnnotation',
            'GeneSystematicNameSlotAnnotation',
            'GeneFullNameSlotAnnotation',
            'GeneSynonymSlotAnnotation'
        )
        and ot.curie = 'NCBITaxon:7227'"""
    rows = db.execute(text(sql)).all()
    gene_dict = {}

    fbid_to_symbol = {}
    for row in rows:
        # if just a number then ignore
        if re.search(r"^\d+$", row[1]):
            continue
        gene_dict[row[1]] = row[0]
        fbid_to_symbol[row[0]] = row[1]
    return gene_dict, fbid_to_symbol


def get_pmcids_for_references(jobs):
    """Look up pmc_ids for the reference in the jobs."""
    refs = [str(j['reference_id']) for j in jobs]
    ref_to_pmc = {}
    if refs:
        db_session = create_postgres_session('PSQL')
        # NOTE: remove [:2] from sql after testing
        sql = f"""SELECT reference_id, curie
                   FROM cross_reference
                    WHERE curie_prefix = 'PMCID'
                         AND reference_id in ({','.join(refs)})"""
        rs = db_session.execute(text(sql))
        rows = rs.fetchall()
        for row in rows:
            # PMCID:PMC11238292
            pmcid = row[1][6:]
            ref_to_pmc[row[0]] = pmcid
    else:
        logger.debug("No jobs to process")
    return ref_to_pmc


def get_data_from_alliance_db():
    """
    Get jobs to run.
    Get pmc to reference_id for those jobs
    """
    mod_topic_jobs = load_all_jobs("gene_extraction_job", args=args)
    all_jobs = []
    ref_to_pmc = {}
    for (mod_id, topic), mt_jobs in mod_topic_jobs.items():
        logger.debug(f"Loaded {len(mt_jobs)} jobs for mod_id={mod_id} topic={topic}")
        all_jobs.extend(mt_jobs)
        ref_to_pmc.update(get_pmcids_for_references(mt_jobs))
    return all_jobs, ref_to_pmc


def record_no_gene_data(job, ref_id, species, tet_source_id, counters):
    """The paper has no gene data: send the negated topic tag ("no gene data") and mark the
    gene extraction job successful."""
    stat = send_entity_tag_to_abc(
        reference_curie=str(ref_id),
        species=species,
        data_novelty='ATP:0000335',
        data_context=DATA_CONTEXT_TOPIC_TAG,
        topic=job['topic_id'],
        tet_source_id=tet_source_id,
        negated=True)
    if not stat:
        logger.error(f"PROBLEM sending negated job data {job}!!!")
    logger.info(f"Job finished BUT No data. reference_curie={ref_id}")
    if not set_job_success(job):
        logger.error(f"Problem setting to job success {job}!!!")
        counters["job_status_set_failed"] += 1


def main():  # noqa C901
    # Configure logging FIRST, before anything else can install handlers.
    # force=True wins over any prior basicConfig() call from imported modules.
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stdout,
        force=True,
    )
    # urllib3 logs every request URL at DEBUG, query string included, so a --log_level DEBUG
    # run would write NCBI_API_KEY and NCBI_EMAIL from the efetch call into the log.
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    # Probes prove which source file is running and that logging is alive.
    print(f"[PROBE] annotation_helper.py running from {__file__}", flush=True)
    print(f"[PROBE] args = {args}", flush=True)
    logger.info("annotation_helper starting (log_level=%s)", args.log_level)
    logger.debug("annotation_helper DEBUG-level test message")

    if args.stage:
        set_blue_api_base_url("https://stage-literature-rest.alliancegenome.org")
        os.environ['ABC_API_SERVER'] = "https://stage-literature-rest.alliancegenome.org"

    counters = {
        "jobs_loaded": 0, "no_pmcid": 0, "xml_fetch_failed": 0,
        # SCRUM-7052: no-PMCID papers read from Markdown, and why the others could not be
        "md_fallback": 0, md_fallback.NO_MD: 0, md_fallback.UNREADABLE_MD: 0, md_fallback.FEW_ITALICS: 0,
        "no_candidates": 0, "no_nxml": 0,
        "matches_high": 0, "matches_medium": 0, "matches_low": 0,
        "tet_upload_failed": 0, "job_status_set_failed": 0,
    }

    jobs, ref_to_pmc = get_data_from_alliance_db()
    counters["jobs_loaded"] = len(jobs)
    logger.info(f"Number of jobs: {len(jobs)}")
    if not jobs:
        logger.warning(
            "No jobs returned from ABC for mod_abbreviation=%s topic=%s; nothing to do.",
            args.mod_abbreviation, args.topic,
        )

    gene_dict, fbid_to_symbol = get_ateam_dicts()
    logger.debug(f"gene_dict has {len(gene_dict)} keys")
    if gene_dict:
        key = list(gene_dict.keys())[0]
        logger.debug(f"gene_dict Example: key -> {key} {gene_dict[key]}")
    logger.debug(f"fbid_to_symbol has {len(fbid_to_symbol)} keys")
    if fbid_to_symbol:
        key = list(fbid_to_symbol.keys())[0]
        logger.debug(f"fbid Exmaple: key -> {key} {fbid_to_symbol[key]}")

    if config_parser.getboolean('PARAMETERS', 'use_deep_learning'):
        deep_learning.initialize(config_parser.get('PATHS', 'deep_learning_model'))

    tet_source_id = get_tet_source_id(
        mod_abbreviation=args.mod_abbreviation,
        source_method="abc_entity_extractor",
        source_description="Alliance entity extraction pipeline using machine learning "
                           "to identify papers of interest for curation data types")
    # If we do other mods this will need changing to a look up
    species = 'NCBITaxon:7227'
    for job_num, job in enumerate(jobs, start=1):
        logger.info(f"Job {job_num}/{len(jobs)}: reference_id={job['reference_id']} "
                    f"job_id={job['reference_workflow_tag_id']}")
        logger.debug(f"Start Job {job}")
        if not set_job_started(job):
            logger.error(f"Problem setting to job started {job}!!!")
            counters["job_status_set_failed"] += 1
        ref_id = job['reference_id']
        job_start = time.monotonic()
        abstract = None
        if ref_id in ref_to_pmc:
            pmcid = ref_to_pmc[ref_id]
            label = f"pmcid={pmcid}"
            logger.debug(f"pmcid -> {pmcid} job_id-> {job['reference_workflow_tag_id']} ref_id -> {ref_id}")
            try:
                paper_path = fetch_pmc_xml(pmcid)
            except requests.exceptions.RequestException as e:
                logger.warning(f"efetch failed for pmcid={pmcid} after retries: {e}")
                counters["xml_fetch_failed"] += 1
                if not set_job_failure(job):
                    logger.error(f"Problem setting to job failure {job}!!!")
                    counters["job_status_set_failed"] += 1
                continue
        else:
            # SCRUM-7052: no PMCID, so no nXML: read the ABC's Markdown of the main PDF instead.
            md_paper, reason = md_fallback.markdown_for_reference(
                str(ref_id), config_parser.get('PATHS', 'xml'), args.mod_abbreviation)
            if md_paper is None and reason == md_fallback.FEW_ITALICS:
                # SCRUM-7052: the paper has (next to) no italics, so FlyBERT has no gene names to
                # read: no gene data, as for a paper with no gene candidates, not a failure.
                logger.info(f"No PMCID for reference {ref_id} and its Markdown has too few italics: "
                            f"no gene data")
                counters[reason] += 1
                record_no_gene_data(job, ref_id, species, tet_source_id, counters)
                continue
            if md_paper is None:
                logger.info(f"job failed NO PMCID for reference: {ref_id} and job: "
                            f"{job['reference_workflow_tag_id']} (Markdown: {reason})")
                counters["no_pmcid"] += 1
                counters[reason] += 1
                if not set_job_failure(job):
                    logger.error(f"Problem setting to job failed {job}!!!")
                    counters["job_status_set_failed"] += 1
                continue
            counters["md_fallback"] += 1
            label = f"markdown ref={ref_id}"
            paper_path = md_paper.path
            abstract = md_paper.abstract
            logger.info(f"No PMCID for reference {ref_id}: reading its Markdown "
                        f"({md_paper.italics_per_1000_words:.1f} italics per 1,000 words)")

        try:
            results, status = deep_learning.get_genes_with_dl(
                paper_path,
                gene_dict, fbid_to_symbol, EXCEPTIONS_PATH, abstract=abstract)
            logger.info(f"{label}: {len(results)} genes scored in "
                        f"{time.monotonic() - job_start:.1f}s (download and model)")
            if results:
                okay = True
                for fbgn in results:
                    confidence_level = 'LOW'
                    if results[fbgn] > 0.7:
                        confidence_level = 'HIGH'
                        counters["matches_high"] += 1
                    elif results[fbgn] > 0.5:
                        confidence_level = 'MEDIUM'
                        counters["matches_medium"] += 1
                    else:
                        counters["matches_low"] += 1
                    logger.info(f"MATCH: reference_curie={ref_id}, entity={fbgn}, "
                                f"confidence_score={round(results[fbgn], 2)}, "
                                f"confidence_level={confidence_level}")
                    try:
                        stat = send_entity_tag_to_abc(
                            reference_curie=str(ref_id),
                            species=species,
                            data_novelty='ATP:0000334',
                            data_context=DATA_CONTEXT_ENTITY_TAG,
                            topic=job['topic_id'],
                            tet_source_id=tet_source_id,
                            entity_type=job['topic_id'],
                            entity=fbgn,
                            confidence_score=round(results[fbgn], 2),
                            confidence_level=confidence_level)
                        if not stat:
                            logger.debug(f"""reference_curie={str(ref_id)},
                            species={species},
                            topic={job['topic_id']},
                            entity_type={job['topic_id']},
                            entity={fbgn},
                            confidence_score={round(results[fbgn], 2)},
                            confidence_level={confidence_level},
                            tet_source_id={tet_source_id}""")
                            okay = False
                            counters["tet_upload_failed"] += 1
                    except Exception:
                        okay = False
                        counters["tet_upload_failed"] += 1
                        logger.exception(f"Problem sending entity tag to abc for {label} ref={ref_id}")
                if okay:
                    logger.info("Finished successfully but with results :-)")
                    if not set_job_success(job):
                        logger.error(f"Problem setting to job success {job}!!!")
                        counters["job_status_set_failed"] += 1
            else:
                if status == 0:
                    counters["no_candidates"] += 1
                    record_no_gene_data(job, ref_id, species, tet_source_id, counters)
                else:
                    counters["no_nxml"] += 1
                    logger.info(f"job failed NO readable paper for {label}")
                    if not set_job_failure(job):
                        logger.error(f"Problem setting to job failure {job}!!!")
                        counters["job_status_set_failed"] += 1
            if config_parser.getboolean('PARAMETERS', 'remove_files'):
                md_fallback.remove_file(paper_path)
        except Exception:
            logger.exception(f"job failed during deep_learning for {label} ref={ref_id}")
            if not set_job_failure(job):
                logger.error(f"Problem setting to job failure {job}!!!")
                counters["job_status_set_failed"] += 1

    logger.info("RUN SUMMARY: %s", counters)


if __name__ == '__main__':
    main()
