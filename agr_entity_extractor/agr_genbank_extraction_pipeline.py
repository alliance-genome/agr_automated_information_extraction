"""Associate genes with references through GenBank/RefSeq accessions (SCRUM-6371).

Pipeline for references that carry a gene "entity extraction needed" job, run
for WB, FB, ZFIN and SGD by default (DEFAULT_MODS; never RGD or MGI per
curator decision on SCRUM-6371):

1. Find GenBank and RefSeq accessions in the main text and each supplement
   (utils.genbank_utils.find_accessions); main text only for MAIN_TEXT_ONLY_MODS.
2. Link each accession to NCBI Gene IDs with NCBI E-utilities, cached on disk.
3. Map the NCBI Gene IDs to the job MOD's Alliance genes through the A-team
   NCBI_Gene cross-references.
4. Send one gene entity tag per gene with source ``abc_genbank_extraction``
   (ECO:0008023, regular expression method).

The gene extraction jobs are owned by the MOD's gene extraction pipeline
(agr_entity_extraction_pipeline_fast.py, or FlyBERT in
bert_entity_extraction/annotation_helper.py for FB), so this pipeline never marks
a job started, done or failed. Run it before that pipeline, which completes the
jobs. Because nothing re-queues a reference after that, a reference this pipeline
could not finish is logged for a re-run with -r. A failure (accessions NCBI could
not resolve, an unreadable MD file, a failed download or tag) makes the pipeline
exit non-zero; a reference with unresolved accessions is not tagged at all. That
exit is a report, not a gate: the job runner should still run the gene extraction
pipeline, or one NCBI outage would stall every MOD's gene extraction. A reference
with no main MD yet is routine (conversion lags behind new jobs), so it is logged
with its own count and re-run command and does not change the exit code.
It sends no negative tags: a paper without accessions says nothing about genes.
"""
import argparse
import logging
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, TextIO, Tuple

from utils.abc_utils import (
    default_data_context_for_mod,
    download_md_files_for_references,
    get_cached_mod_abbreviation_from_id,
    get_tet_source_id,
    load_all_jobs,
    send_entity_tag_to_abc,
)
from utils.ateam_utils import MOD_TAXON_MAPPING, get_alliance_genes_for_ncbi_gene_ids
from utils.genbank_utils import AccessionHit, NcbiAccessionResolver, find_accessions
from utils.md_utils import AllianceMarkdown

logger = logging.getLogger(__name__)

GENE_TOPIC = "ATP:0000005"
JOB_LABEL = "_extraction_job"
SOURCE_METHOD = "abc_genbank_extraction"
SOURCE_DESCRIPTION = ("Alliance extraction pipeline that uses a regular expression to find GenBank and "
                      "RefSeq accessions in references, links them to NCBI Gene IDs and associates the "
                      "matching Alliance genes with the reference")
# "existing data", as every other gene entity tag (ATP:0000335 is the parent term, shown as no value).
DATA_NOVELTY = "ATP:0000334"
MAIN_SOURCE = "main"
# Reason for a reference with no converted main MD yet: logged for a re-run, not a failure.
NO_MAIN_MARKDOWN = "no main Markdown"

DOWNLOAD_DIR = "/data/agr_entity_extraction/to_extract_genbank"
ACCESSION_CACHE_PATH = "/data/agr_entity_extraction/cache/genbank_accession_genes.json"

# A supplement with more accessions than this is a data table (expression
# results, whole-genome lists); tagging every gene in it would swamp curators.
DEFAULT_MAX_ACCESSIONS_PER_SUPPLEMENT = 500
# An accession linked to several genes is a clone, contig or chromosome rather
# than a gene's own sequence.
DEFAULT_MAX_GENES_PER_ACCESSION = 1
# MODs processed when --mod is not given. Curators asked for WB, FB, ZFIN and
# SGD; RGD and MGI do not want these tags.
DEFAULT_MODS = ("WB", "FB", "ZFIN", "SGD")
# MODs whose curators want genes from the main paper only, not supplements.
MAIN_TEXT_ONLY_MODS = frozenset({"SGD"})


@dataclass
class ReferenceHits:
    """Accessions found in one reference, with the files each was found in."""
    hits: Dict[str, AccessionHit] = field(default_factory=dict)
    sources: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    skipped_supplements: List[Tuple[str, int]] = field(default_factory=list)


def read_reference_texts(md_dir: str, curie: str, include_supplements: bool = True) -> List[Tuple[str, str]]:
    """Return [(source, text)] for a reference's main MD and each supplement MD in ``md_dir``.

    ``source`` is "main" or "supp_<N>". Supplements are read one by one so that a hit
    can be traced to its file and a large data table can be skipped on its own.
    With ``include_supplements=False`` only the main MD is returned.
    """
    base = curie.replace(":", "_")
    texts: List[Tuple[str, str]] = []
    main_path = os.path.join(md_dir, f"{base}.md")
    if os.path.exists(main_path):
        texts.append((MAIN_SOURCE, _md_fulltext(main_path)))
    if not include_supplements:
        return texts
    supp_prefix = f"{base}.supp_"
    for fname in sorted(os.listdir(md_dir)):
        if fname.startswith(supp_prefix) and fname.endswith(".md"):
            texts.append((fname[len(base) + 1:-len(".md")], _md_fulltext(os.path.join(md_dir, fname))))
    return texts


def _md_fulltext(path: str) -> str:
    md = AllianceMarkdown()
    md.load_from_file(path)
    return md.get_fulltext() or ""


def collect_reference_hits(texts: List[Tuple[str, str]],
                           max_accessions_per_supplement: int = DEFAULT_MAX_ACCESSIONS_PER_SUPPLEMENT
                           ) -> ReferenceHits:
    ref_hits = ReferenceHits()
    for source, text in texts:
        hits = find_accessions(text)
        if source != MAIN_SOURCE and len(hits) > max_accessions_per_supplement:
            ref_hits.skipped_supplements.append((source, len(hits)))
            continue
        for accession, hit in hits.items():
            merged = ref_hits.hits.get(accession)
            if merged is None:
                ref_hits.hits[accession] = AccessionHit(accession=accession, db=hit.db,
                                                        count=hit.count, has_context=hit.has_context)
            else:
                merged.count += hit.count
                merged.has_context = merged.has_context or hit.has_context
            ref_hits.sources[accession].add(source)
    return ref_hits


def assign_genes(ref_hits: ReferenceHits, accession_genes: Dict[str, List[int]],
                 ncbi_to_alliance: Dict[int, List[str]],
                 max_genes_per_accession: int = DEFAULT_MAX_GENES_PER_ACCESSION) -> Dict[str, List[str]]:
    """Return {Alliance gene curie: [accessions]} for one reference."""
    gene_accessions: Dict[str, List[str]] = defaultdict(list)
    for accession in sorted(ref_hits.hits):
        ncbi_genes = accession_genes.get(accession) or []
        if not ncbi_genes or len(ncbi_genes) > max_genes_per_accession:
            continue
        for ncbi_gene in ncbi_genes:
            for gene_curie in ncbi_to_alliance.get(ncbi_gene, []):
                gene_accessions[gene_curie].append(accession)
    return dict(gene_accessions)


def format_note(accessions: List[str], sources: Dict[str, Set[str]]) -> str:
    parts = []
    for accession in accessions:
        found_in = sources.get(accession, set())
        where = [label for label, present in (("main text", MAIN_SOURCE in found_in),
                                              ("supplement", bool(found_in - {MAIN_SOURCE}))) if present]
        parts.append(f"{accession} ({' and '.join(where)})")
    return "GenBank/RefSeq accession: " + ", ".join(parts)


def find_reference_hits(curies: List[str], md_dir: str,
                        max_accessions_per_supplement: int = DEFAULT_MAX_ACCESSIONS_PER_SUPPLEMENT,
                        include_supplements: bool = True
                        ) -> Tuple[Dict[str, ReferenceHits], Dict[str, str]]:
    """Return ({curie: ReferenceHits} for the references in ``md_dir`` that contain accessions,
    {curie: reason} for the references whose main MD is missing or unreadable)."""
    per_reference: Dict[str, ReferenceHits] = {}
    unread: Dict[str, str] = {}
    for curie in curies:
        try:
            texts = read_reference_texts(md_dir, curie, include_supplements)
        except Exception as exc:
            logger.warning("%s: could not read MD files: %s", curie, exc)
            unread[curie] = f"could not read Markdown: {exc}"
            continue
        if not any(source == MAIN_SOURCE for source, _ in texts):
            unread[curie] = NO_MAIN_MARKDOWN
            continue
        ref_hits = collect_reference_hits(texts, max_accessions_per_supplement)
        for source, n_hits in ref_hits.skipped_supplements:
            logger.info("%s: skipping %s with %d accessions (data table)", curie, source, n_hits)
        if ref_hits.hits:
            per_reference[curie] = ref_hits
    return per_reference, unread


def process_references(mod_abbr: str, curies: List[str], md_dir: str, resolver: NcbiAccessionResolver,
                       test_fh: Optional[TextIO] = None, hits_fh: Optional[TextIO] = None,
                       tet_source_id: Optional[int] = None,
                       max_accessions_per_supplement: int = DEFAULT_MAX_ACCESSIONS_PER_SUPPLEMENT,
                       max_genes_per_accession: int = DEFAULT_MAX_GENES_PER_ACCESSION,
                       include_supplements: bool = True) -> Tuple[int, Dict[str, str]]:
    """Extract and tag genes for references whose MD files are in ``md_dir``.

    Returns (number of gene tags sent or written in test mode, {curie: reason} for
    references to re-run). A reference is listed when its main MD is missing or
    unreadable, when some of its accessions could not be resolved, in which case it is
    not tagged at all, or when the ABC refused or failed to store one of its tags.
    Re-running it with -r is safe: the ABC treats a tag that already exists, with the
    same note, as a duplicate.
    """
    taxon = MOD_TAXON_MAPPING[mod_abbr]
    per_reference, incomplete = find_reference_hits(curies, md_dir, max_accessions_per_supplement,
                                                    include_supplements)
    for curie, reason in sorted(incomplete.items()):
        logger.warning("%s: not read, %s", curie, reason)
    if not per_reference:
        return 0, incomplete

    all_hits: Dict[str, AccessionHit] = {}
    for ref_hits in per_reference.values():
        all_hits.update(ref_hits.hits)
    accession_genes = resolver.resolve(all_hits.values())
    resolver.save_cache()
    for curie, ref_hits in per_reference.items():
        unresolved = sorted(a for a in ref_hits.hits if accession_genes.get(a, None) is None)
        if unresolved:
            incomplete[curie] = "NCBI could not resolve " + ", ".join(unresolved)

    ncbi_gene_ids = {gene_id for genes in accession_genes.values()
                     if genes and len(genes) <= max_genes_per_accession for gene_id in genes}
    ncbi_to_alliance = get_alliance_genes_for_ncbi_gene_ids(ncbi_gene_ids, taxon_curie=taxon)

    n_tags = 0
    data_context = default_data_context_for_mod(mod_abbr, has_entity=True)
    for curie, ref_hits in per_reference.items():
        if curie in incomplete:
            logger.error("%s: not tagged, %s", curie, incomplete[curie])
            continue
        if hits_fh:
            for accession, hit in sorted(ref_hits.hits.items()):
                ncbi_genes = accession_genes.get(accession) or []
                alliance = sorted({g for n in ncbi_genes for g in ncbi_to_alliance.get(n, [])})
                hits_fh.write("\t".join([
                    curie, ",".join(sorted(ref_hits.sources[accession])), accession, hit.db, str(hit.count),
                    str(int(hit.has_context)), ",".join(map(str, ncbi_genes)), ",".join(alliance)]) + "\n")
        gene_accessions = assign_genes(ref_hits, accession_genes, ncbi_to_alliance, max_genes_per_accession)
        failed_genes: List[str] = []
        for gene_curie, accessions in sorted(gene_accessions.items()):
            note = format_note(accessions, ref_hits.sources)
            if test_fh:
                test_fh.write(f"{curie}\t{gene_curie}\t{note}\n")
                n_tags += 1
                continue
            ok = send_entity_tag_to_abc(
                reference_curie=curie,
                species=taxon,
                topic=GENE_TOPIC,
                entity_type=GENE_TOPIC,
                entity=gene_curie,
                tet_source_id=tet_source_id,
                data_novelty=DATA_NOVELTY,
                data_context=data_context,
                note=note,
            )
            if ok:
                n_tags += 1
            else:
                failed_genes.append(gene_curie)
        if failed_genes:
            incomplete[curie] = "failed to send tags for " + ", ".join(failed_genes)
            logger.error("%s: %s", curie, incomplete[curie])
        logger.info("%s: %d accessions, %d genes %s", curie, len(ref_hits.hits), len(gene_accessions),
                    sorted(gene_accessions))
    if test_fh:
        test_fh.flush()
    if hits_fh:
        hits_fh.flush()
    return n_tags, incomplete


def process_mod(mod_abbr: str, curies: List[str], resolver: NcbiAccessionResolver, batch_size: int,
                test_fh: Optional[TextIO] = None, hits_fh: Optional[TextIO] = None, md_dir: Optional[str] = None,
                **limits) -> Dict[str, str]:
    """Process one MOD's references; return {curie: reason} for references to re-run."""
    if mod_abbr not in MOD_TAXON_MAPPING:
        logger.warning("No taxon for MOD %s; skipping %d references", mod_abbr, len(curies))
        return {}
    tet_source_id = None
    if not test_fh:
        tet_source_id = get_tet_source_id(mod_abbreviation=mod_abbr, source_method=SOURCE_METHOD,
                                          source_description=SOURCE_DESCRIPTION)
    include_supplements = mod_abbr not in MAIN_TEXT_ONLY_MODS
    if not include_supplements:
        logger.info("%s: main text only, supplements are not read", mod_abbr)
    if md_dir:
        n_tags, incomplete = process_references(mod_abbr, curies, md_dir, resolver, test_fh, hits_fh,
                                                tet_source_id, include_supplements=include_supplements,
                                                **limits)
        logger.info("%s: %d gene tags from %d references in %s", mod_abbr, n_tags, len(curies), md_dir)
        return incomplete
    incomplete: Dict[str, str] = {}
    for start in range(0, len(curies), batch_size):
        batch = curies[start:start + batch_size]
        if resolver.unavailable:
            incomplete.update((curie, "not processed: NCBI unavailable") for curie in batch)
            continue
        logger.info("%s: batch of %d references (%d remaining)", mod_abbr, len(batch),
                    len(curies) - start - len(batch))
        try:
            os.makedirs(DOWNLOAD_DIR, exist_ok=True)
            for fname in os.listdir(DOWNLOAD_DIR):
                os.remove(os.path.join(DOWNLOAD_DIR, fname))
            download_md_files_for_references(batch, DOWNLOAD_DIR, mod_abbr,
                                             include_supplements=include_supplements)
            n_tags, batch_incomplete = process_references(mod_abbr, batch, DOWNLOAD_DIR, resolver, test_fh,
                                                          hits_fh, tet_source_id,
                                                          include_supplements=include_supplements, **limits)
        except Exception as exc:
            # The gene extraction pipeline completes these jobs next, so record the batch for a re-run.
            logger.exception("%s: batch of %d references failed", mod_abbr, len(batch))
            incomplete.update((curie, f"batch failed: {exc}") for curie in batch)
            continue
        incomplete.update(batch_incomplete)
        logger.info("%s: %d gene tags from this batch", mod_abbr, n_tags)
    return incomplete


def curies_in_md_dir(md_dir: str) -> List[str]:
    return sorted(fname[:-len(".md")].replace("_", ":") for fname in os.listdir(md_dir)
                  if fname.endswith(".md") and ".supp_" not in fname)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Associate genes with references via GenBank/RefSeq accessions")
    parser.add_argument("-m", "--mod", action="append",
                        help="Process these MOD abbreviations instead of the default "
                             f"({', '.join(DEFAULT_MODS)}). Repeatable.")
    parser.add_argument("-r", "--reference-curie", action="append",
                        help="Process these references instead of the job queue (needs exactly one --mod). "
                             "Repeatable or comma-separated.")
    parser.add_argument("--md-dir", metavar="DIR",
                        help="Read <curie>.md and <curie>.supp_<N>.md files from DIR instead of downloading "
                             "(needs exactly one --mod).")
    parser.add_argument("-t", "--test-output", metavar="PATH",
                        help="Write '<curie>\\t<gene>\\t<note>' to PATH and send no tags to ABC.")
    parser.add_argument("--hits-output", metavar="PATH",
                        help="Write every accession hit (curie, sources, accession, db, count, has_context, "
                             "NCBI genes, Alliance genes) to PATH for analysis.")
    parser.add_argument("--cache", default=ACCESSION_CACHE_PATH,
                        help=f"Accession -> NCBI Gene cache file (default: {ACCESSION_CACHE_PATH}).")
    parser.add_argument("--max-accessions-per-supplement", type=int, default=DEFAULT_MAX_ACCESSIONS_PER_SUPPLEMENT)
    parser.add_argument("--max-genes-per-accession", type=int, default=DEFAULT_MAX_GENES_PER_ACCESSION)
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("CLASSIFICATION_BATCH_SIZE", 1000)))
    parser.add_argument("-l", "--log_level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return parser.parse_args()


def mod_curies_to_process(args: argparse.Namespace) -> Dict[str, List[str]]:
    explicit_mods = {m.upper() for m in args.mod} if args.mod else set()
    if args.reference_curie or args.md_dir:
        if len(explicit_mods) != 1:
            raise SystemExit("--reference-curie and --md-dir need exactly one --mod")
        mod_abbr = next(iter(explicit_mods))
        if args.reference_curie:
            curies = [c.strip() for value in args.reference_curie for c in value.split(",") if c.strip()]
        else:
            curies = curies_in_md_dir(args.md_dir)
        return {mod_abbr: curies}

    wanted_mods = explicit_mods or set(DEFAULT_MODS)
    mod_curies: Dict[str, List[str]] = defaultdict(list)
    for (mod_id, topic), jobs in load_all_jobs(JOB_LABEL, args=None).items():
        if topic != GENE_TOPIC:
            continue
        mod_abbr = get_cached_mod_abbreviation_from_id(mod_id).upper()
        if mod_abbr not in wanted_mods:
            continue
        mod_curies[mod_abbr].extend(job["reference_curie"] for job in jobs)
    return {mod_abbr: sorted(set(curies)) for mod_abbr, curies in mod_curies.items()}


def main():
    args = parse_arguments()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stdout,
    )
    mod_curies = mod_curies_to_process(args)
    if not mod_curies:
        logger.warning("No gene extraction jobs matched; exiting.")
        return

    resolver = NcbiAccessionResolver(cache_path=args.cache)
    limits = {"max_accessions_per_supplement": args.max_accessions_per_supplement,
              "max_genes_per_accession": args.max_genes_per_accession}
    test_fh = open(args.test_output, "w", encoding="utf-8") if args.test_output else None
    hits_fh = open(args.hits_output, "w", encoding="utf-8") if args.hits_output else None
    incomplete: Dict[str, Dict[str, str]] = {}
    try:
        for mod_abbr, curies in sorted(mod_curies.items()):
            logger.info("%s: %d references", mod_abbr, len(curies))
            mod_incomplete = process_mod(mod_abbr, curies, resolver, args.batch_size, test_fh=test_fh,
                                         hits_fh=hits_fh, md_dir=args.md_dir, **limits)
            if mod_incomplete:
                incomplete[mod_abbr] = mod_incomplete
    finally:
        for fh in (test_fh, hits_fh):
            if fh:
                fh.close()
    failed = False
    for mod_abbr, refs in sorted(incomplete.items()):
        no_markdown = sorted(curie for curie, reason in refs.items() if reason == NO_MAIN_MARKDOWN)
        if no_markdown:
            logger.warning("%s: %d references have no main Markdown yet; once converted, re-run with: "
                           "--mod %s -r %s", mod_abbr, len(no_markdown), mod_abbr, ",".join(no_markdown))
        failures = {curie: reason for curie, reason in refs.items() if reason != NO_MAIN_MARKDOWN}
        if failures:
            failed = True
            logger.error("%s: %d references not fully tagged; re-run with: --mod %s -r %s", mod_abbr,
                         len(failures), mod_abbr, ",".join(sorted(failures)))
            for curie, reason in sorted(failures.items()):
                logger.error("  %s: %s", curie, reason)
    if failed:
        sys.exit(1)
    logger.info("Finished GenBank/RefSeq gene extraction.")


if __name__ == "__main__":
    main()
