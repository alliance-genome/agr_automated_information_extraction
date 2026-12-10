"""Find GenBank/RefSeq accessions in text and resolve them to NCBI Gene IDs.

Used by the MOD-agnostic GenBank extraction pipeline (SCRUM-6371): accessions
found in a paper's full text and supplements are linked to NCBI Gene IDs via
NCBI E-utilities, and the pipeline then maps those IDs to Alliance genes through
the A-team NCBI_Gene cross-references.

Accession formats follow NCBI's documentation
(https://www.ncbi.nlm.nih.gov/genbank/acc_prefix/ and the RefSeq prefix table).
The GenBank formats are short letter+digit strings that also match UniProt
accessions, GEO/SRA identifiers, WormBase non-elegans gene IDs, grant numbers and
catalog numbers, so a regex hit is only a candidate: it becomes a gene only when
NCBI links it to exactly one gene and that gene is an Alliance gene for the MOD.
"""
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

import requests

logger = logging.getLogger(__name__)

# RefSeq: a two-letter prefix, an underscore and 6 or 9 digits. Only the
# gene-level prefixes are kept; NC_/NT_/NW_/AC_ (chromosomes, contigs) link to
# many genes and WP_ (non-redundant prokaryotic protein) has no gene.
REFSEQ_NUCLEOTIDE_PREFIXES = ("NM", "NR", "XM", "XR", "NG")
REFSEQ_PROTEIN_PREFIXES = ("NP", "XP", "YP", "AP")
REFSEQ_RE = re.compile(
    r'(?<![A-Za-z0-9])'
    r'((?:' + '|'.join(REFSEQ_NUCLEOTIDE_PREFIXES + REFSEQ_PROTEIN_PREFIXES) + r')_\d{6,9})'
    r'(?:\.\d+)?'
    r'(?![A-Za-z0-9])'
)

# INSDC (GenBank/ENA/DDBJ). Boundaries allow "_" because the converted Markdown
# keeps underscore italics (e.g. "_AF123456_").
GENBANK_NUCLEOTIDE_RE = r'[A-Z]\d{5}|[A-Z]{2}\d{6}|[A-Z]{2}\d{8}|[A-Z]{4}\d{8,10}|[A-Z]{6}\d{9,11}'
GENBANK_PROTEIN_RE = r'[A-Z]{3}\d{5}|[A-Z]{3}\d{7}'
GENBANK_RE = re.compile(
    r'(?<![A-Za-z0-9.\-])'
    r'(' + GENBANK_NUCLEOTIDE_RE + '|' + GENBANK_PROTEIN_RE + r')'
    r'(?:\.\d+)?'
    r'(?![A-Za-z0-9\-])'
)
_GENBANK_PROTEIN_FULL_RE = re.compile(GENBANK_PROTEIN_RE)

# INSDC never assigns O, P or Q as a one-letter prefix; those are UniProt.
_UNIPROT_LIKE_RE = re.compile(r'[OPQ]\d{5}')
# WGS master records (all-zero sequence number) describe a whole assembly.
_WGS_MASTER_RE = re.compile(r'[A-Z]{4,6}\d{2}0{6,}')
# Identifiers with an accession shape that are not INSDC sequences: GEO, SRA/ENA
# runs and studies, WormBase gene and protein IDs for other nematodes (CBG12345,
# CBP12345, ...) and B. subtilis knockout strains (BKK12345). CCD is NOT here:
# CCD65109 is a real INSDC protein accession for a C. elegans gene.
NON_INSDC_PREFIXES = frozenset({
    "GSE", "GSM", "GPL", "GDS",
    "SRR", "SRX", "SRP", "SRS", "ERR", "ERX", "ERP", "ERS", "DRR", "DRX", "DRP",
    "CBG", "CBN", "CBP", "CJA", "CRE", "PPA", "BKK",
})

# Allele and insertion names are superscripts glued to a gene symbol, written
# "vkg[G00454]", "vkg<sup>G00454</sup>" or "vkg^G00454^" in the converted
# Markdown. G00454 is a protein-trap line, but also an old GenBank record that
# NCBI links to an unrelated gene, so a hit in that position is not an accession.
_ALLELE_OPEN_RE = re.compile(r'[A-Za-z0-9)\-](?:\[|<sup>|\^)$')
_ALLELE_CLOSE = ("]", "</sup>", "^")

# Words that, near a hit, show the author meant a sequence accession.
CONTEXT_RE = re.compile(r'GenBank|EMBL|DDBJ|\bENA\b|accession|\bAcc\.|RefSeq|NCBI', re.IGNORECASE)
CONTEXT_WINDOW = 150

EUTILS_ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
EUTILS_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
# Gene IDs kept per nucleotide accession; more than one already means "several genes".
ESEARCH_RETMAX = 20
# Bump when the way an accession is resolved changes, so older cache entries are ignored.
CACHE_VERSION = 2


@dataclass
class AccessionHit:
    accession: str          # unversioned, e.g. "NM_013646"
    db: str                 # NCBI database to link from: "nuccore" or "protein"
    count: int = 0
    has_context: bool = False


def accession_db(accession: str) -> str:
    """Return the NCBI database ("nuccore" or "protein") an accession belongs to."""
    if "_" in accession:
        return "protein" if accession.split("_", 1)[0] in REFSEQ_PROTEIN_PREFIXES else "nuccore"
    return "protein" if _GENBANK_PROTEIN_FULL_RE.fullmatch(accession) else "nuccore"


def _is_excluded_genbank(accession: str) -> bool:
    return (
        bool(_UNIPROT_LIKE_RE.fullmatch(accession))
        or bool(_WGS_MASTER_RE.fullmatch(accession))
        or accession[:3] in NON_INSDC_PREFIXES
    )


def _is_allele_name(text: str, start: int, end: int) -> bool:
    """True when text[start:end] is a superscript allele name such as "vkg[G00454]"."""
    return bool(_ALLELE_OPEN_RE.search(text[max(0, start - 6):start])) and text.startswith(_ALLELE_CLOSE, end)


def find_accessions(text: str) -> Dict[str, AccessionHit]:
    """Return every candidate accession in ``text``, keyed by unversioned accession.

    Hits written as allele superscripts (``vkg[G00454]``) are skipped.

    ``has_context`` is True when any occurrence has an accession keyword
    (GenBank, RefSeq, accession, ...) within CONTEXT_WINDOW characters.
    """
    hits: Dict[str, AccessionHit] = {}
    if not text:
        return hits
    for regex in (REFSEQ_RE, GENBANK_RE):
        for match in regex.finditer(text):
            accession = match.group(1)
            if regex is GENBANK_RE and _is_excluded_genbank(accession):
                continue
            if _is_allele_name(text, match.start(), match.end()):
                continue
            hit = hits.get(accession)
            if hit is None:
                hit = hits[accession] = AccessionHit(accession=accession, db=accession_db(accession))
            hit.count += 1
            if not hit.has_context:
                window = text[max(0, match.start() - CONTEXT_WINDOW): match.end() + CONTEXT_WINDOW]
                hit.has_context = bool(CONTEXT_RE.search(window))
    return hits


@dataclass
class NcbiAccessionResolver:
    """Resolve accessions to NCBI Gene IDs with E-utilities, with an on-disk cache.

    Protein accessions use elink protein -> gene. Each accession is sent as its own
    ``id`` parameter, so elink returns one linkset per accession in request order (a
    comma-separated id list would merge all links into one set). Accessions NCBI does
    not know come back as an empty linkset and are cached as having no gene.

    Nucleotide accessions use esearch on the gene database ("<acc>[nucleotide
    accession]"), one request per accession. Since late 2026 elink nuccore -> gene
    returns no links at all, for RefSeq and GenBank alike, although acheck still lists
    nuccore_gene; esearch returns the same genes elink used to.
    """
    cache_path: Optional[str] = None
    batch_size: int = 50
    cache_ttl_days: int = 90
    # NCBI answered but its reply cannot be matched to the accession (esearch without
    # an idlist, elink echoing an id that is neither form of the request, e.g. a
    # replaced accession). Retrying would give the same answer every run and hold
    # the reference back for good, so it counts as "no gene" and is retried after
    # this many days.
    unmatched_ttl_days: int = 7
    api_key: Optional[str] = field(default_factory=lambda: os.environ.get("NCBI_API_KEY"))
    timeout: float = 60.0
    retries: int = 3
    # After this many failed requests in a row NCBI is treated as down: no more
    # requests are made this run, so an outage fails fast instead of splitting
    # every batch down to single accessions.
    max_consecutive_failures: int = 3
    _cache: Dict[str, dict] = field(default_factory=dict, init=False, repr=False)
    _last_request: float = field(default=0.0, init=False, repr=False)
    _consecutive_failures: int = field(default=0, init=False, repr=False)
    _unmatched: Set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self):
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            except (OSError, ValueError) as exc:
                logger.warning("Ignoring unreadable accession cache %s: %s", self.cache_path, exc)

    def save_cache(self):
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp_path = self.cache_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(self._cache, fh)
        os.replace(tmp_path, self.cache_path)

    def _cached(self, accession: str) -> Optional[List[int]]:
        entry = self._cache.get(accession)
        if (entry is None or entry.get("v") != CACHE_VERSION
                or time.time() - entry["t"] > entry.get("ttl_days", self.cache_ttl_days) * 86400):
            return None
        return entry["genes"]

    @property
    def unavailable(self) -> bool:
        """True once NCBI has failed max_consecutive_failures requests in a row."""
        return self._consecutive_failures >= self.max_consecutive_failures

    def resolve(self, hits: Iterable[AccessionHit]) -> Dict[str, Optional[List[int]]]:
        """Return {accession: [NCBI Gene IDs]} for every hit.

        An empty list means NCBI links the accession to no gene, or answered with a
        reply that cannot be matched to it (cached for unmatched_ttl_days only).
        ``None`` means it could not be resolved (request failed or NCBI unavailable);
        such accessions are not cached, and the caller must not treat them as having
        no gene.
        """
        result: Dict[str, Optional[List[int]]] = {}
        to_fetch: Dict[str, List[str]] = {"nuccore": [], "protein": []}
        for hit in hits:
            cached = self._cached(hit.accession)
            if cached is not None:
                result[hit.accession] = cached
            elif hit.accession not in to_fetch[hit.db]:
                to_fetch[hit.db].append(hit.accession)
        for db, accessions in to_fetch.items():
            for start in range(0, len(accessions), self.batch_size):
                batch = accessions[start:start + self.batch_size]
                if db == "nuccore":
                    fetched = self._esearch_nucleotide(batch)
                else:
                    fetched = self._elink_splitting(db, batch)
                now = time.time()
                for accession in batch:
                    genes = fetched.get(accession)
                    entry = {"genes": genes, "t": now, "v": CACHE_VERSION}
                    if genes is None and accession in self._unmatched:
                        self._unmatched.discard(accession)
                        logger.warning("NCBI gave no usable answer for %s; treating it as having no gene "
                                       "for %d days", accession, self.unmatched_ttl_days)
                        genes = entry["genes"] = []
                        entry["ttl_days"] = self.unmatched_ttl_days
                    if genes is None:
                        # Not resolved: leave uncached and report it as unknown, not as "no gene".
                        result[accession] = None
                        continue
                    self._cache[accession] = entry
                    result[accession] = genes
        return result

    def _throttle(self):
        min_interval = 0.11 if self.api_key else 0.35
        wait = self._last_request + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.time()

    def _elink_splitting(self, db: str, accessions: List[str]) -> Dict[str, List[int]]:
        """Like _elink, but split a batch that keeps failing in half and retry each half.

        NCBI dropped the connection ("Connection broken: InvalidChunkLength") on about
        one in six 200-accession batches, all retries included, and on none of the
        50-accession batches over the same 9,346 accessions. Splitting keeps a batch that
        still fails from losing every accession in it. Once NCBI counts as unavailable
        (see max_consecutive_failures) nothing more is requested, so an outage does not
        turn into ~2n requests per batch. Accessions missing from the result are unresolved.
        """
        if self.unavailable:
            return {}
        fetched = self._elink(db, accessions)
        if fetched is not None:
            return fetched
        if len(accessions) == 1:
            logger.error("elink %s could not resolve %s", db, accessions[0])
            return {}
        middle = len(accessions) // 2
        fetched = self._elink_splitting(db, accessions[:middle])
        fetched.update(self._elink_splitting(db, accessions[middle:]))
        return fetched

    def _esearch_nucleotide(self, accessions: List[str]) -> Dict[str, List[int]]:
        """Return {accession: [gene IDs]} via esearch; accessions that failed are left out."""
        fetched: Dict[str, List[int]] = {}
        for accession in accessions:
            if self.unavailable:
                break
            params = [("db", "gene"), ("term", nucleotide_esearch_term(accession)),
                      ("retmode", "json"), ("retmax", str(ESEARCH_RETMAX))]
            payload = self._request(EUTILS_ESEARCH_URL, params, f"esearch {accession}")
            if payload is None:
                continue
            result = payload.get("esearchresult")
            if not isinstance(result, dict) or "idlist" not in result:
                logger.warning("esearch %s: unexpected response %s", accession, str(payload)[:200])
                self._unmatched.add(accession)
                continue
            fetched[accession] = sorted(int(gene_id) for gene_id in result["idlist"])
        return fetched

    def _request(self, url: str, params: List[tuple], what: str) -> Optional[dict]:
        """POST ``params`` to an E-utilities endpoint; return the JSON payload, or None if it failed."""
        if self.api_key:
            params = params + [("api_key", self.api_key)]
        for attempt in range(1, self.retries + 1):
            self._throttle()
            try:
                response = requests.post(url, data=params, timeout=self.timeout)
                response.raise_for_status()
                # NCBI error messages can carry raw control characters.
                payload = json.loads(re.sub(r'[\x00-\x1f]', ' ', response.text))
                self._consecutive_failures = 0
                return payload
            except (requests.RequestException, ValueError) as exc:
                logger.warning("%s failed (attempt %d/%d): %s", what, attempt, self.retries, exc)
                if attempt < self.retries:
                    time.sleep(attempt * 2)
        self._consecutive_failures += 1
        logger.warning("%s failed after %d attempts", what, self.retries)
        if self.unavailable:
            logger.error("NCBI failed %d requests in a row; making no more requests this run",
                         self._consecutive_failures)
        return None

    def _elink(self, db: str, accessions: List[str]) -> Optional[Dict[str, List[int]]]:
        """Return {accession: [gene IDs]} for one batch, or None if the request failed."""
        params = [("dbfrom", db), ("db", "gene"), ("idtype", "acc"), ("retmode", "json")]
        params.extend(("id", accession) for accession in accessions)
        payload = self._request(EUTILS_ELINK_URL, params, f"elink {db} batch of {len(accessions)}")
        if payload is None:
            return None
        fetched = parse_elink_linksets(accessions, payload.get("linksets", []))
        self._unmatched.update(a for a in accessions if a not in fetched)
        return fetched


def nucleotide_esearch_term(accession: str) -> str:
    """esearch term for a nucleotide accession.

    A RefSeq accession written without its underscore ("XM683987") has a GenBank
    shape; esearch only finds it as "XM_683987", so both forms are searched.
    """
    term = f"{accession}[nucleotide accession]"
    if "_" not in accession and accession[:2] in REFSEQ_NUCLEOTIDE_PREFIXES:
        term += f" OR {accession[:2]}_{accession[2:]}[nucleotide accession]"
    return term


def parse_elink_linksets(accessions: List[str], linksets: List[dict]) -> Dict[str, List[int]]:
    """Map elink linksets back to the requested accessions.

    Linksets come back in request order. A known accession echoes its versioned
    id ("NM_013646.3"), which is checked against the request; an unknown one has
    an empty ``ids`` list and an error, and is matched by position. The check
    ignores underscores, because a RefSeq accession written without one
    ("XM683987") is echoed in its RefSeq form ("XM_683987.7").
    """
    result: Dict[str, List[int]] = {}
    if len(linksets) != len(accessions):
        logger.warning("elink returned %d linksets for %d accessions; matching by id only",
                       len(linksets), len(accessions))
    requested = {accession.replace("_", ""): accession for accession in accessions}
    for position, linkset in enumerate(linksets):
        ids = linkset.get("ids") or []
        if ids:
            accession = requested.get(str(ids[0]).split(".", 1)[0].replace("_", ""))
            if accession is None:
                continue
        elif len(linksets) == len(accessions):
            accession = accessions[position]
        else:
            continue
        genes: List[int] = []
        for linksetdb in linkset.get("linksetdbs") or []:
            if linksetdb.get("dbto") == "gene" and not linksetdb.get("ERROR"):
                genes.extend(int(gene_id) for gene_id in linksetdb.get("links") or [])
        result[accession] = sorted(set(genes))
    # When the linksets cannot be lined up with the request, accessions that were
    # not matched by id are left out; the resolver caches them as having no gene
    # for unmatched_ttl_days only, so they are retried later.
    return result
