import json
from unittest.mock import MagicMock, patch

import pytest

from utils.genbank_utils import (
    AccessionHit,
    NcbiAccessionResolver,
    accession_db,
    find_accessions,
    nucleotide_esearch_term,
    parse_elink_linksets,
)


@pytest.mark.parametrize("text, expected", [
    ("GenBank accession no. AF123456.1", "AF123456"),
    ("isoform a, NP_497054.2)", "NP_497054"),
    ("(refseq ID: NM_014671.1) showing", "NM_014671"),
    ("U12345", "U12345"),
    ("under accession number LC424332.", "LC424332"),
    ("CAA12345.1, AAO16387.1", "CAA12345"),
    ("GLB-6 (CCD65109)", "CCD65109"),
    ("| *unc-22* | **AF123456** |", "AF123456"),
    ("daf-2 _NM_001256799.2_", "NM_001256799"),
    ("PP738530 for RNA2", "PP738530"),
    ("AAAA01000001", "AAAA01000001"),
    ("cloned into pUAST [AF123456]", "AF123456"),   # bracketed, but not glued to a symbol
    ("GenBank: [AF123456]", "AF123456"),
])
def test_find_accessions_matches_accession_formats(text, expected):
    assert expected in find_accessions(text)


@pytest.mark.parametrize("text", [
    "grant R01GM123456",            # letters glued to a grant prefix
    "NIH P40OD010440",
    "ZDB-GENE-000101-1",
    "pNM_0012345",                  # RefSeq prefix inside a word
    "NM_0012345678901",             # too many digits
    "UniProt P12345 and Q9Y2X3",    # UniProt, not INSDC
    "GEO GSE128746, GSM3684366",    # GEO series and samples
    "SRA SRR1234567",
    "C. briggsae CBG12345 and PPA01234",  # WormBase non-elegans gene IDs
    "Strain name: BKK00100; Gene deletion: dacA",  # B. subtilis knockout strain
    "WGS project MOLV00000000.1",   # WGS master record
    "NC_003279.8 chromosome I",     # chromosome-level RefSeq
    "WP_000000001",                 # prokaryotic protein, no gene
    "strain N2",
    "p.A123456",                    # protein change notation
    "*y[1] w[*]; P{w[+mC] = PTT-un}vkg[G00454]* (BDSC 98434)",  # FlyBase insertion allele
    "vkg<sup>G00454</sup> flies",   # allele as HTML superscript
    "vkg^G00454^ flies",            # allele as Markdown superscript
])
def test_find_accessions_rejects_non_accessions(text):
    assert find_accessions(text) == {}


def test_find_accessions_strips_version_counts_and_context():
    text = ("Sequences were deposited in GenBank (AF123456.1). " + "x " * 200
            + "AF123456 again and BC058269 without any keyword nearby.")
    hits = find_accessions(text)
    assert hits["AF123456"].count == 2
    assert hits["AF123456"].has_context is True
    assert hits["BC058269"].has_context is False


@pytest.mark.parametrize("accession, db", [
    ("NM_013646", "nuccore"), ("NR_001234", "nuccore"), ("NG_012345", "nuccore"),
    ("NP_497054", "protein"), ("XP_005161234", "protein"),
    ("AF123456", "nuccore"), ("U12345", "nuccore"), ("AAAA01000001", "nuccore"),
    ("CAA12345", "protein"), ("AAO1638700", "protein"),
])
def test_accession_db(accession, db):
    assert accession_db(accession) == db


def test_parse_elink_linksets_matches_by_echoed_id_and_position():
    accessions = ["AK159011", "ZZ999999", "BX571857", "NM_013646"]
    linksets = [
        {"ids": ["AK159011.1"], "linksetdbs": [{"dbto": "gene", "links": ["225998"]}]},
        {"ids": [], "linksetdbs": [{"dbto": "gene", "ERROR": "exception"}], "ERROR": "BLOB ID IS NOT IMPLEMENTED"},
        {"ids": ["BX571857.1"]},
        {"ids": ["NM_013646.3"], "linksetdbs": [{"dbto": "gene", "links": ["19883", "19883"]}]},
    ]
    assert parse_elink_linksets(accessions, linksets) == {
        "AK159011": [225998], "ZZ999999": [], "BX571857": [], "NM_013646": [19883]}


def test_parse_elink_linksets_matches_refseq_written_without_underscore():
    """Authors write "XM683987"; NCBI resolves it and echoes "XM_683987.7"."""
    accessions = ["XM683987", "AF123456"]
    linksets = [{"ids": ["XM_683987.7"], "linksetdbs": [{"dbto": "gene", "links": ["559181"]}]},
                {"ids": ["AF123456.1"], "linksetdbs": [{"dbto": "gene", "links": ["769693"]}]}]
    assert parse_elink_linksets(accessions, linksets) == {"XM683987": [559181], "AF123456": [769693]}
    # also when the counts differ and matching is by id only
    expected = {"XM683987": [559181], "AF123456": [769693]}
    assert parse_elink_linksets(accessions + ["AF999999"], linksets) == expected


def test_parse_elink_linksets_leaves_unmatched_out_when_counts_differ():
    accessions = ["AK159011", "ZZ999999"]
    linksets = [{"ids": ["AK159011.1"], "linksetdbs": [{"dbto": "gene", "links": ["225998"]}]}]
    assert parse_elink_linksets(accessions, linksets) == {"AK159011": [225998]}


def _elink_response(linksets):
    response = MagicMock()
    response.text = json.dumps({"linksets": linksets})
    response.raise_for_status.return_value = None
    return response


def _esearch_response(gene_ids):
    response = MagicMock()
    response.text = json.dumps({"esearchresult": {"count": str(len(gene_ids)), "idlist": [str(g) for g in gene_ids]}})
    response.raise_for_status.return_value = None
    return response


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_routes_by_db_and_caches(mock_post, _sleep, tmp_path):
    """Nucleotide accessions go to esearch (elink nuccore -> gene returns nothing); proteins to elink."""
    def fake_post(url, data, timeout):
        params = dict(data)
        if url.endswith("esearch.fcgi"):
            assert params["db"] == "gene" and params["term"] == "NM_013646[nucleotide accession]"
            return _esearch_response([19883])
        assert params["dbfrom"] == "protein"
        assert [v for k, v in data if k == "id"] == ["NP_497054"]
        return _elink_response([{"ids": ["NP_497054.2"], "linksetdbs": [{"dbto": "gene", "links": ["175410"]}]}])

    mock_post.side_effect = fake_post
    cache_path = str(tmp_path / "cache.json")
    resolver = NcbiAccessionResolver(cache_path=cache_path, api_key=None)
    hits = [AccessionHit("NM_013646", "nuccore"), AccessionHit("NP_497054", "protein")]
    assert resolver.resolve(hits) == {"NM_013646": [19883], "NP_497054": [175410]}
    resolver.save_cache()
    assert mock_post.call_count == 2

    mock_post.reset_mock()
    cached = NcbiAccessionResolver(cache_path=cache_path, api_key=None)
    assert cached.resolve(hits) == {"NM_013646": [19883], "NP_497054": [175410]}
    mock_post.assert_not_called()


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_esearch_keeps_several_genes_and_unknown_accessions(mock_post, _sleep):
    gene_ids = {"AC010336": [1994, 5609, 10469], "ZZ999999": []}
    mock_post.side_effect = lambda url, data, timeout: _esearch_response(
        gene_ids[dict(data)["term"].split("[")[0]])
    resolver = NcbiAccessionResolver(cache_path=None, api_key=None)
    result = resolver.resolve([AccessionHit("AC010336", "nuccore"), AccessionHit("ZZ999999", "nuccore")])
    assert result == {"AC010336": [1994, 5609, 10469], "ZZ999999": []}


@patch("utils.genbank_utils.requests.post")
def test_resolver_ignores_cache_entries_from_an_older_version(mock_post, tmp_path):
    """Entries cached while elink nuccore -> gene returned nothing must not be trusted as "no gene"."""
    import time
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({"NM_013646": {"genes": [], "t": time.time()}}))
    mock_post.return_value = _esearch_response([19883])
    resolver = NcbiAccessionResolver(cache_path=str(cache_path), api_key=None)
    assert resolver.resolve([AccessionHit("NM_013646", "nuccore")]) == {"NM_013646": [19883]}
    mock_post.assert_called_once()


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_does_not_cache_failed_requests(mock_post, _sleep, tmp_path):
    import requests
    mock_post.side_effect = requests.ConnectionError("down")
    resolver = NcbiAccessionResolver(cache_path=str(tmp_path / "cache.json"), api_key=None, retries=2)
    assert resolver.resolve([AccessionHit("NM_013646", "nuccore"),
                             AccessionHit("NP_497054", "protein")]) == {"NM_013646": None, "NP_497054": None}
    assert resolver._cached("NM_013646") is None
    assert resolver._cached("NP_497054") is None


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_caches_unmatchable_answers_as_no_gene_for_a_short_time(mock_post, _sleep, tmp_path):
    """NCBI answered, but not usably: retrying every run would hold the reference back for good."""
    import time

    def fake_post(url, data, timeout):
        if url.endswith("esearch.fcgi"):
            response = MagicMock()
            response.text = json.dumps({"esearchresult": {"ERROR": "Invalid query"}})   # no idlist
            return response
        # elink echoes a replaced accession that matches neither form of the request
        return _elink_response([{"ids": ["NP_999999.1"], "linksetdbs": [{"dbto": "gene", "links": ["1"]}]}])

    mock_post.side_effect = fake_post
    resolver = NcbiAccessionResolver(cache_path=str(tmp_path / "cache.json"), api_key=None)
    hits = [AccessionHit("AF123456", "nuccore"), AccessionHit("NP_497054", "protein")]
    assert resolver.resolve(hits) == {"AF123456": [], "NP_497054": []}
    assert not resolver.unavailable
    assert resolver._cached("AF123456") == [] and resolver._cached("NP_497054") == []
    assert resolver._cache["AF123456"]["ttl_days"] == resolver.unmatched_ttl_days == 7

    resolver._cache["AF123456"]["t"] = time.time() - 8 * 86400     # older than 7 days: asked again
    assert resolver._cached("AF123456") is None


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_splits_a_failing_elink_batch_to_isolate_the_bad_accession(mock_post, _sleep, tmp_path):
    import requests

    def fake_post(url, data, timeout):
        ids = [v for k, v in data if k == "id"]
        if "BAD00001" in ids:
            raise requests.ConnectionError("Connection broken: InvalidChunkLength")
        return _elink_response([{"ids": [f"{i}.1"], "linksetdbs": [{"dbto": "gene", "links": ["1"]}]}
                                for i in ids])

    mock_post.side_effect = fake_post
    resolver = NcbiAccessionResolver(cache_path=str(tmp_path / "cache.json"), api_key=None, retries=1)
    accessions = ["AAA00001", "AAA00002", "BAD00001", "AAA00003"]
    result = resolver.resolve([AccessionHit(a, "protein") for a in accessions])
    assert result == {"AAA00001": [1], "AAA00002": [1], "BAD00001": None, "AAA00003": [1]}
    assert resolver._cached("BAD00001") is None
    assert resolver._cached("AAA00003") == [1]


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_stops_requesting_when_ncbi_is_down(mock_post, mock_sleep, tmp_path):
    """An outage must not turn into one request per accession (esearch) or ~2n per batch (elink split)."""
    import requests
    mock_post.side_effect = requests.ConnectionError("down")
    resolver = NcbiAccessionResolver(cache_path=str(tmp_path / "cache.json"), api_key=None,
                                     retries=3, max_consecutive_failures=3, batch_size=50)
    hits = ([AccessionHit(f"AF{i:06d}", "nuccore") for i in range(60)]
            + [AccessionHit(f"AAA{i:05d}", "protein") for i in range(60)])

    result = resolver.resolve(hits)

    assert result == {h.accession: None for h in hits}
    assert resolver.unavailable
    assert mock_post.call_count == 3 * 3          # three failed requests, three attempts each
    backoffs = [c.args[0] for c in mock_sleep.call_args_list if c.args[0] >= 2]   # ignore throttle sleeps
    assert backoffs == [2, 4] * 3                 # no sleep after a request's last attempt


@patch("utils.genbank_utils.time.sleep")
@patch("utils.genbank_utils.requests.post")
def test_resolver_success_resets_the_failure_count(mock_post, _sleep):
    """Scattered failures must not add up to "NCBI is down"; only failures in a row do."""
    import requests
    mock_post.side_effect = [requests.ConnectionError("blip"), _esearch_response([2]),
                             requests.ConnectionError("blip"), _esearch_response([4])]
    resolver = NcbiAccessionResolver(cache_path=None, api_key=None, retries=1, max_consecutive_failures=2)
    accessions = ["AF000001", "AF000002", "AF000003", "AF000004"]

    result = resolver.resolve([AccessionHit(a, "nuccore") for a in accessions])

    assert result == {"AF000001": None, "AF000002": [2], "AF000003": None, "AF000004": [4]}
    assert not resolver.unavailable


def test_nucleotide_esearch_term_also_tries_the_refseq_form():
    assert nucleotide_esearch_term("AF123456") == "AF123456[nucleotide accession]"
    assert nucleotide_esearch_term("NM_013646") == "NM_013646[nucleotide accession]"
    assert nucleotide_esearch_term("XM683987") == ("XM683987[nucleotide accession] OR "
                                                   "XM_683987[nucleotide accession]")
