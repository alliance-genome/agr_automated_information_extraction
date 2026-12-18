import io
import sys
from unittest.mock import MagicMock, patch

import pytest

from agr_entity_extractor import agr_genbank_extraction_pipeline as pipeline
from agr_entity_extractor.agr_genbank_extraction_pipeline import (
    ReferenceHits,
    assign_genes,
    collect_reference_hits,
    format_note,
)
from utils.genbank_utils import AccessionHit


def test_collect_reference_hits_merges_sources_and_skips_large_supplements():
    big_table = " ".join(f"NM_{100000 + i}" for i in range(6))
    texts = [
        ("main", "GenBank AF123456 and NM_013646."),
        ("supp_1", "Table: NM_013646, AK159011"),
        ("supp_2", big_table),
    ]
    ref_hits = collect_reference_hits(texts, max_accessions_per_supplement=5)
    assert set(ref_hits.hits) == {"AF123456", "NM_013646", "AK159011"}
    assert ref_hits.hits["NM_013646"].count == 2
    assert ref_hits.sources["NM_013646"] == {"main", "supp_1"}
    assert ref_hits.skipped_supplements == [("supp_2", 6)]


def test_collect_reference_hits_never_caps_the_main_text():
    main = " ".join(f"NM_{100000 + i}" for i in range(6))
    ref_hits = collect_reference_hits([("main", main)], max_accessions_per_supplement=5)
    assert len(ref_hits.hits) == 6


def _ref_hits(*accessions):
    ref_hits = ReferenceHits()
    for accession in accessions:
        ref_hits.hits[accession] = AccessionHit(accession, "nuccore", count=1)
        ref_hits.sources[accession].add("main")
    return ref_hits


def test_assign_genes_keeps_single_gene_accessions_in_the_mod():
    ref_hits = _ref_hits("NM_013646", "AK159011", "AC123456", "AF123456", "BX571857")
    accession_genes = {
        "NM_013646": [19883],          # Rora
        "AK159011": [19883],           # same gene, second accession
        "AC123456": [1, 2, 3],         # BAC clone: several genes
        "AF123456": [769693],          # chicken gene, not an Alliance gene for this MOD
        "BX571857": [],                # bacterial genome, no gene link
    }
    ncbi_to_alliance = {19883: ["MGI:104661"], 1: ["MGI:1"]}
    assert assign_genes(ref_hits, accession_genes, ncbi_to_alliance) == {
        "MGI:104661": ["AK159011", "NM_013646"]}


def test_assign_genes_max_genes_per_accession_is_configurable():
    ref_hits = _ref_hits("XM_000001")
    genes = assign_genes(ref_hits, {"XM_000001": [1, 2]}, {1: ["WB:WBGene1"], 2: ["WB:WBGene2"]},
                         max_genes_per_accession=2)
    assert genes == {"WB:WBGene1": ["XM_000001"], "WB:WBGene2": ["XM_000001"]}


def test_format_note_says_where_each_accession_was_found():
    sources = {"NM_013646": {"main"}, "AK159011": {"supp_1"}, "AF123456": {"main", "supp_2"}}
    assert format_note(["AF123456", "AK159011", "NM_013646"], sources) == (
        "GenBank/RefSeq accession: AF123456 (main text and supplement), AK159011 (supplement), "
        "NM_013646 (main text)")


def _write(path, text):
    path.write_text(text, encoding="utf-8")


@patch.object(pipeline, "send_entity_tag_to_abc", return_value=True)
@patch.object(pipeline, "get_alliance_genes_for_ncbi_gene_ids")
@patch.object(pipeline, "read_reference_texts")
def test_process_references_sends_one_tag_per_gene(mock_texts, mock_lookup, mock_send):
    mock_texts.side_effect = lambda md_dir, curie, include_supplements=True: {
        "AGRKB:1": [("main", "GenBank AF123456"), ("supp_1", "NM_013646 AK159011")],
        "AGRKB:2": [("main", "no accessions here")],
    }[curie]
    resolver = MagicMock()
    resolver.resolve.return_value = {"AF123456": [769693], "NM_013646": [19883], "AK159011": [19883]}
    mock_lookup.return_value = {19883: ["MGI:104661"]}
    hits_fh = io.StringIO()

    n, incomplete = pipeline.process_references("MGI", ["AGRKB:1", "AGRKB:2"], "/unused", resolver,
                                                hits_fh=hits_fh, tet_source_id=7)

    assert n == 1
    assert incomplete == {}
    mock_lookup.assert_called_once_with({769693, 19883}, taxon_curie="NCBITaxon:10090")
    mock_send.assert_called_once()
    kwargs = mock_send.call_args.kwargs
    assert kwargs["reference_curie"] == "AGRKB:1"
    assert kwargs["entity"] == "MGI:104661"
    assert kwargs["topic"] == kwargs["entity_type"] == "ATP:0000005"
    assert kwargs["species"] == "NCBITaxon:10090"
    assert kwargs["tet_source_id"] == 7
    assert kwargs["data_novelty"] == "ATP:0000334"   # existing data, like the MODs' other gene tags
    assert kwargs["note"] == "GenBank/RefSeq accession: AK159011 (supplement), NM_013646 (supplement)"
    assert "negated" not in kwargs
    rows = [line.split("\t") for line in hits_fh.getvalue().splitlines()]
    assert [r[2] for r in rows] == ["AF123456", "AK159011", "NM_013646"]
    assert rows[0][7] == ""            # chicken gene has no MGI match
    assert rows[2][7] == "MGI:104661"


@patch.object(pipeline, "send_entity_tag_to_abc", side_effect=lambda **kw: kw["entity"] != "MGI:99999")
@patch.object(pipeline, "get_alliance_genes_for_ncbi_gene_ids",
              return_value={19883: ["MGI:104661"], 11111: ["MGI:99999"]})
@patch.object(pipeline, "read_reference_texts")
def test_failed_tag_send_is_reported_for_a_re_run(mock_texts, _lookup, mock_send):
    """A tag the ABC refuses must not vanish: the reference is listed so main() exits 1."""
    mock_texts.side_effect = lambda md_dir, curie, include_supplements=True: {
        "AGRKB:1": [("main", "NM_013646 and NM_000001")],
        "AGRKB:2": [("main", "NM_013646")],
    }[curie]
    resolver = MagicMock()
    resolver.resolve.return_value = {"NM_013646": [19883], "NM_000001": [11111]}

    n, incomplete = pipeline.process_references("MGI", ["AGRKB:1", "AGRKB:2"], "/unused", resolver,
                                                tet_source_id=7)

    assert n == 2                      # MGI:104661 on both references
    assert incomplete == {"AGRKB:1": "failed to send tags for MGI:99999"}
    assert mock_send.call_count == 3


@patch.object(pipeline, "send_entity_tag_to_abc")
def test_references_without_main_markdown_are_reported_for_a_re_run(mock_send, tmp_path):
    """FlyBERT can complete a job from PMC nXML, so a paper not read here must be listed."""
    _write(tmp_path / "AGRKB_1.md", "# Title\n\nNo accessions here.\n")
    _write(tmp_path / "AGRKB_2.supp_1.md", "| Rora | AK159011 |\n")
    resolver = MagicMock()

    n, incomplete = pipeline.process_references("FB", ["AGRKB:1", "AGRKB:2", "AGRKB:3"], str(tmp_path),
                                                resolver, tet_source_id=7)

    assert n == 0
    assert incomplete == {"AGRKB:2": "no main Markdown", "AGRKB:3": "no main Markdown"}
    resolver.resolve.assert_not_called()
    mock_send.assert_not_called()


def _run_main(monkeypatch, incomplete):
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setattr(pipeline, "mod_curies_to_process", lambda args: {"FB": sorted(incomplete)})
    monkeypatch.setattr(pipeline, "NcbiAccessionResolver", MagicMock())
    monkeypatch.setattr(pipeline, "process_mod", lambda *args, **kwargs: dict(incomplete))
    pipeline.main()


def test_main_exits_0_when_only_markdown_is_missing(monkeypatch):
    """Conversion lagging behind new jobs is routine, so it must not raise a cron failure alert."""
    _run_main(monkeypatch, {"AGRKB:1": pipeline.NO_MAIN_MARKDOWN, "AGRKB:2": pipeline.NO_MAIN_MARKDOWN})


def test_main_exits_1_on_a_real_failure(monkeypatch):
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, {"AGRKB:1": pipeline.NO_MAIN_MARKDOWN, "AGRKB:2": "NCBI could not resolve X1"})
    assert exc.value.code == 1


@patch.object(pipeline, "send_entity_tag_to_abc")
@patch.object(pipeline, "get_alliance_genes_for_ncbi_gene_ids", return_value={19883: ["MGI:104661"]})
def test_process_references_test_mode_reads_md_dir_and_sends_nothing(_lookup, mock_send, tmp_path):
    _write(tmp_path / "AGRKB_1.md", "# Title\n\nThe Rora transcript (GenBank NM_013646.3).\n")
    _write(tmp_path / "AGRKB_1.supp_1.md", "| Gene | Accession |\n|---|---|\n| Rora | AK159011 |\n")
    resolver = MagicMock()
    resolver.resolve.return_value = {"NM_013646": [19883], "AK159011": [19883]}
    test_fh = io.StringIO()

    with patch.object(pipeline, "AllianceMarkdown") as mock_md_cls:
        def load(path):
            mock_md_cls.return_value.get_fulltext.return_value = open(path, encoding="utf-8").read()
        mock_md_cls.return_value.load_from_file.side_effect = load
        n, incomplete = pipeline.process_references("MGI", ["AGRKB:1"], str(tmp_path), resolver, test_fh=test_fh)

    assert (n, incomplete) == (1, {})
    mock_send.assert_not_called()
    assert test_fh.getvalue() == (
        "AGRKB:1\tMGI:104661\tGenBank/RefSeq accession: AK159011 (supplement), NM_013646 (main text)\n")


_JOBS_BY_MOD = {mod: (i, "ATP:0000005") for i, mod in enumerate(["WB", "FB", "ZFIN", "SGD", "RGD", "MGI"], start=1)}


def _job_queue_args(mods=None):
    return MagicMock(mod=mods, reference_curie=None, md_dir=None)


@patch.object(pipeline, "get_cached_mod_abbreviation_from_id",
              side_effect=lambda mod_id: {i: m for m, (i, _) in _JOBS_BY_MOD.items()}[mod_id])
@patch.object(pipeline, "load_all_jobs",
              return_value={key: [{"reference_curie": f"AGRKB:{mod}"}] for mod, key in _JOBS_BY_MOD.items()})
def test_job_queue_defaults_to_wb_fb_zfin_sgd(_jobs, _mod_abbr):
    """Curators asked for WB, FB, ZFIN and SGD only: no RGD or MGI tags."""
    assert sorted(pipeline.mod_curies_to_process(_job_queue_args())) == ["FB", "SGD", "WB", "ZFIN"]


@patch.object(pipeline, "get_cached_mod_abbreviation_from_id",
              side_effect=lambda mod_id: {i: m for m, (i, _) in _JOBS_BY_MOD.items()}[mod_id])
@patch.object(pipeline, "load_all_jobs",
              return_value={key: [{"reference_curie": f"AGRKB:{mod}"}] for mod, key in _JOBS_BY_MOD.items()})
def test_job_queue_explicit_mod_replaces_the_default(_jobs, _mod_abbr):
    assert pipeline.mod_curies_to_process(_job_queue_args(["zfin"])) == {"ZFIN": ["AGRKB:ZFIN"]}


@patch.object(pipeline, "send_entity_tag_to_abc", return_value=True)
@patch.object(pipeline, "get_alliance_genes_for_ncbi_gene_ids", return_value={19883: ["MGI:104661"]})
@patch.object(pipeline, "read_reference_texts")
def test_partly_unresolved_reference_is_reported_not_tagged(mock_texts, _lookup, mock_send):
    """An unresolved accession is not "no gene": the reference is held back for a re-run."""
    mock_texts.side_effect = lambda md_dir, curie, include_supplements=True: {
        "AGRKB:1": [("main", "NM_013646 AF123456")],
        "AGRKB:2": [("main", "NM_013646")],
    }[curie]
    resolver = MagicMock()
    resolver.resolve.return_value = {"NM_013646": [19883], "AF123456": None}

    n, incomplete = pipeline.process_references("MGI", ["AGRKB:1", "AGRKB:2"], "/unused", resolver)

    assert n == 1
    assert incomplete == {"AGRKB:1": "NCBI could not resolve AF123456"}
    assert [c.kwargs["reference_curie"] for c in mock_send.call_args_list] == ["AGRKB:2"]


@patch.object(pipeline, "process_references")
@patch.object(pipeline, "download_md_files_for_references")
@patch.object(pipeline, "get_tet_source_id", return_value=7)
def test_process_mod_reports_failed_batches_and_stops_when_ncbi_is_down(
        _tet, mock_download, mock_process, tmp_path):
    mock_download.side_effect = [RuntimeError("ABC download failed"), None, None]
    resolver = MagicMock(unavailable=False)

    def process(mod_abbr, batch, *args, **kwargs):
        resolver.unavailable = True            # NCBI goes down while processing this batch
        return 2, {batch[0]: "NCBI could not resolve AF123456"}

    mock_process.side_effect = process
    curies = [f"AGRKB:{i}" for i in range(6)]

    with patch.object(pipeline, "DOWNLOAD_DIR", str(tmp_path)):
        incomplete = pipeline.process_mod("WB", curies, resolver, batch_size=2)

    assert incomplete == {
        "AGRKB:0": "batch failed: ABC download failed",
        "AGRKB:1": "batch failed: ABC download failed",
        "AGRKB:2": "NCBI could not resolve AF123456",
        "AGRKB:4": "not processed: NCBI unavailable",
        "AGRKB:5": "not processed: NCBI unavailable",
    }
    assert mock_download.call_count == 2       # the last batch is not downloaded once NCBI is down


def test_read_reference_texts_can_skip_supplements(tmp_path):
    _write(tmp_path / "AGRKB_1.md", "main")
    _write(tmp_path / "AGRKB_1.supp_1.md", "supplement")
    with patch.object(pipeline, "_md_fulltext", side_effect=lambda path: open(path, encoding="utf-8").read()):
        assert pipeline.read_reference_texts(str(tmp_path), "AGRKB:1") == [("main", "main"),
                                                                           ("supp_1", "supplement")]
        assert pipeline.read_reference_texts(str(tmp_path), "AGRKB:1", include_supplements=False) == [
            ("main", "main")]


@patch.object(pipeline, "process_references", return_value=(0, {}))
@patch.object(pipeline, "download_md_files_for_references")
@patch.object(pipeline, "get_tet_source_id", return_value=7)
def test_process_mod_reads_main_text_only_for_sgd(_tet, mock_download, mock_process, tmp_path):
    """SGD curators want genes from the main paper only, not from supplements."""
    with patch.object(pipeline, "DOWNLOAD_DIR", str(tmp_path)):
        for mod_abbr, expected in (("SGD", False), ("WB", True)):
            pipeline.process_mod(mod_abbr, ["AGRKB:1"], MagicMock(unavailable=False), batch_size=10)
            assert mock_download.call_args.kwargs["include_supplements"] is expected
            assert mock_process.call_args.kwargs["include_supplements"] is expected
