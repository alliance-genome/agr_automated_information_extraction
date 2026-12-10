"""SCRUM-7052: annotation_helper's job loop. A job with a PMCID reads the nXML as before; a job with
none reads the ABC's Markdown, tagged the same way; with no usable Markdown the job fails as before."""
import importlib
import os
import sys

import pytest

BERT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "bert_entity_extraction")


@pytest.fixture
def helper(monkeypatch, tmp_path):
    """annotation_helper, imported the way the cron runs it, with the ABC and the model stubbed."""
    config = tmp_path / "config.ini"
    config.write_text(f"[PATHS]\nexceptions = {tmp_path / 'exceptions.txt'}\nxml = {tmp_path / 'xml'}\n"
                      f"deep_learning_model = unused\n[PARAMETERS]\nremove_files = True\nuse_deep_learning = False\n")
    monkeypatch.setattr(sys, "argv", ["annotation_helper.py", "-c", str(config)])
    monkeypatch.syspath_prepend(os.path.abspath(BERT_DIR))
    sys.modules.pop("annotation_helper", None)
    module = importlib.import_module("annotation_helper")
    calls = {"dl": [], "tags": [], "success": [], "failure": []}

    jobs = [{"reference_id": 1, "reference_workflow_tag_id": 11, "topic_id": "ATP:0000005"},
            {"reference_id": 2, "reference_workflow_tag_id": 12, "topic_id": "ATP:0000005"},
            {"reference_id": 3, "reference_workflow_tag_id": 13, "topic_id": "ATP:0000005"},
            {"reference_id": 4, "reference_workflow_tag_id": 14, "topic_id": "ATP:0000005"}]
    monkeypatch.setattr(module, "get_data_from_alliance_db", lambda: (jobs, {1: "PMC100"}))
    monkeypatch.setattr(module, "get_ateam_dicts", lambda: ({"dpp": "FB:FBgn0000490"}, {}))
    monkeypatch.setattr(module, "get_tet_source_id", lambda **kwargs: 99)
    monkeypatch.setattr(module, "set_job_started", lambda job: True)
    monkeypatch.setattr(module, "set_job_success", lambda job: calls["success"].append(job["reference_id"]) or True)
    monkeypatch.setattr(module, "set_job_failure", lambda job: calls["failure"].append(job["reference_id"]) or True)
    monkeypatch.setattr(module, "send_entity_tag_to_abc", lambda **kwargs: calls["tags"].append(kwargs) or True)

    def fetch_pmc_xml(pmcid):
        path = tmp_path / f"{pmcid}.nxml"
        path.write_text("<article/>")
        return str(path)

    def markdown_for_reference(reference_curie, output_dir, mod_abbreviation):
        if reference_curie == "3":
            return None, module.md_fallback.FEW_ITALICS
        if reference_curie == "4":
            return None, module.md_fallback.NO_MD
        path = tmp_path / f"{reference_curie}.md"
        path.write_text("# A paper\n")
        return module.md_fallback.MarkdownPaper(str(path), "The ABC abstract.", 25.0), None

    def get_genes_with_dl(paper_file, gene_dict, fbid_to_symbol, exceptions_path, abstract=None):
        calls["dl"].append((os.path.basename(paper_file), abstract))
        return {"FB:FBgn0000490": 0.9}, 0

    monkeypatch.setattr(module, "fetch_pmc_xml", fetch_pmc_xml)
    monkeypatch.setattr(module.md_fallback, "markdown_for_reference", markdown_for_reference)
    monkeypatch.setattr(module.deep_learning, "get_genes_with_dl", get_genes_with_dl)
    module.calls = calls
    module.tmp_path = tmp_path
    return module


def test_pmcid_papers_read_nxml_and_others_fall_back_to_markdown(helper):
    helper.main()
    calls = helper.calls
    # reference 1 as before; reference 2 from its Markdown, with the ABC abstract; reference 3 not read
    assert calls["dl"] == [("PMC100.nxml", None), ("2.md", "The ABC abstract.")]
    # reference 3's Markdown has too few italics: no gene data, not a failure (SCRUM-7052);
    # reference 4 has no Markdown at all: it still fails, to be retried once it has one
    assert calls["success"] == [1, 2, 3]
    assert calls["failure"] == [4]


def test_markdown_tags_look_like_nxml_tags(helper):
    helper.main()
    by_reference = {tag["reference_curie"]: tag for tag in helper.calls["tags"]}
    assert set(by_reference) == {"1", "2", "3"}
    nxml_tag, md_tag = dict(by_reference["1"]), dict(by_reference["2"])
    nxml_tag.pop("reference_curie")
    md_tag.pop("reference_curie")
    # same source, novelty, context, entity and level: nothing marks a tag as coming from Markdown
    assert md_tag == nxml_tag
    assert md_tag["tet_source_id"] == 99 and md_tag["confidence_level"] == "HIGH"


def test_a_paper_with_too_few_italics_gets_no_gene_data(helper):
    """SCRUM-7052 (FlyBase, 2026-12-10): no italics means FlyBERT finds no genes, which is not an
    error: the same negated "no gene data" topic tag as a paper with no gene candidates."""
    helper.main()
    tag = next(tag for tag in helper.calls["tags"] if tag["reference_curie"] == "3")
    assert tag == {"reference_curie": "3", "species": "NCBITaxon:7227", "data_novelty": "ATP:0000335",
                   "data_context": helper.DATA_CONTEXT_TOPIC_TAG, "topic": "ATP:0000005",
                   "tet_source_id": 99, "negated": True}
    assert "3.md" not in [name for name, _ in helper.calls["dl"]]  # the model is not run


def test_downloaded_papers_are_removed(helper):
    helper.main()
    assert not (helper.tmp_path / "PMC100.nxml").exists()
    assert not (helper.tmp_path / "2.md").exists()
