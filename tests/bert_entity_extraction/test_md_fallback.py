"""SCRUM-7052: a gene extraction job for a paper with no PMCID reads the ABC's Markdown instead,
unless the PDF conversion lost its italics."""
import os
import textwrap

import pytest
from agr_abc_document_parsers import read_markdown

from bert_entity_extraction.gene_finding import md_fallback
from bert_entity_extraction.gene_finding.get_genes import md_italic_density

# 3 italic spans in 29 words after the introduction: about 103 per 1,000 words
WITH_ITALICS = """\
    # A paper

    ## Abstract

    Mutations in dpp affect wing growth.

    ## Introduction

    *wg* and *hh* are ignored here, as in nXML.

    ## Results

    We find that *dpp* and *wg* act together in the wing disc and that *hh* does not, in all
    of the twelve wing discs examined in this study here.
    """
# the same paper with its italics lost, and no abstract
NO_ITALICS = """\
    # A paper

    ## Introduction

    wg and hh are ignored here, as in nXML.

    ## Results

    We find that dpp and wg act together in the wing disc and that hh does not, in all
    of the twelve wing discs examined in this study here.
    """
CURIE = "AGRKB:101000001312082"


def test_density_counts_italics_after_the_introduction():
    assert md_italic_density(read_markdown(textwrap.dedent(WITH_ITALICS))) == pytest.approx(3000 / 29)
    assert md_italic_density(read_markdown(textwrap.dedent(NO_ITALICS))) == 0.0
    assert md_italic_density(read_markdown("# Title only\n")) == 0.0


@pytest.fixture
def abc(monkeypatch, tmp_path):
    """The ABC as the fallback sees it: the reference's Markdown (or none) and its abstract."""
    state = {"markdown": None, "abstract": "The ABC abstract.", "abstract_calls": 0}

    def download(reference_curie, output_dir, mod_abbreviation):
        assert mod_abbreviation == "FB"
        if state["markdown"] is None:
            return False
        with open(os.path.join(output_dir, reference_curie.replace(":", "_") + ".md"), "w") as fh:
            fh.write(textwrap.dedent(state["markdown"]))
        return True

    def title_and_abstract(reference_curie):
        state["abstract_calls"] += 1
        if state["abstract"] is None:
            raise RuntimeError("ABC unavailable")
        return "A paper", state["abstract"]

    monkeypatch.setattr(md_fallback, "_try_download_main_md", download)
    monkeypatch.setattr(md_fallback, "get_reference_title_and_abstract", title_and_abstract)
    state["dir"] = str(tmp_path / "xml")
    return state


def test_a_paper_with_no_markdown_is_not_used(abc):
    assert md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB") == (None, md_fallback.NO_MD)


def test_markdown_that_lost_its_italics_is_not_used_and_removed(abc):
    abc["markdown"] = NO_ITALICS
    assert md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB") == (None, md_fallback.FEW_ITALICS)
    assert os.listdir(abc["dir"]) == []


def _few_body_italics(document_italics):
    """A paper whose body names no genes in italics (density 0), with this many italic spans in
    its introduction (species names and the like)."""
    species = " ".join(["*Drosophila melanogaster*"] * document_italics)
    body = " ".join(["Larvae were reared on standard food and weighed every day."] * 60)
    return f"""\
    # A paper

    ## Abstract

    An ecotoxicology study.

    ## Introduction

    {species}

    ## Results

    {body}
    """


def test_markdown_with_italics_outside_the_body_is_used(abc):
    """SCRUM-7052: the conversion kept its italics (10 or more in the document); the body just names
    few genes. FlyBERT reads it, and finding no genes is then a real answer."""
    abc["markdown"] = _few_body_italics(10)
    paper, reason = md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB")
    assert reason is None and paper.italics_per_1000_words == 0.0


def test_markdown_with_too_few_italics_anywhere_is_not_used(abc):
    abc["markdown"] = _few_body_italics(9)
    assert md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB") == (None, md_fallback.FEW_ITALICS)


def test_markdown_with_its_own_abstract_is_used(abc):
    abc["markdown"] = WITH_ITALICS
    paper, reason = md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB")
    assert reason is None
    assert paper.path == os.path.join(abc["dir"], "AGRKB_101000001312082.md")
    assert os.path.isfile(paper.path)
    assert paper.abstract is None  # FlyBERT uses the Markdown's own abstract
    assert paper.italics_per_1000_words == pytest.approx(3000 / 29)
    assert abc["abstract_calls"] == 0


def test_markdown_without_an_abstract_takes_the_abc_abstract(abc):
    abc["markdown"] = WITH_ITALICS.replace("    ## Abstract\n\n    Mutations in dpp affect wing growth.\n\n", "")
    paper, reason = md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB")
    assert reason is None
    assert paper.abstract == "The ABC abstract."


def test_an_unreachable_abc_abstract_still_uses_the_markdown(abc):
    abc["markdown"] = WITH_ITALICS.replace("    ## Abstract\n\n    Mutations in dpp affect wing growth.\n\n", "")
    abc["abstract"] = None
    paper, reason = md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB")
    assert reason is None and paper.abstract is None


def test_markdown_that_cannot_be_parsed_is_not_used_and_removed(abc, monkeypatch):
    abc["markdown"] = WITH_ITALICS

    def broken(self, file_path, **kwargs):
        raise ValueError("bad markdown")

    monkeypatch.setattr(md_fallback.AllianceMarkdown, "load_from_file", broken)
    assert md_fallback.markdown_for_reference(CURIE, abc["dir"], "FB") == (None, md_fallback.UNREADABLE_MD)
    assert os.listdir(abc["dir"]) == []
