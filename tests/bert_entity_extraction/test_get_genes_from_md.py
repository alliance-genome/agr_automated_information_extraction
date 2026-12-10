"""SCRUM-7052: FlyBERT's gene candidates from ABC Markdown follow the nXML rules (get_genes)."""
import textwrap

import pytest
from agr_abc_document_parsers import convert_xml_to_markdown, read_markdown

from bert_entity_extraction.gene_finding.get_genes import get_genes, get_genes_from_md

GENE_DICT = {
    "dpp": "FBgn0000490",
    "decapentaplegic": "FBgn0000490",
    "wg": "FBgn0284084",
    "hh": "FBgn0004644",
    "Tango14": "FBgn0035107",
    "ab-1": "FBgn9999999",  # contains the exception "ab"
    "w": "FBgn0003996",  # one letter: never a candidate
    "Dcp-1": "FBgn0010501",
}


@pytest.fixture
def exceptions_path(tmp_path):
    path = tmp_path / "exceptions.txt"
    path.write_text("ab\n")
    return str(path)


def _candidates(md, exceptions_path):
    _, candidates = get_genes_from_md(read_markdown(textwrap.dedent(md)), GENE_DICT, exceptions_path)
    return candidates


# A PDF conversion: flat sections, front-matter debris before the introduction.
PDF_MD = """\
    # Signalling in the *Drosophila* wing

    ## Abstract

    We show that *dpp* and *hh* act together.

    ## RESEARCH ARTICLE

    Cite as *hh* et al.

    ## Introduction

    Earlier work on *wg* and *dpp* set the scene.

    ## Results

    Loss of *dpp* reduced the wing; *decapentaplegic* mutants agree. **wg** is not italic.
    Wings were scored by observers* blind to *dpp* genotype.

    * These authors contributed equally

    1. Cross *Tango14* flies to *w* females.
    2. Score *ab-1* and *unknown* genes.

    | Gene | Effect |
    |---|---|
    | *hh* | lost |

    ## Discussion

    *hh* matters.

    ## Acknowledgments

    We thank the *dpp* consortium.

    ## Figure Legends

    ### Figure 1:

    Expression of *wg* in the disc.
    """


def test_counts_only_italic_gene_names_after_the_introduction(exceptions_path):
    candidates = _candidates(PDF_MD, exceptions_path)
    # dpp: Results (dpp, decapentaplegic, and dpp after the footnote star "observers*");
    # not the abstract, the introduction or the acknowledgments
    assert candidates["FBgn0000490"] == ["dpp", "decapentaplegic", "dpp"]
    # hh: the Results table and the Discussion; the debris before the introduction does not count
    assert candidates["FBgn0004644"] == ["hh", "hh"]
    # wg: the figure legend counts, the bold wg and the introduction do not
    assert candidates["FBgn0284084"] == ["wg"]
    # list items count, like nXML's list-item italics
    assert candidates["FBgn0035107"] == ["Tango14"]
    # one-letter names, exceptions and non-genes are never candidates
    assert set(candidates) == {"FBgn0000490", "FBgn0004644", "FBgn0284084", "FBgn0035107"}


def test_without_an_introduction_heading_only_the_first_section_is_skipped(exceptions_path):
    candidates = _candidates("""\
        # Title

        ## Overview

        *dpp* here is like nXML's first section.

        ## Results

        *hh* and *dpp*.
        """, exceptions_path)
    assert candidates == {"FBgn0004644": ["hh"], "FBgn0000490": ["dpp"]}


def test_a_numbered_background_heading_is_the_introduction(exceptions_path):
    candidates = _candidates("""\
        # Title

        ## Keywords debris

        *wg*

        ## 1. Background

        *wg* again.

        ## 2. Methods

        *hh*.
        """, exceptions_path)
    assert candidates == {"FBgn0004644": ["hh"]}


def test_a_paper_with_no_section_headings_is_read_whole(exceptions_path):
    """A short paper with no section headings (e.g. Doklady Biochemistry and Biophysics) comes out
    as one section headed by its title; skipping it as the introduction would leave nothing."""
    candidates = _candidates("""\
        # Impact of interactions between insulators

        ## Impact of interactions between insulators

        Flies carrying *dpp* and *wg* mutations were crossed, and *dpp* expression was scored in the
        wing disc of every larva examined in this short report.
        """, exceptions_path)
    assert candidates == {"FBgn0000490": ["dpp", "dpp"], "FBgn0284084": ["wg"]}


def test_a_soft_hyphen_does_not_hide_a_gene_name(exceptions_path):
    # PDFX v2 output, e.g. AGRKB:101000001314867: a soft hyphen (U+00AD) after the real one
    candidates = _candidates("""\
        # Title

        ## Introduction

        Caspases.

        ## Results

        Loss of *Dcp-\u00ad1* in the wing, and of *dp\u00adp* (a line-break hyphen).
        """, exceptions_path)
    assert candidates == {"FBgn0010501": ["Dcp-1"], "FBgn0000490": ["dpp"]}


NXML = b"""<?xml version="1.0"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta>
    <title-group><article-title>Signalling</article-title></title-group>
    <abstract><p>We show that <italic>dpp</italic> matters.</p></abstract>
  </article-meta></front>
  <body>
    <sec><title>Introduction</title><p>Earlier work on <italic>wg</italic>.</p></sec>
    <sec><title>Results</title>
      <p>Loss of <italic>dpp</italic> and <italic>decapentaplegic</italic>; <bold>hh</bold>.</p>
      <sec><title>Crosses</title><p>We crossed <italic>Tango14</italic> to <italic>w</italic>.</p></sec>
    </sec>
    <sec><title>Discussion</title><p><italic>hh</italic> and <italic>ab-1</italic> and <italic>dpp</italic>.</p></sec>
  </body>
</article>
"""


def test_same_candidates_as_nxml_for_the_same_paper(tmp_path, exceptions_path):
    nxml = tmp_path / "paper.nxml"
    nxml.write_bytes(NXML)
    _, from_nxml = get_genes(str(nxml), GENE_DICT, 'none', True, False, False, False, exceptions_path)
    _, from_md = get_genes_from_md(read_markdown(convert_xml_to_markdown(NXML)), GENE_DICT, exceptions_path)
    assert from_md == from_nxml
    assert from_nxml == {"FBgn0000490": ["dpp", "decapentaplegic", "dpp"],
                         "FBgn0035107": ["Tango14"], "FBgn0004644": ["hh"]}
