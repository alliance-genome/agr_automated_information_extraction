# Copyright 2023 Charlie Grivaz
#
# This file is part of Fly Base Annotation Helper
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

from xml.etree import ElementTree

import re
import typing

RAW = "raw"
WORD = "word"
GENES = "genes"

exceptions = None
BODY = "body"
SEC = "sec"


def is_exception(gene_canditate: str, exceptions: typing.Optional[typing.Collection[str]],
                 exceptions_path: str) -> bool:
    """Indicates whether the given gene candidate matches the given exception list

    A candidate matches an exception if the exception is part of the candidate, and starts and end at the same place as
    the candidate, or in a non-alphanumeric character boundary within the candidate.

    Parameters:
    -----------
    gene_candidate, str
        The candidate as found in the document, i.e. an italized string that matches a gene synonym

    exception, List[str]

        A list of exceptions strings that should not be considered real gene candidates

    Returns:
    --------
    bool
        whether the gene_candidate should be considered an exception
    """

    if exceptions is None:
        exceptions = set()
        with open(exceptions_path, "r") as f:
            for ex in f.readlines():
                ex = ex.strip()
                exceptions.add(ex)

    for ex in exceptions:
        position = gene_canditate.find(ex)
        if position != -1:
            if position == 0 or not gene_canditate[position - 1].isalnum():
                if position + len(ex) == len(gene_canditate) - 1 or not gene_canditate[position + len(ex)].isalnum():
                    return True
    return False


def get_genes(paper_file: str, gene_dict: typing.Dict[str, str], snippet_type: str, output_gene_occurrence: bool,  # noqa C901
              gene_freq: bool, word_freq: bool, raw_occurrences: bool, exceptions_path: str) -> typing.Dict[str, float]:  # noqa C901
    """
    Gets the genes that a paper should be tagged with

    A gene synonym appears at least once in the body of the paper minus the introduction. It is in italics and makes up
    the whole span of the italics except for possible white spaces. The length of its occurrence is more than one letter,
    and it is not part of the exceptions list. Confidence is the number of occurrences of the gene in the paper,
    normalized by the length of the paper.

    :param paper_file: the location of the paper as an xml file
    :param gene_dict: a dictionary of gene synonyms to fbid of the gene
    :param snippet_type: can be 'long', 'short', or 'none'.
    :param output_gene_occurrence: outputs the exact way the gene is spelled in the paper
    :param gene_freq: whether to use gene frequency to compute confidence
    :param word_freq: whether to use word frequency to compute confidence
    :param raw_occurrences: whether to output raw occurrences count
    :return: a dictionary of gene fbid to their confidence for the given paper
    """
    if not (snippet_type == 'long' or snippet_type == 'short' or snippet_type == 'none'):
        raise ValueError("snippet_type must be 'long', 'short', or 'none'")
    cands = set()
    with open(paper_file, "r") as p:
        xml_content = p.read()
        size = len(xml_content.split(" "))
    tree = ElementTree.fromstring(xml_content)
    parent_map = {c: p for p in tree.iter() for c in p}

    def is_in_relevant_section(node):
        in_body = False
        n = node
        sec = None
        while n in parent_map:
            if n.tag == SEC:
                sec = n
            elif n.tag == BODY:
                in_body = True
                break
            n = parent_map[n]
        if n.tag == BODY:
            in_body = True
        if not in_body:
            return False
        assert n.tag == BODY
        if sec == list(n)[0]:  # somewhat crude way of guessing if it's in the introduction
            return False
        return True

    tags = dict()
    snippet_dict = dict()
    relevant_gene_mentions = 0

    for node in tree.iter('italic'):
        if node.text:
            gene_canditate = node.text.strip()
            if gene_canditate in gene_dict and len(gene_canditate) > 1 and not is_exception(gene_canditate,
                                                                                            exceptions, exceptions_path):
                cands.add(gene_canditate)
                if is_in_relevant_section(node):
                    gene = gene_dict[gene_canditate]
                    if gene not in snippet_dict:
                        snippet_dict[gene] = []
                    if snippet_type != 'none':
                        if snippet_type == 'long':
                            pm = parent_map[node]
                            s = ' '.join([t for t in pm.itertext()])
                            if not output_gene_occurrence:
                                snippet_dict[gene].append(s)
                            else:
                                snippet_dict[gene].append((gene_canditate, s))
                        else:
                            if not output_gene_occurrence:
                                snippet_dict[gene].append(gene_canditate + node.tail[:100] if node.tail else "")

                            else:
                                snippet_dict[gene].append((gene_canditate,
                                                           gene_canditate + (node.tail[:100] if node.tail else "")))
                    elif output_gene_occurrence:
                        snippet_dict[gene].append(gene_canditate)
                    if gene in tags:
                        tags[gene] += 1
                    else:
                        tags[gene] = 1
                    relevant_gene_mentions += 1

    output = dict()
    for gene, occurrences in tags.items():
        confidences = {}
        if gene_freq:
            confidences[GENES] = occurrences / relevant_gene_mentions
        if word_freq:
            confidences[WORD] = occurrences / size
        if raw_occurrences:
            confidences[RAW] = occurrences
        output[gene] = confidences
    return output, snippet_dict


# --- Markdown input (SCRUM-7052) ---------------------------------------------------------------
# The ABC converts every main PDF to Markdown (converted_merged_main), including papers with no
# PMCID, which get_genes cannot read. In ABC Markdown, <italic> is written *text*, and gene and
# species names are italic, so the nXML rules carry over:
#   - a candidate is an italic span that is exactly a gene synonym (longer than one character and
#     not an exception);
#   - it counts only in the body, not in the introduction.
# PDF-derived Markdown has no <body>/<sec> nesting to lean on: its sections are flat, and there can
# be front-matter debris before the introduction (an empty heading, "Citation", "RESEARCH
# ARTICLE"). So instead of nXML's "first <sec> of <body>", the sections up to and including the
# one headed Introduction/Background are skipped. Without such a heading, only the first section
# is skipped, as nXML does.

# *text* but not **bold**, and not a bullet or footnote marker ("* These authors ...")
MD_ITALIC = re.compile(r"(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])")
SOFT_HYPHEN = "\u00ad"
INTRODUCTION_HEADING = re.compile(r"^\W*(?:\d+(?:\.\d+)*\.?\s*)?(introduction|background)\b", re.IGNORECASE)


def _md_heading_text(heading: str) -> str:
    return heading.replace("*", "").replace("_", "").strip()


def _md_section_texts(section) -> typing.Iterator[str]:
    """Every text of a section that nXML's iter('italic') would see inside its <sec>."""
    for paragraph in section.paragraphs:
        yield paragraph.text
    for block in section.lists:
        yield from block.items
    for note in section.notes:
        yield note
    for figure in section.figures:
        yield from _md_figure_texts(figure)
    for table in section.tables:
        yield from _md_table_texts(table)
    for subsection in section.subsections:
        yield from _md_section_texts(subsection)


def _md_figure_texts(figure) -> typing.Iterator[str]:
    yield figure.caption
    yield from figure.caption_paragraphs


def _md_table_texts(table) -> typing.Iterator[str]:
    yield table.caption
    yield from table.foot_notes
    for row in table.rows:
        for cell in row:
            yield cell.text


# When the sections left after skipping the introduction hold less than this share of the
# paper's section text, they are not its body: a short paper with no section headings comes out
# as one section (headed by its title), and skipping that as the introduction leaves nothing
# (SCRUM-7052: 12 FB papers, mostly Doklady Biochemistry and Biophysics, kept 0-2% of their
# text and failed the italic gate). An introduction is a small part of a paper with headings.
MIN_BODY_SHARE = 0.1


def _words(texts: typing.List[str]) -> int:
    return sum(len(text.split()) for text in texts if text)


def md_body_texts(doc) -> typing.List[str]:
    """The texts of a parsed ABC Markdown document that count for gene candidates: the body
    sections after the introduction, plus figure and table captions and cells. When that leaves
    less than MIN_BODY_SHARE of the section text, every section counts."""
    sections = list(doc.sections)
    intro = next((i for i, s in enumerate(sections) if INTRODUCTION_HEADING.match(_md_heading_text(s.heading))),
                 None)
    first_counted = intro + 1 if intro is not None else 1
    texts: typing.List[str] = []
    for section in sections[first_counted:]:
        texts.extend(_md_section_texts(section))
    all_section_texts = [text for section in sections for text in _md_section_texts(section)]
    if _words(texts) < MIN_BODY_SHARE * _words(all_section_texts):
        texts = all_section_texts
    # PDF conversions keep figures and tables at document level, not in their section
    for figure in doc.figures:
        texts.extend(_md_figure_texts(figure))
    for table in doc.tables:
        texts.extend(_md_table_texts(table))
    # PDFX v2 can leave a soft hyphen after a real one ("Dcp-\u00ad1"); it is invisible in the PDF,
    # but would stop the gene name matching the dictionary
    return [t.replace(SOFT_HYPHEN, "") for t in texts if t]


def md_italic_density(doc) -> float:
    """Italic spans per 1,000 words in the texts get_genes_from_md reads.

    A PDF conversion that lost its italics still parses, but gives FlyBERT almost no gene
    candidates, so its "no genes" would be wrong. The density tells such a paper apart from
    one that keeps its italics (SCRUM-7052).
    """
    texts = md_body_texts(doc)
    words = sum(len(text.split()) for text in texts)
    if not words:
        return 0.0
    italics = sum(len(MD_ITALIC.findall(text)) for text in texts)
    return 1000.0 * italics / words


def md_document_italics(doc) -> int:
    """Italic spans in the whole document: every section (the introduction included), figure
    and table. A conversion that kept its italics has them in titles, species names and
    references even when the body names few genes; one that lost them has next to none."""
    texts = [text for section in doc.sections for text in _md_section_texts(section)]
    for figure in doc.figures:
        texts.extend(_md_figure_texts(figure))
    for table in doc.tables:
        texts.extend(_md_table_texts(table))
    return sum(len(MD_ITALIC.findall(text)) for text in texts if text)


def get_genes_from_md(doc, gene_dict: typing.Dict[str, str], exceptions_path: str):
    """get_genes for an ABC Markdown document (agr_abc_document_parsers Document), with the
    settings FlyBERT uses: snippet_type 'none', output_gene_occurrence True.

    Returns (output, snippet_dict) like get_genes: output maps each gene id to its (empty)
    confidences, snippet_dict maps it to every occurrence, spelled as in the paper.
    """
    output: typing.Dict[str, dict] = {}
    snippet_dict: typing.Dict[str, typing.List[str]] = {}
    for text in md_body_texts(doc):
        for match in MD_ITALIC.finditer(text):
            gene_canditate = match.group(1).strip()
            if gene_canditate in gene_dict and len(gene_canditate) > 1 and not is_exception(gene_canditate,
                                                                                            exceptions,
                                                                                            exceptions_path):
                gene = gene_dict[gene_canditate]
                snippet_dict.setdefault(gene, []).append(gene_canditate)
                output[gene] = {}
    return output, snippet_dict
