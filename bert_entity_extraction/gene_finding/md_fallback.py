"""SCRUM-7052: the paper FlyBERT reads for a gene extraction job.

FlyBERT reads the PMC nXML. A paper with no PMCID has none, and its job used to fail ("NO PMCID");
about 1,000 FlyBase papers are stuck that way. Those papers have the ABC's Markdown of their main
PDF (converted_merged_main), which keeps gene names in italics, so FlyBERT reads that instead.

A paper whose Markdown has (next to) no italics gives FlyBERT no gene names to read. FlyBase
treats it as having no gene data, like a paper with no gene candidates (2026-12-10): the job
records "no gene data" and succeeds. A paper with no Markdown, or one that cannot be read, still
fails, so it can be retried once it has a conversion.
FlyBase asked for the tags from Markdown to look the same as the ones from nXML: same source,
no marking.
"""
import logging
import os
import typing

from utils.abc_utils import _try_download_main_md, get_reference_title_and_abstract
from utils.md_utils import AllianceMarkdown

from .get_genes import md_document_italics, md_italic_density

logger = logging.getLogger(__name__)

# Italic spans per 1,000 words of body text below which a Markdown paper is not used: its PDF
# conversion lost the italics. Set from the SCRUM-7052 comparison with nXML on 41 FB papers with
# PDFX v1 Markdown: at >= 2, 33 papers are kept, with 65% of nXML's HIGH genes found (precision
# 92%), against 50% for all 41; a higher bar keeps fewer papers for little gain (>= 8: 24 papers,
# 69%). To be checked again on PDFX v2 output.
MIN_ITALICS_PER_1000_WORDS = 2.0
# ... unless the whole document has at least this many italic spans: then the conversion kept its
# italics and the body just names few genes (ecotoxicology, biomechanics, methods papers). Of the
# 36 FB papers that failed the density gate on 2026-12-09, 10 kept their italics this way; of the
# old conversions that lost them (TEI, PDFX v1), only 5 of 144 reach it (SCRUM-7052).
MIN_DOCUMENT_ITALICS = 10

# reasons a paper has no Markdown FlyBERT can use
NO_MD = "no_md"
UNREADABLE_MD = "unreadable_md"
FEW_ITALICS = "few_italics"


class MarkdownPaper(typing.NamedTuple):
    path: str
    # the ABC reference's abstract, only when the Markdown has none of its own
    abstract: typing.Optional[str]
    italics_per_1000_words: float


def markdown_for_reference(reference_curie: str, output_dir: str, mod_abbreviation: str
                           ) -> typing.Tuple[typing.Optional[MarkdownPaper], typing.Optional[str]]:
    """Download the reference's converted_merged_main Markdown into output_dir and check it.

    Returns (paper, None) when FlyBERT can read it, else (None, reason): NO_MD, UNREADABLE_MD or
    FEW_ITALICS. A Markdown file that is not used is removed again.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not _try_download_main_md(reference_curie, output_dir, mod_abbreviation):
        return None, NO_MD
    path = os.path.join(output_dir, reference_curie.replace(":", "_") + ".md")
    try:
        paper = AllianceMarkdown()
        paper.load_from_file(path)
        density = md_italic_density(paper.doc)
        document_italics = md_document_italics(paper.doc)
        has_abstract = bool(paper.get_abstract())
    except Exception:
        logger.exception(f"Cannot read the Markdown of {reference_curie}")
        remove_file(path)
        return None, UNREADABLE_MD
    if density < MIN_ITALICS_PER_1000_WORDS and document_italics < MIN_DOCUMENT_ITALICS:
        logger.info(f"Markdown of {reference_curie} has {density:.1f} italics per 1,000 words of body "
                    f"and {document_italics} in all, below {MIN_ITALICS_PER_1000_WORDS:g} and "
                    f"{MIN_DOCUMENT_ITALICS}: not used")
        remove_file(path)
        return None, FEW_ITALICS
    abstract = None
    if not has_abstract:
        try:
            _title, abstract = get_reference_title_and_abstract(reference_curie)
        except Exception:
            # the model still scores the genes, with no abstract after them
            logger.warning(f"No abstract in the Markdown of {reference_curie}, and the ABC's could not be read")
    return MarkdownPaper(path, abstract or None, density), None


def remove_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
