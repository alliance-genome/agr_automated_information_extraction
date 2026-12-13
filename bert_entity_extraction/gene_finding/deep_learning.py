"""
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
"""
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from transformers.utils import logging as transformers_logging
import logging
import os
import sys
import pubmed_parser as pp
import typing
from .get_genes import get_genes, get_genes_from_md
from utils.md_utils import AllianceMarkdown


logger = logging.getLogger(__name__)

model_pipeline = None
tokenizer_kwargs = {'padding': "max_length", 'truncation': True, 'max_length': 512}


def initialize(path_to_model):
    global model_pipeline
    if model_pipeline is None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        scibert = "allenai/scibert_scivocab_uncased"
        tokenizer = AutoTokenizer.from_pretrained(scibert, model_max_length=512)
        logger.info(f"Model path is {path_to_model}")
        model = AutoModelForSequenceClassification.from_pretrained(path_to_model, num_labels=2)
        # pipeline() logs "Device set to use cpu" as a warning on stderr, which the log
        # stream labels ERROR and alerts on every run (SCRUM-7136). Silence transformers'
        # warnings for this call only, so later ones still show.
        verbosity = transformers_logging.get_verbosity()
        transformers_logging.set_verbosity_error()
        try:
            model_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=-1)
        finally:
            transformers_logging.set_verbosity(verbosity)


def get_gene(fbrf, candidates, fbid_to_symbol):
    occurrences = set()
    for occurrence in candidates:
        occurrences.add(occurrence)
    out = fbid_to_symbol[fbrf] + " " + " ".join(str(candidates.count(cand)) + " " + cand for cand in occurrences)
    return out


def _read_paper(paper_file: str, gene_dict: typing.Dict[str, str], exceptions_path: str,
                abstract: typing.Optional[str]):
    """The abstract and the gene candidates of a PMC nXML or ABC Markdown (.md) paper, or None
    for any other file. A Markdown paper uses its own abstract, or the one passed in (the ABC
    reference's abstract) when the conversion found none."""
    if paper_file.endswith("nxml"):
        pubmed_dict = pp.parse_pubmed_xml(paper_file)  # dictionary output
        _, candidates = get_genes(paper_file, gene_dict, 'none', True,
                                  False, False, False, exceptions_path)
        return pubmed_dict["abstract"], candidates
    if paper_file.endswith(".md"):
        paper = AllianceMarkdown()
        paper.load_from_file(paper_file)
        _, candidates = get_genes_from_md(paper.doc, gene_dict, exceptions_path)
        return (paper.get_abstract() or abstract or ""), candidates
    return None


def get_genes_with_dl(paper_file: str, gene_dict: typing.Dict[str, str],
                      fbid_to_symbol: typing.Dict[str, str], exceptions_path: str,
                      abstract: typing.Optional[str] = None):
    paper = _read_paper(paper_file, gene_dict, exceptions_path, abstract) if os.path.isfile(paper_file) else None
    if paper is not None:
        abstract, candidates = paper
        if not candidates:
            logger.info(f"no italic gene candidates found in body of {paper_file}")
        else:
            # Each candidate is one model call on CPU, the slow part of a paper.
            logger.info(f"{len(candidates)} gene candidates in {paper_file}; scoring each with the model")
        results = {}
        for fbrf in candidates:
            gene = get_gene(fbrf, candidates[fbrf], fbid_to_symbol)
            input = gene + ". " + abstract
            results[fbrf] = transform(input)
        if results:
            return results, 1  # successfully found genes.
        else:
            return results, 0  # No genes found.
    else:
        logger.error("File does not exist or is not an nxml or md file: %s", paper_file)
        print("File does not exist or is not an nxml or md file: " + paper_file, file=sys.stderr)
        return {}, -1  # No nxml error


def transform(input):
    global model_pipeline
    # print error if model_pipeline is not initialized
    if model_pipeline is None:
        raise Exception("model_pipeline not initialized")
    result = model_pipeline(input, **tokenizer_kwargs)
    if result[0]["label"] == "LABEL_1":
        return result[0]["score"]
    else:
        return 1 - result[0]["score"]
