"""SCRUM-7052: compare FlyBERT on PMC nXML with FlyBERT on the ABC's merged Markdown.

A one-off evaluation, not run by cron. It writes nothing to the ABC. For each paper in the manifest
it runs FlyBERT twice:
  - nxml: what the nightly job does today (gene candidates and abstract from the PMC nXML);
  - md:   the proposed fallback for papers with no PMCID (candidates from converted_merged_main, its
          own abstract or else the ABC abstract).
Both runs use the same gene dictionary, exceptions list and model, so any difference comes from the
input. With --prod-tets it also checks the nxml run against the tags the nightly job sent, which
validates this harness.

Inputs (prepared beforehand, see the PR):
  --manifest     TSV: reference curie, PMCID, md5sum of converted_merged_main
  --md-dir       <reference id>.md files (AGRKB curie without the prefix)
  --nxml-dir     <reference id>.nxml files (NCBI efetch db=pmc)
  --synonyms     FlyBase fb_synonym_fb_*.tsv.gz (the gene dictionary)
  --model        a local copy of cgrivaz/FlyBaseGeneAbstractClassifier
  --abstracts    TSV: reference curie, ABC abstract (optional)
  --prod-tets    TSV: reference curie, entity, confidence_score, confidence_level (optional)

Outputs in --out-dir: genes.tsv (one row per paper and gene), papers.tsv and summary.txt.
"""
import argparse
import csv
import gzip
import logging
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gene_finding import deep_learning  # noqa: E402
from gene_finding.get_genes import get_genes, get_genes_from_md  # noqa: E402
from utils.md_utils import AllianceMarkdown  # noqa: E402

logger = logging.getLogger("compare_md_nxml")

HIGH = 0.7
MEDIUM = 0.5


def level(score: Optional[float]) -> str:
    if score is None:
        return ""
    return "HIGH" if score > HIGH else "MEDIUM" if score > MEDIUM else "LOW"


def load_gene_dict(synonyms_path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Dmel genes from the FlyBase synonym file, keyed like annotation_helper.get_ateam_dicts:
    every symbol, full name and synonym maps to FB:FBgn..., purely numeric names are skipped.
    Current symbols and full names are added last, so they win a collision with a synonym."""
    synonyms: Dict[str, str] = {}
    current: Dict[str, str] = {}
    fbid_to_symbol: Dict[str, str] = {}
    with gzip.open(synonyms_path, "rt") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 4 or not cols[0].startswith("FBgn") or cols[1] != "Dmel":
                continue
            fbid = "FB:" + cols[0]
            fbid_to_symbol[fbid] = cols[2]
            for name in cols[2:4]:
                if name:
                    current[name] = fbid
            for col in cols[4:6]:
                for name in col.split("|"):
                    if name:
                        synonyms[name] = fbid
    gene_dict = {name: fbid for name, fbid in {**synonyms, **current}.items() if not re.search(r"^\d+$", name)}
    return gene_dict, fbid_to_symbol


def read_tsv(path: Optional[str]):
    if not path:
        return []
    with open(path, newline="") as handle:
        return [row for row in csv.reader(handle, delimiter="\t") if row]


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "md-dir", "nxml-dir", "synonyms", "model", "out-dir"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--exceptions", help="exceptions file (default: an empty list)")
    parser.add_argument("--abstracts")
    parser.add_argument("--prod-tets")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    os.makedirs(args.out_dir, exist_ok=True)
    exceptions_path = args.exceptions or os.path.join(args.out_dir, "no_exceptions.txt")
    if not args.exceptions:
        open(exceptions_path, "w").close()
    gene_dict, fbid_to_symbol = load_gene_dict(args.synonyms)
    logger.info(f"{len(gene_dict)} gene names for {len(fbid_to_symbol)} Dmel genes")
    abstracts = {row[0]: row[1] for row in read_tsv(args.abstracts) if len(row) > 1}
    prod: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in read_tsv(args.prod_tets):
        prod[row[0]][row[1]] = float(row[2]) if row[2] else 0.0
    deep_learning.initialize(args.model)

    gene_rows = []
    paper_rows = []
    for curie, pmcid, _md5 in read_tsv(args.manifest):
        ref_id = curie.split(":", 1)[1]
        md_path = os.path.join(args.md_dir, ref_id + ".md")
        nxml_path = os.path.join(args.nxml_dir, ref_id + ".nxml")
        if not (os.path.getsize(md_path) and os.path.getsize(nxml_path)):
            paper_rows.append({"curie": curie, "pmcid": pmcid, "status": "missing input"})
            continue
        try:
            _, cand_nxml = get_genes(nxml_path, gene_dict, 'none', True, False, False, False, exceptions_path)
        except Exception as e:  # an nXML that is not a full-text article (efetch can return an error page)
            paper_rows.append({"curie": curie, "pmcid": pmcid, "status": f"nxml unreadable: {e}"})
            continue
        paper = AllianceMarkdown()
        paper.load_from_file(md_path)
        _, cand_md = get_genes_from_md(paper.doc, gene_dict, exceptions_path)

        start = time.monotonic()
        scores_nxml, _ = deep_learning.get_genes_with_dl(nxml_path, gene_dict, fbid_to_symbol, exceptions_path)
        nxml_seconds = time.monotonic() - start
        start = time.monotonic()
        scores_md, _ = deep_learning.get_genes_with_dl(md_path, gene_dict, fbid_to_symbol, exceptions_path,
                                                       abstract=abstracts.get(curie))
        md_seconds = time.monotonic() - start

        genes: Set[str] = set(cand_nxml) | set(cand_md) | set(prod.get(curie, {}))
        for gene in sorted(genes):
            gene_rows.append({
                "curie": curie, "gene": gene, "symbol": fbid_to_symbol.get(gene, ""),
                "nxml_count": len(cand_nxml.get(gene, [])), "md_count": len(cand_md.get(gene, [])),
                "nxml_score": round(scores_nxml[gene], 3) if gene in scores_nxml else "",
                "md_score": round(scores_md[gene], 3) if gene in scores_md else "",
                "nxml_level": level(scores_nxml.get(gene)), "md_level": level(scores_md.get(gene)),
                "prod_score": prod[curie].get(gene, "") if curie in prod else "",
            })
        high_nxml = {g for g, s in scores_nxml.items() if s > HIGH}
        high_md = {g for g, s in scores_md.items() if s > HIGH}
        high_prod = {g for g, s in prod.get(curie, {}).items() if s > HIGH}
        paper_rows.append({
            "curie": curie, "pmcid": pmcid, "status": "ok",
            "md_abstract_found": bool(paper.get_abstract()),
            "cand_nxml": len(cand_nxml), "cand_md": len(cand_md), "cand_both": len(set(cand_nxml) & set(cand_md)),
            "high_nxml": len(high_nxml), "high_md": len(high_md), "high_both": len(high_nxml & high_md),
            "high_prod": len(high_prod), "high_nxml_and_prod": len(high_nxml & high_prod),
            "nxml_seconds": round(nxml_seconds, 1), "md_seconds": round(md_seconds, 1),
        })
        logger.info(f"{curie}: candidates nxml {len(cand_nxml)} md {len(cand_md)}; "
                    f"HIGH nxml {len(high_nxml)} md {len(high_md)} both {len(high_nxml & high_md)}")

    for name, rows in (("genes.tsv", gene_rows), ("papers.tsv", paper_rows)):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(os.path.join(args.out_dir, name), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    ok = [p for p in paper_rows if p["status"] == "ok"]

    def total(key):
        return sum(p[key] for p in ok)

    def ratio(a, b):
        return f"{a}/{b} = {a / b:.1%}" if b else f"{a}/0"

    lines = [
        f"papers: {len(paper_rows)} in the manifest, {len(ok)} compared",
        f"markdown abstract found: {sum(1 for p in ok if p['md_abstract_found'])}/{len(ok)}",
        f"candidate genes: nxml {total('cand_nxml')}, md {total('cand_md')}, both {total('cand_both')}",
        f"  md recall of nxml candidates: {ratio(total('cand_both'), total('cand_nxml'))}",
        f"  md precision vs nxml candidates: {ratio(total('cand_both'), total('cand_md'))}",
        f"HIGH genes (> {HIGH}): nxml {total('high_nxml')}, md {total('high_md')}, both {total('high_both')}",
        f"  md recall of nxml HIGH: {ratio(total('high_both'), total('high_nxml'))}",
        f"  md precision vs nxml HIGH: {ratio(total('high_both'), total('high_md'))}",
        f"harness check, nxml HIGH vs the HIGH tags prod sent: "
        f"{ratio(total('high_nxml_and_prod'), total('high_prod'))} of prod's found, "
        f"{ratio(total('high_nxml_and_prod'), total('high_nxml'))} of ours in prod",
        f"papers with identical HIGH sets: {sum(1 for p in ok if p['high_nxml'] == p['high_md'] == p['high_both'])}"
        f"/{len(ok)}",
        f"runtime per paper (model on CPU): nxml {total('nxml_seconds') / max(len(ok), 1):.1f}s, "
        f"md {total('md_seconds') / max(len(ok), 1):.1f}s",
    ]
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
