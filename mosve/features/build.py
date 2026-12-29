from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mosve.data import FEATURES, MATRIX, ROOT, SPLIT_FILE
from mosve.external import cptac, pcawg
from mosve.features import annotation, methylation, mutation, network, omics, sequence

RAW = ROOT / "data" / "raw_sources"
SOURCES = ROOT / "config" / "sources.json"
CPTAC_FEATURES = (ROOT / "config" / "cptac_features.txt").read_text(encoding="utf-8").split()


def cptac_matrix(cohort: str) -> Path:
    return MATRIX.parent / f"cptac_{cohort.lower()}_feature_matrix.csv"


def sources(raw: Path = RAW) -> dict[str, Path]:
    return {k: raw / v for k, v in json.loads(SOURCES.read_text(encoding="utf-8")).items()}


def table(genes: list[str], src: dict[str, Path]) -> pd.DataFrame:
    parts = [
        sequence.build(genes, src["cosmic_cds"], src["cosmic_transcripts"], src["hgnc"]),
        mutation.build(genes, src["mc3"], src["hgnc"]),
        omics.build(genes, src["cnv"], src["expression"], src["hgnc"]),
        methylation.build(genes, src["methylation"], src["methylation_manifest"], src["hgnc"]),
        annotation.build(genes, src["clinvar"], src["pathways"], src["hgnc"]),
        network.build(genes, src["string_links"], src["string_aliases"], src["hgnc"]),
    ]
    t = parts[0].set_index("Gene")
    for p in parts[1:]:
        t = t.join(p.set_index("Gene"))
    t["FE_cpg_promoter_meth"] = t["CpG_Density"].fillna(0) * t["Prom_Meth_Mean"]
    t["FE_expr_meth_interaction"] = t["Expr_CV"] * (t["Meth_Hyper_Ratio"] - t["Meth_Hypo_Ratio"])
    t["FE_pathway_graph_load"] = np.log1p(t["pathway_count_all"]) * np.log1p(t["PPI_graph_degree"])
    return t.reset_index()


def build(genes: list[str], src: dict[str, Path], features: list[str] = FEATURES) -> pd.DataFrame:
    return table(genes, src)[["Gene"] + features]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["main", "pcawg", "cptac", "benchmark"], default="main")
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    src = sources(args.raw)
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    if args.set == "main":
        genes = pd.read_csv(SPLIT_FILE, encoding="utf-8-sig")["Gene"].astype(str).tolist()
        build(genes, src).to_csv(MATRIX, index=False)
    elif args.set == "pcawg":
        genes = pd.read_csv(pcawg.GENES)["Gene"].astype(str).tolist()
        build(genes, src, pcawg.FEATURES).to_csv(pcawg.MATRIX, index=False)
    elif args.set == "benchmark":
        from mosve.benchmark import data as bench
        for network in ("cpdb", "string"):
            genes = bench.labelled_genes(network)["Gene"].tolist()
            build(genes, src).to_csv(bench.gene_matrix(network), index=False)
            nodes = bench.container(network)["genes"].tolist()
            build(nodes, src).to_csv(bench.node_matrix(network), index=False)
    else:
        base = pd.read_csv(MATRIX)
        for cohort in cptac.COHORTS:
            m = cptac.matrix(base, cohort, args.raw / "cptac", CPTAC_FEATURES, src["hgnc"])
            m.to_csv(cptac_matrix(cohort), index=False)


if __name__ == "__main__":
    main()
