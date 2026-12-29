from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .names import HGNC, resolve

CLINVAR_COLUMNS = ["FE_log1p_ClinVar_Uncertain_Count", "FE_log1p_ClinVar_Indel_Count",
                   "FE_log1p_ClinVar_Structural_Count", "FE_log1p_ClinVar_Benign_Count", "FE_clinvar_pathogenic_net",
                   "FE_log1p_ClinVar_Pathogenic_Count", "FE_log1p_ClinVar_Total_Variants", "ClinVar_Pathogenic_Ratio",
                   "FE_clinvar_reviewed_pathogenic_burden", "FE_log1p_ClinVar_Reviewed_Pathogenic",
                   "FE_log1p_ClinVar_SNV_Count"]
PATHWAY_COLUMNS = ["pathway_count_all", "FE_log1p_pathway_count_all"]
COLUMNS = CLINVAR_COLUMNS + PATHWAY_COLUMNS
COUNTS = ["ClinVar_Total_Variants", "ClinVar_Pathogenic_Count", "ClinVar_Benign_Count", "ClinVar_Uncertain_Count",
          "ClinVar_Reviewed_Pathogenic", "ClinVar_SNV_Count", "ClinVar_Indel_Count", "ClinVar_Structural_Count"]


def clinvar(path: Path, keys: list[str], hgnc: HGNC) -> pd.DataFrame:
    cv = pd.read_csv(path, sep="\t", low_memory=False,
                     usecols=["VariationID", "GeneSymbol", "ClinicalSignificance", "Type", "ReviewStatus"])
    cv["GeneSymbol"] = cv["GeneSymbol"].astype(str).str.upper()
    names = resolve(keys, set(cv["GeneSymbol"]), hgnc)
    cv = cv[cv["GeneSymbol"].isin(set(names.values()))]
    sig = cv["ClinicalSignificance"].str.lower()
    typ = cv["Type"].str.lower()
    rev = cv["ReviewStatus"].str.lower()
    flags = pd.DataFrame({
        "GeneSymbol": cv["GeneSymbol"],
        "ClinVar_Total_Variants": cv["VariationID"].notna(),
        "ClinVar_Pathogenic_Count": sig.str.contains("pathogenic", na=False),
        "ClinVar_Benign_Count": sig.str.contains("benign", na=False),
        "ClinVar_Uncertain_Count": sig.str.contains("uncertain", na=False),
        "ClinVar_Reviewed_Pathogenic": rev.str.contains("expert|guideline", na=False),
        "ClinVar_SNV_Count": typ.str.contains("single nucleotide", na=False),
        "ClinVar_Indel_Count": typ.str.contains("deletion|insertion", na=False),
        "ClinVar_Structural_Count": typ.str.contains("duplication|copy|structural", na=False)})
    counts = flags.groupby("GeneSymbol").sum().astype(float)
    counts["ClinVar_Pathogenic_Ratio"] = counts["ClinVar_Pathogenic_Count"] / counts["ClinVar_Total_Variants"].clip(1)
    t = counts.reindex([names.get(k) for k in keys]).set_axis(keys).fillna(0.0)
    for c in COUNTS:
        t[f"FE_log1p_{c}"] = np.log1p(t[c].clip(lower=0))
    total = t["ClinVar_Total_Variants"]
    t["FE_clinvar_pathogenic_net"] = (t["ClinVar_Pathogenic_Count"] - t["ClinVar_Benign_Count"]) / (total + 1)
    t["FE_clinvar_reviewed_pathogenic_burden"] = t["ClinVar_Reviewed_Pathogenic"] / (total + 1)
    return t[CLINVAR_COLUMNS + COUNTS]


def pathways(path: Path, keys: list[str], hgnc: HGNC) -> pd.DataFrame:
    members = defaultdict(set)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            for g in parts[2:]:
                members[g.strip().upper()].add(parts[0])
    names = resolve(keys, set(members), hgnc)
    count = pd.Series([len(members[names[k]]) if k in names else 0 for k in keys], index=keys, dtype=float)
    return pd.DataFrame({"pathway_count_all": count, "FE_log1p_pathway_count_all": np.log1p(count)})


def build(genes: list[str], clinvar_path: Path, pathway_path: Path, hgnc_path: Path) -> pd.DataFrame:
    keys = [str(g).upper().strip() for g in genes]
    hgnc = HGNC(hgnc_path)
    t = pd.concat([clinvar(clinvar_path, keys, hgnc), pathways(pathway_path, keys, hgnc)], axis=1)
    t.index = genes
    return t[COLUMNS + COUNTS].rename_axis("Gene").reset_index()
