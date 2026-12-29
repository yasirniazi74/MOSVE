from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .names import HGNC, resolve

USECOLS = ["Hugo_Symbol", "Tumor_Sample_Barcode", "FILTER", "Variant_Classification", "Variant_Type",
           "Protein_position", "SIFT", "PolyPhen", "DOMAINS", "CONTEXT", "t_depth", "t_alt_count"]
NON_SILENT = ["Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"]
TRUNCATING = ["Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins"]
HIGH_IMPACT = TRUNCATING + ["Splice_Site"]
DAMAGING = "probably|possibly|damaging"
COUNTS = ["SNV_Count", "Missense", "Nonsense", "Frameshift", "Silent", "Splice_Site", "Patients_Affected",
          "Hotspot_Max_Same_Position", "Hotspot_Recurrent_Position_Count", "Domain_Mutation_Count",
          "Domain_Unique_Count", "SIFT_Deleterious_Count", "PolyPhen_Damaging_Count"]
COLUMNS = ["Truncating_Ratio", "Pathogenicity_Score", "FE_log1p_Domain_Mutation_Count",
           "FE_log1p_Hotspot_Recurrent_Position_Count", "FE_hotspot_mutation_load", "FE_pathogenicity_mutation_load",
           "FE_high_impact_mutation_load", "FE_truncating_to_missense", "FE_non_silent_count",
           "FE_non_silent_per_patient", "FE_truncating_count", "FE_truncating_per_patient",
           "FE_log1p_PolyPhen_Damaging_Count", "FE_mutations_per_patient", "FE_log1p_SIFT_Deleterious_Count",
           "FE_log1p_Domain_Unique_Count", "Deleterious_Impact_Ratio", "Max_Tumor_VAF", "SNP_Fraction",
           "Indel_Fraction", "FE_log1p_SNV_Count", "FE_log1p_Missense", "FE_log1p_Splice_Site",
           "FE_log1p_Hotspot_Max_Same_Position", "FE_log1p_Patients_Affected", "FE_log1p_Frameshift",
           "FE_log1p_Silent", "FE_log1p_Nonsense", "Domain_Mutation_Ratio", "Protein_Position_Cluster_Score",
           "Hotspot_Fraction", "Mutation_Impact_Score", "Missense_Ratio", "C_to_T_Context_Ratio", "NonSilent_Ratio",
           "HighImpact_to_Context_Ratio", "CpG_Context_Ratio", "Silent_Ratio", "FE_domain_deleterious_load",
           "Mean_Tumor_VAF"]


RAW = ["SNV_Count", "Missense", "Nonsense", "Frameshift", "Silent", "Splice_Site", "Patients_Affected"]


def _protein_position(value) -> float:
    numbers = re.findall(r"\d+", str(value))
    return float(numbers[0]) if numbers else np.nan


def prepare(maf: pd.DataFrame, genes: set[str]) -> pd.DataFrame:
    maf = maf[maf["FILTER"].astype(str).eq("PASS") & maf["Hugo_Symbol"].isin(genes)].copy()
    maf["Protein_Pos_Num"] = maf["Protein_position"].map(_protein_position)
    depth = pd.to_numeric(maf["t_depth"], errors="coerce").fillna(0)
    alt = pd.to_numeric(maf["t_alt_count"], errors="coerce").fillna(0)
    maf["VAF"] = np.where(depth > 0, alt / depth, 0)
    maf["SIFT"] = maf["SIFT"].astype(str).str.lower()
    maf["PolyPhen"] = maf["PolyPhen"].astype(str).str.lower()
    maf["DOMAINS"] = maf["DOMAINS"].astype(str)
    maf["CONTEXT"] = maf["CONTEXT"].astype(str).str.upper()
    return maf


def _summarize(x: pd.DataFrame) -> pd.Series:
    n = len(x)
    vc = x["Variant_Classification"].astype(str)
    vt = x["Variant_Type"].astype(str)
    non_silent = vc.isin(NON_SILENT).sum()
    truncating = vc.isin(TRUNCATING).sum()
    positions = x["Protein_Pos_Num"].dropna().astype(int).value_counts()
    hot_max = int(positions.iloc[0]) if not positions.empty else 0
    recurrent = int((positions >= 2).sum()) if not positions.empty else 0
    pos = x["Protein_Pos_Num"]
    span = max(float(pos.max() - pos.min()), 1.0) if pos.notna().any() else 1.0
    domain = x["DOMAINS"].notna() & ~x["DOMAINS"].isin(["", ".", "nan", "NAN"])
    context = x["CONTEXT"].replace([".", "NAN", "NONE"], np.nan).dropna()
    n_context = max(len(context), 1)
    sift = x["SIFT"].str.contains("deleterious", na=False)
    polyphen = x["PolyPhen"].str.contains(DAMAGING, regex=True, na=False)
    return pd.Series({
        "SNV_Count": n,
        "Missense": (vc == "Missense_Mutation").sum(),
        "Nonsense": (vc == "Nonsense_Mutation").sum(),
        "Frameshift": vc.str.contains("Frame", na=False).sum(),
        "Silent": (vc == "Silent").sum(),
        "Splice_Site": (vc == "Splice_Site").sum(),
        "Patients_Affected": x["Tumor_Sample_Barcode"].nunique(),
        "NonSilent_Ratio": non_silent / max(1, n),
        "Truncating_Ratio": truncating / max(1, n),
        "Pathogenicity_Score": truncating + non_silent,
        "High_Impact_Ratio": truncating / max(1, n),
        "Missense_Ratio": (vc == "Missense_Mutation").sum() / max(1, n),
        "Silent_Ratio": (vc == "Silent").sum() / max(1, n),
        "Mutation_Impact_Score": 2 * truncating + non_silent,
        "Hotspot_Max_Same_Position": hot_max,
        "Hotspot_Recurrent_Position_Count": recurrent,
        "Hotspot_Fraction": hot_max / max(n, 1),
        "Protein_Position_Cluster_Score": recurrent / np.sqrt(span + 1),
        "Domain_Mutation_Count": int(domain.sum()),
        "Domain_Mutation_Ratio": float(domain.mean()) if n else 0.0,
        "Domain_Unique_Count": int(x.loc[domain, "DOMAINS"].nunique()),
        "SIFT_Deleterious_Count": int(sift.sum()),
        "PolyPhen_Damaging_Count": int(polyphen.sum()),
        "Deleterious_Impact_Ratio": (sift | polyphen).sum() / max(n, 1),
        "Mean_Tumor_VAF": float(x["VAF"].mean()),
        "Max_Tumor_VAF": float(x["VAF"].max()),
        "CpG_Context_Ratio": context.str.contains("CG", na=False).sum() / n_context,
        "C_to_T_Context_Ratio": context.str.contains("C.T|G.A", regex=True, na=False).sum() / n_context,
        "SNP_Fraction": (vt == "SNP").sum() / max(n, 1),
        "Indel_Fraction": vt.str.contains("INS|DEL", regex=True, na=False).sum() / max(n, 1),
        "HighImpact_to_Context_Ratio": vc.isin(HIGH_IMPACT).sum() / n_context,
    })


def derive(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in COUNTS:
        out[f"FE_log1p_{c}"] = np.log1p(df[c].clip(lower=0))
    snv, patients = df["SNV_Count"], df["Patients_Affected"]
    non_silent = df["Missense"] + df["Nonsense"] + df["Frameshift"] + df["Splice_Site"]
    truncating = df["Nonsense"] + df["Frameshift"] + df["Splice_Site"]
    out["FE_mutations_per_patient"] = snv / (patients + 1)
    out["FE_non_silent_count"] = non_silent
    out["FE_non_silent_per_patient"] = non_silent / (patients + 1)
    out["FE_truncating_count"] = truncating
    out["FE_truncating_per_patient"] = truncating / (patients + 1)
    out["FE_truncating_to_missense"] = truncating / (df["Missense"] + 1)
    out["FE_high_impact_mutation_load"] = df["High_Impact_Ratio"] * np.log1p(snv.clip(lower=0))
    out["FE_pathogenicity_mutation_load"] = df["Pathogenicity_Score"] * np.log1p(non_silent.clip(lower=0))
    out["FE_hotspot_mutation_load"] = df["Hotspot_Fraction"] * np.log1p(snv.clip(lower=0))
    out["FE_domain_deleterious_load"] = df["Domain_Mutation_Ratio"] * df["Deleterious_Impact_Ratio"]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build(genes: list[str], maf_path: Path, hgnc_path: Path) -> pd.DataFrame:
    keys = [str(g).upper().strip() for g in genes]
    maf = pd.read_csv(maf_path, sep="\t", low_memory=False, usecols=USECOLS)
    maf["Hugo_Symbol"] = maf["Hugo_Symbol"].astype(str).str.upper()
    names = resolve(keys, set(maf["Hugo_Symbol"]), HGNC(hgnc_path))
    maf = prepare(maf, set(names.values()))
    summary = maf.groupby("Hugo_Symbol").apply(_summarize)
    table = summary.reindex([names.get(k) for k in keys]).astype(float).fillna(0.0)
    table = derive(table)[COLUMNS + RAW]
    table.index = genes
    return table.rename_axis("Gene").reset_index()
