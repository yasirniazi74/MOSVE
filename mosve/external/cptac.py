from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mosve.data import ROOT

COHORTS = ["CCRCC", "HNSCC"]
CCRCC_FILES = ROOT / "02_data" / "data_files" / "cptac_ccrcc_methylation_files.tsv"
HYPER, HYPO = 0.6, 0.3
MUTATION = ["NonSilent_Ratio", "Truncating_Ratio", "Pathogenicity_Score", "Missense_Ratio", "Silent_Ratio",
            "Mutation_Impact_Score", "Deleterious_Impact_Ratio", "Mean_Tumor_VAF", "Max_Tumor_VAF", "SNP_Fraction",
            "Indel_Fraction", "FE_log1p_SNV_Count", "FE_log1p_Missense", "FE_log1p_Nonsense", "FE_log1p_Frameshift",
            "FE_log1p_Silent", "FE_log1p_Splice_Site", "FE_log1p_Patients_Affected",
            "FE_log1p_SIFT_Deleterious_Count", "FE_log1p_PolyPhen_Damaging_Count", "FE_mutations_per_patient",
            "FE_non_silent_count", "FE_non_silent_per_patient", "FE_truncating_count", "FE_truncating_per_patient",
            "FE_truncating_to_missense", "FE_high_impact_mutation_load", "FE_pathogenicity_mutation_load"]
CNV = ["CNV_Mean", "CNV_STD", "CNV_Gain_Ratio", "CNV_Loss_Ratio", "CNV_Amplification_Ratio", "CNV_Deletion_Ratio",
       "FE_cnv_gain_loss_delta", "FE_cnv_amp_del_delta", "FE_cnv_instability"]
EXPRESSION = ["Expr_Mean", "Expr_STD", "Expr_Median", "Expr_CV", "FE_cnv_expression_load"]
METHYLATION = ["Meth_Mean", "Meth_STD", "Meth_Hyper_Ratio", "Meth_Hypo_Ratio", "Prom_Meth_Mean", "Prom_Meth_STD",
               "FE_log1p_Prom_Meth_Probe_Count", "FE_methylation_delta", "FE_promoter_methylation_confidence",
               "FE_expr_meth_interaction", "FE_cpg_promoter_meth"]
COHORT_COLUMNS = MUTATION + CNV + EXPRESSION + METHYLATION


def _one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"{folder}/{pattern}")
    return hits[0]


def _header(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return handle.readline().rstrip("\r\n").split("\t")[1:]


def meta_cases(folder: Path) -> set[str]:
    meta = pd.read_csv(_one(folder, "*_meta.txt"), sep="\t", dtype=str, keep_default_na=False)
    return set(meta.loc[meta["case_id"].ne("data_type"), "case_id"])


def ccrcc_methylation_files(folder: Path) -> pd.DataFrame:
    files = pd.read_csv(CCRCC_FILES, sep="\t", dtype=str)
    paths = [folder / "GDC_methylation" / i / n for i, n in zip(files["id"], files["filename"])]
    return pd.DataFrame({"Case": files["case_submitter_id"], "Path": paths})


def hnscc_samples(folder: Path, probe_matrix: Path) -> list[str]:
    ids = meta_cases(folder)
    for pattern in ["*RNAseq*Tumor.txt", "*CNV_gene_ratio_log2.txt", "*CNV_gene_gistic_level.txt",
                    "*methylation_gene_beta_value_Tumor.txt"]:
        ids &= set(_header(_one(folder, pattern)))
    return sorted(ids & set(_header(probe_matrix)))


def ensembl_symbols(hgnc: Path) -> dict[str, str]:
    t = pd.read_csv(hgnc, sep="\t", dtype=str, usecols=["symbol", "ensembl_gene_id"]).dropna()
    return dict(zip(t["ensembl_gene_id"].str.split(".").str[0], t["symbol"].str.upper()))


def _by_symbol(path: Path, samples: set[str], symbols: dict[str, str]) -> pd.DataFrame:
    m = pd.read_csv(path, sep="\t", index_col=0)
    ids = m.index.astype(str).str.split(".").str[0]
    m.index = pd.Index([symbols.get(i, i).upper() for i in ids])
    m = m.groupby(level=0).mean()
    return m[[c for c in samples if c in m.columns]].apply(pd.to_numeric, errors="coerce")


def expression_cnv(folder: Path, samples: set[str], symbols: dict[str, str]) -> pd.DataFrame:
    e = _by_symbol(_one(folder, "*RNAseq*Tumor.txt"), samples, symbols)
    c = _by_symbol(_one(folder, "*CNV_gene_ratio_log2.txt"), samples, symbols)
    expr = pd.DataFrame({"Expr_Mean": e.mean(1), "Expr_STD": e.std(1), "Expr_Median": e.median(1),
                         "Expr_CV": e.std(1) / (e.mean(1).abs() + 1e-6)})
    cnv = pd.DataFrame({"CNV_Mean": c.mean(1), "CNV_STD": c.std(1), "CNV_Gain_Ratio": (c > 0).mean(1),
                        "CNV_Loss_Ratio": (c < 0).mean(1), "CNV_Amplification_Ratio": (c >= 1).mean(1),
                        "CNV_Deletion_Ratio": (c <= -1).mean(1)})
    return expr.join(cnv, how="outer")


def mutation(folder: Path, samples: set[str]) -> pd.DataFrame:
    m = pd.read_csv(_one(folder, "*_somatic_mutation.maf"), sep="\t", low_memory=False)
    m["Gene"] = m["Hugo_Symbol"].astype(str).str.upper()
    m = m[m["Tumor_Sample_Barcode"].astype(str).isin(samples)]
    vc = m["Variant_Classification"].astype(str)
    g = m.groupby("Gene")
    out = pd.DataFrame({"SNV_Count": g.size()})
    for name, mask in [("Missense", vc.eq("Missense_Mutation")), ("Nonsense", vc.eq("Nonsense_Mutation")),
                       ("Frameshift", vc.str.contains("Frame", na=False)), ("Silent", vc.eq("Silent")),
                       ("Splice_Site", vc.eq("Splice_Site"))]:
        out[name] = m[mask].groupby("Gene").size().reindex(out.index, fill_value=0)
    out["Patients_Affected"] = g["Tumor_Sample_Barcode"].nunique()
    non_silent = out["Missense"] + out["Nonsense"] + out["Frameshift"] + out["Splice_Site"]
    truncating = out["Nonsense"] + out["Frameshift"]
    n = out["SNV_Count"].clip(lower=1)
    out["NonSilent_Ratio"] = non_silent / n
    out["Truncating_Ratio"] = truncating / n
    out["Pathogenicity_Score"] = truncating + non_silent
    out["High_Impact_Ratio"] = truncating / n
    out["Missense_Ratio"] = out["Missense"] / n
    out["Silent_Ratio"] = out["Silent"] / n
    out["Mutation_Impact_Score"] = 2 * truncating + non_silent
    out["Mean_Tumor_VAF"] = g["TumorVAF"].mean()
    out["Max_Tumor_VAF"] = g["TumorVAF"].max()
    out["SNP_Fraction"] = m.assign(z=m["Variant_Type"].eq("SNP")).groupby("Gene")["z"].mean()
    out["Indel_Fraction"] = m.assign(z=m["Variant_Type"].str.contains("INS|DEL", regex=True, na=False)).groupby("Gene")["z"].mean()
    out["SIFT_Deleterious_Count"] = m.assign(z=m["SIFT_pred"].astype(str).str.contains("D", na=False)).groupby("Gene")["z"].sum()
    out["PolyPhen_Damaging_Count"] = m.assign(
        z=m["Polyphen2_HDIV_pred"].astype(str).str.contains("D|P", regex=True, na=False)).groupby("Gene")["z"].sum()
    damaging = (out["SIFT_Deleterious_Count"] + out["PolyPhen_Damaging_Count"]).clip(upper=out["SNV_Count"])
    out["Deleterious_Impact_Ratio"] = damaging / (2 * n)
    return out.astype(float)


def promoter_pairs(annotation: Path, genes: set[str]) -> pd.DataFrame:
    ann = pd.read_csv(annotation, dtype=str, keep_default_na=False)
    rows = []
    for probe, names, regions in zip(ann["IlmnID"], ann["UCSC_RefGene_Name"], ann["UCSC_RefGene_Group"]):
        names, regions = str(names).split(";"), str(regions).split(";")
        if len(names) != len(regions):
            continue
        for gene, region in zip(names, regions):
            gene, region = gene.strip().upper(), region.strip()
            if gene in genes and region:
                rows.append((probe, gene, region))
    pairs = pd.DataFrame(rows, columns=["Probe", "Gene", "Region"]).drop_duplicates()
    pairs["Promoter"] = pairs["Region"].str.upper().str.contains("TSS200|TSS1500")
    return pairs


def _accumulate(values: np.ndarray) -> dict[str, np.ndarray]:
    valid = np.isfinite(values) & (values >= 0) & (values <= 1)
    v = np.where(valid, values, 0.0)
    return {"sum": v.sum(axis=1), "sumsq": (v * v).sum(axis=1), "n": valid.sum(axis=1).astype(float),
            "hyper": (valid & (values > HYPER)).sum(axis=1).astype(float),
            "hypo": (valid & (values < HYPO)).sum(axis=1).astype(float)}


def ccrcc_probe_stats(paths: list[Path]) -> pd.DataFrame:
    probes, columns = None, []
    for path in paths:
        f = pd.read_csv(path, sep="\t", header=None, names=["Probe", "Beta"], dtype={"Probe": str},
                        na_values=["NA", ""])
        if probes is None:
            probes = f["Probe"].to_numpy()
        elif not np.array_equal(probes, f["Probe"].to_numpy()):
            raise ValueError(f"probe order differs in {path}")
        columns.append(pd.to_numeric(f["Beta"], errors="coerce").to_numpy(float))
    return pd.DataFrame({"Probe": probes, **_accumulate(np.column_stack(columns))})


def hnscc_probe_stats(path: Path, samples: list[str]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, sep="\t", usecols=["Probe", *samples], chunksize=4000, na_values=["NA", ""],
                             low_memory=False):
        values = chunk[samples].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        parts.append(pd.DataFrame({"Probe": chunk["Probe"].astype(str).to_numpy(), **_accumulate(values)}))
    return pd.concat(parts, ignore_index=True)


def methylation(stats: pd.DataFrame, pairs: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    promoter = pairs[pairs["Promoter"]].merge(stats, on="Probe", how="inner", validate="many_to_one")
    agg = promoter.groupby("Gene")[["sum", "sumsq", "n", "hyper", "hypo"]].sum().reindex(genes)
    n = agg["n"].where(agg["n"] > 0)
    mean = agg["sum"] / n
    out = pd.DataFrame(index=genes)
    out["Meth_Mean"] = mean
    out["Meth_STD"] = np.sqrt(np.maximum(agg["sumsq"] / n - mean ** 2, 0))
    out["Meth_Hyper_Ratio"] = agg["hyper"] / n
    out["Meth_Hypo_Ratio"] = agg["hypo"] / n
    out["Prom_Meth_Mean"], out["Prom_Meth_STD"] = out["Meth_Mean"], out["Meth_STD"]
    annotated = pairs[pairs["Promoter"]].groupby("Gene")["Probe"].nunique().reindex(genes).fillna(0)
    observed = promoter[promoter["n"] > 0].groupby("Gene")["Probe"].nunique().reindex(genes)
    out["Prom_Meth_Probe_Count"] = np.where(annotated.eq(0), 0.0, observed)
    return out


def derive(t: pd.DataFrame) -> pd.DataFrame:
    for c in ["SNV_Count", "Missense", "Nonsense", "Frameshift", "Silent", "Splice_Site", "Patients_Affected",
              "SIFT_Deleterious_Count", "PolyPhen_Damaging_Count", "Prom_Meth_Probe_Count"]:
        t[f"FE_log1p_{c}"] = np.log1p(t[c].clip(lower=0))
    non_silent = t["Missense"] + t["Nonsense"] + t["Frameshift"] + t["Splice_Site"]
    truncating = t["Nonsense"] + t["Frameshift"] + t["Splice_Site"]
    patients = t["Patients_Affected"]
    t["FE_mutations_per_patient"] = t["SNV_Count"] / (patients + 1)
    t["FE_non_silent_count"] = non_silent
    t["FE_non_silent_per_patient"] = non_silent / (patients + 1)
    t["FE_truncating_count"] = truncating
    t["FE_truncating_per_patient"] = truncating / (patients + 1)
    t["FE_truncating_to_missense"] = truncating / (t["Missense"] + 1)
    t["FE_high_impact_mutation_load"] = t["High_Impact_Ratio"] * np.log1p(t["SNV_Count"])
    t["FE_pathogenicity_mutation_load"] = t["Pathogenicity_Score"] * np.log1p(non_silent)
    t["FE_cnv_gain_loss_delta"] = t["CNV_Gain_Ratio"] - t["CNV_Loss_Ratio"]
    t["FE_cnv_amp_del_delta"] = t["CNV_Amplification_Ratio"] - t["CNV_Deletion_Ratio"]
    t["FE_cnv_instability"] = t["CNV_Gain_Ratio"] + t["CNV_Loss_Ratio"] + t["CNV_Amplification_Ratio"] + t["CNV_Deletion_Ratio"]
    t["FE_cnv_expression_load"] = t["CNV_Mean"].abs() * t["Expr_CV"].abs()
    t["FE_methylation_delta"] = t["Meth_Hyper_Ratio"] - t["Meth_Hypo_Ratio"]
    t["FE_promoter_methylation_confidence"] = t["Prom_Meth_Mean"] * np.log1p(t["Prom_Meth_Probe_Count"])
    t["FE_expr_meth_interaction"] = t["Expr_CV"] * (t["Meth_Hyper_Ratio"] - t["Meth_Hypo_Ratio"])
    t["FE_cpg_promoter_meth"] = t["CpG_Density"] * t["Prom_Meth_Mean"]
    return t


def cohort_features(cohort: str, raw: Path, genes: list[str], cpg_density: pd.Series, hgnc: Path) -> pd.DataFrame:
    folder = raw / cohort
    keys = [str(g).upper().strip() for g in genes]
    pairs = promoter_pairs(raw / "EPIC_ilm10b4_hg19_probe_gene_region_annotation.csv", set(keys))
    if cohort == "CCRCC":
        files = ccrcc_methylation_files(folder)
        samples = set(files["Case"])
        stats = ccrcc_probe_stats(files["Path"].tolist())
    else:
        probe_matrix = raw / "HNSCC_probe_level" / "HS_CPTAC_HNSCC_Methylation_betaValue_Probe_level_Tumor.cct"
        ids = hnscc_samples(folder, probe_matrix)
        samples = set(ids)
        stats = hnscc_probe_stats(probe_matrix, ids)
    t = pd.DataFrame(index=keys)
    t = t.join(expression_cnv(folder, samples, ensembl_symbols(hgnc)))
    t = t.join(mutation(folder, samples))
    t = t.join(methylation(stats, pairs, keys))
    t["CpG_Density"] = cpg_density.set_axis(keys).to_numpy()
    t = derive(t)
    t.index = genes
    return t[COHORT_COLUMNS]


def matrix(base: pd.DataFrame, cohort: str, raw: Path, features: list[str], hgnc: Path) -> pd.DataFrame:
    base = base.set_index("Gene")
    cohort_part = cohort_features(cohort, raw, base.index.tolist(), base["CpG_Density"], hgnc)
    out = base.drop(columns=[c for c in COHORT_COLUMNS if c in base.columns]).join(cohort_part)
    out["FE_log1p_PPI_degree"] = out["FE_log1p_PPI_graph_degree"]
    return out[features].replace([np.inf, -np.inf], np.nan).reset_index()
