from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .names import HGNC, resolve

COLUMNS = ["Meth_Hyper_Ratio", "FE_methylation_delta", "Meth_Hypo_Ratio", "FE_log1p_Prom_Meth_Probe_Count",
           "Meth_Mean", "Prom_Meth_Mean", "Meth_STD", "FE_promoter_methylation_confidence", "Prom_Meth_STD"]
HYPER, HYPO = 0.6, 0.3


def manifest(path: Path) -> pd.DataFrame:
    with open(path, encoding="latin1", errors="ignore") as handle:
        header = next(i for i, line in enumerate(handle) if "ilmnid" in line.lower())
    m = pd.read_csv(path, skiprows=header, low_memory=False, encoding="latin1",
                    usecols=lambda c: c.strip().lower() in ("ilmnid", "ucsc_refgene_name", "ucsc_refgene_group"))
    m.columns = [c.strip().lower() for c in m.columns]
    return m.rename(columns={"ilmnid": "probe", "ucsc_refgene_name": "gene", "ucsc_refgene_group": "group"})


def promoter_probes(m: pd.DataFrame, genes: set[str]) -> pd.DataFrame:
    m = m.assign(gene=m["gene"].fillna("").astype(str), group=m["group"].fillna("").astype(str))
    p = m[m["group"].str.contains("TSS200|TSS1500", case=False, na=False) & (m["gene"] != "")][["probe", "gene"]]
    p = p.assign(gene=p["gene"].str.split(";")).explode("gene")
    p["gene"] = p["gene"].str.strip().str.upper()
    return p[p["gene"].isin(genes)].dropna().reset_index(drop=True)


def probe_means(path: Path, probes: set[str]) -> pd.Series:
    parts = []
    for chunk in pd.read_csv(path, sep="\t", index_col=0, chunksize=1000):
        chunk = chunk[chunk.index.isin(probes)]
        if len(chunk):
            parts.append(chunk.apply(pd.to_numeric, errors="coerce").mean(axis=1))
    return pd.concat(parts)


def build(genes: list[str], beta_path: Path, manifest_path: Path, hgnc_path: Path) -> pd.DataFrame:
    keys = [str(g).upper().strip() for g in genes]
    m = manifest(manifest_path)
    vocabulary = {t.strip().upper() for v in m["gene"].dropna() for t in str(v).split(";") if t.strip()}
    names = resolve(keys, vocabulary, HGNC(hgnc_path))
    pairs = promoter_probes(m, set(names.values()))
    values = pairs.assign(beta=pairs["probe"].map(probe_means(beta_path, set(pairs["probe"])))).dropna()
    g = values.groupby("gene")["beta"]
    mean = g.mean()
    std = np.sqrt((g.apply(lambda x: (x ** 2).mean()) - mean ** 2).clip(lower=0))
    stats = pd.DataFrame({
        "Meth_Mean": mean, "Meth_STD": std,
        "Meth_Hyper_Ratio": values.assign(h=values["beta"] > HYPER).groupby("gene")["h"].mean(),
        "Meth_Hypo_Ratio": values.assign(h=values["beta"] < HYPO).groupby("gene")["h"].mean(),
        "Prom_Meth_Probe_Count": g.size()})
    stats["Prom_Meth_Mean"], stats["Prom_Meth_STD"] = stats["Meth_Mean"], stats["Meth_STD"]
    t = stats.reindex([names.get(k) for k in keys]).set_axis(keys).astype(float).fillna(0.0)
    t["FE_log1p_Prom_Meth_Probe_Count"] = np.log1p(t["Prom_Meth_Probe_Count"])
    t["FE_methylation_delta"] = t["Meth_Hyper_Ratio"] - t["Meth_Hypo_Ratio"]
    t["FE_promoter_methylation_confidence"] = t["Prom_Meth_Mean"] * np.log1p(t["Prom_Meth_Probe_Count"])
    t.index = genes
    return t[COLUMNS + ["Prom_Meth_Probe_Count"]].rename_axis("Gene").reset_index()
