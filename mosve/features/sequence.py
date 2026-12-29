from __future__ import annotations

import re
from collections import Counter
from itertools import product
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd

CODON_TABLE = {
    "ATA": "I", "ATC": "I", "ATT": "I", "ATG": "M", "ACA": "T", "ACC": "T", "ACG": "T", "ACT": "T",
    "AAC": "N", "AAT": "N", "AAA": "K", "AAG": "K", "AGC": "S", "AGT": "S", "AGA": "R", "AGG": "R",
    "CTA": "L", "CTC": "L", "CTG": "L", "CTT": "L", "CCA": "P", "CCC": "P", "CCG": "P", "CCT": "P",
    "CAC": "H", "CAT": "H", "CAA": "Q", "CAG": "Q", "CGA": "R", "CGC": "R", "CGG": "R", "CGT": "R",
    "GTA": "V", "GTC": "V", "GTG": "V", "GTT": "V", "GCA": "A", "GCC": "A", "GCG": "A", "GCT": "A",
    "GAC": "D", "GAT": "D", "GAA": "E", "GAG": "E", "GGA": "G", "GGC": "G", "GGG": "G", "GGT": "G",
    "TCA": "S", "TCC": "S", "TCG": "S", "TCT": "S", "TTC": "F", "TTT": "F", "TTA": "L", "TTG": "L",
    "TAC": "Y", "TAT": "Y", "TAA": "*", "TAG": "*", "TGC": "C", "TGT": "C", "TGA": "*", "TGG": "W",
}
HYDROPHOBIC, POLAR, CHARGED, AROMATIC = set("AILMFWV"), set("STNQY"), set("KRDE"), set("FWY")
DINUCLEOTIDES = ["di_" + "".join(p) for p in product("ACGT", repeat=2) if "".join(p) != "CG"]
TRINUCLEOTIDES = ["k3_" + "".join(p) for p in product("ACGT", repeat=3)]
NAMED = ["Seq_Length", "GC_Content", "GC_Skew", "AT_Skew", "GC1", "GC2", "GC3", "CpG_Density", "CpG_OE",
         "Entropy_1mer", "Entropy_2mer", "FE_gc_entropy_balance", "Hydrophobic_Ratio", "Polar_Ratio",
         "Charged_Ratio", "Aromatic_Ratio", "Stop_Codon_Fraction"]
COLUMNS = NAMED + DINUCLEOTIDES + TRINUCLEOTIDES


def translate(seq: str) -> str:
    return "".join(CODON_TABLE.get(seq[i:i + 3], "X") for i in range(0, len(seq) - 2, 3))


def _gc_at(seq: str, pos: int) -> float:
    v = seq[pos::3]
    return sum(x in "GC" for x in v) / max(len(v), 1)


def _entropy(counts: Counter, total: int) -> float:
    return -sum((v / total) * log2(v / total) for v in counts.values() if v > 0)


def features(seq: str) -> dict[str, float]:
    seq = seq.upper()
    L = max(len(seq), 1)
    aa = translate(seq)
    n_aa = max(1, len(aa))
    G, C, A, T = (seq.count(b) for b in "GCAT")
    di = Counter(seq[i:i + 2] for i in range(L - 1))
    k3 = Counter(seq[i:i + 3] for i in range(L - 2))
    exp_cg = C * G / L
    row = {
        "Seq_Length": L,
        "GC_Content": (G + C) / L,
        "GC_Skew": (G - C) / max(1, G + C),
        "AT_Skew": (A - T) / max(1, A + T),
        "GC1": _gc_at(seq, 0), "GC2": _gc_at(seq, 1), "GC3": _gc_at(seq, 2),
        "CpG_Density": seq.count("CG") / L,
        "CpG_OE": seq.count("CG") / exp_cg if exp_cg > 0 else 0,
        "Entropy_1mer": _entropy(Counter(seq), L),
        "Entropy_2mer": _entropy(di, max(L - 1, 1)),
        "Hydrophobic_Ratio": sum(a in HYDROPHOBIC for a in aa) / n_aa,
        "Polar_Ratio": sum(a in POLAR for a in aa) / n_aa,
        "Charged_Ratio": sum(a in CHARGED for a in aa) / n_aa,
        "Aromatic_Ratio": sum(a in AROMATIC for a in aa) / n_aa,
        "Stop_Codon_Fraction": aa.count("*") / n_aa,
    }
    row["FE_gc_entropy_balance"] = row["GC_Content"] * row["Entropy_2mer"]
    for name in DINUCLEOTIDES:
        row[name] = di.get(name[3:], 0) / max(L - 1, 1)
    for name in TRINUCLEOTIDES:
        row[name] = k3.get(name[3:], 0) / max(L - 2, 1)
    return row


def complete_cds(seq: str) -> bool:
    return len(seq) % 3 == 0 and seq[-3:] in ("TAA", "TAG", "TGA") and set(seq) <= set("ACGT")


def canonical_cds(fasta: Path, transcripts: Path) -> pd.DataFrame:
    rows, header, parts = [], None, []
    with open(fasta) as handle:
        for line in handle:
            if line.startswith(">"):
                if header:
                    rows.append((*header, "".join(parts)))
                fields = line[1:].split()
                header, parts = (fields[0], fields[1]), []
            else:
                parts.append(line.strip().upper())
    rows.append((*header, "".join(parts)))
    cds = pd.DataFrame(rows, columns=["Symbol", "Transcript", "CDS"])
    tx = pd.read_csv(transcripts, sep="\t")
    canonical = set(tx.loc[tx["IS_CANONICAL"].eq("y"), "TRANSCRIPT_ACCESSION"])
    cds = cds[cds["Transcript"].isin(canonical)].sort_values(["Symbol", "Transcript"]).drop_duplicates("Symbol")
    return cds.set_index("Symbol")


def map_symbols(genes: list[str], available: set[str], hgnc: Path) -> dict[str, str | None]:
    table = pd.read_csv(hgnc, sep="\t", usecols=["symbol", "alias_symbol", "prev_symbol"], dtype=str).fillna("")
    table["symbol"] = table["symbol"].str.upper()
    lookup: dict[str, dict[str, set]] = {"prev_symbol": {}, "alias_symbol": {}}
    for column in lookup:
        for symbol, values in zip(table["symbol"], table[column]):
            for v in filter(None, values.upper().split("|")):
                lookup[column].setdefault(v.strip(), set()).add(symbol)
    upper = {s.upper(): s for s in available}
    current = set(table["symbol"])
    out = {}
    for gene in genes:
        query = gene
        m = re.fullmatch(r"(\d+)-SEP", gene)
        if m:
            query = f"SEPT{m.group(1)}"
        hit = upper.get(query)
        if hit is None and query not in current:
            for column in ("prev_symbol", "alias_symbol"):
                candidates = {s for s in lookup[column].get(query, set()) if s in upper}
                if len(candidates) == 1:
                    hit = upper[candidates.pop()]
                    break
        out[gene] = hit
    return out


def build(genes: list[str], fasta: Path, transcripts: Path, hgnc: Path) -> pd.DataFrame:
    cds = canonical_cds(fasta, transcripts)
    keys = [str(g).upper().strip() for g in genes]
    mapping = map_symbols(sorted(set(keys)), set(cds.index), hgnc)
    rows = {}
    for gene, key in zip(genes, keys):
        symbol = mapping.get(key)
        if symbol is None or not complete_cds(cds.at[symbol, "CDS"]):
            rows[gene] = {c: np.nan for c in COLUMNS}
        else:
            rows[gene] = features(cds.at[symbol, "CDS"])
    return pd.DataFrame.from_dict(rows, orient="index")[COLUMNS].rename_axis("Gene").reset_index()
