from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


def _split(value: str) -> list[str]:
    return [x.strip() for x in value.upper().split("|") if x.strip()]


class HGNC:
    def __init__(self, path: Path):
        table = pd.read_csv(path, sep="\t", dtype=str, usecols=["symbol", "alias_symbol", "prev_symbol"]).fillna("")
        self.symbol = table["symbol"].str.upper().tolist()
        self.previous = [_split(v) for v in table["prev_symbol"]]
        self.alias = [_split(v) for v in table["alias_symbol"]]
        self.current = {s: i for i, s in enumerate(self.symbol)}
        self.by_previous, self.by_alias = defaultdict(set), defaultdict(set)
        for i, names in enumerate(self.previous):
            for n in names:
                self.by_previous[n].add(i)
        for i, names in enumerate(self.alias):
            for n in names:
                self.by_alias[n].add(i)

    def record(self, gene: str) -> int | None:
        if gene in self.current:
            return self.current[gene]
        for index in (self.by_previous, self.by_alias):
            hits = index.get(gene, set())
            if len(hits) == 1:
                return next(iter(hits))
        return None

    def tiers(self, gene: str) -> list[list[str]]:
        i = self.record(gene)
        if i is None:
            return []
        return [[self.symbol[i]], self.previous[i], self.alias[i]]


def resolve(genes: list[str], vocabulary: set[str], hgnc: HGNC) -> dict[str, str]:
    cohort = set(genes)
    names = {}
    for gene in genes:
        if gene in vocabulary:
            names[gene] = gene
            continue
        tiers = hgnc.tiers(gene)
        for tier in tiers:
            hits = [n for n in dict.fromkeys(tier) if n in vocabulary and n not in cohort
                    and (n not in hgnc.current or n == tiers[0][0])]
            if len(hits) == 1:
                names[gene] = hits[0]
            if hits:
                break
    claimed = pd.Series(names).value_counts()
    return {g: n for g, n in names.items() if claimed[n] == 1}
