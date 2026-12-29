from __future__ import annotations

import random
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .names import HGNC, resolve

MIN_SCORE = 700
BETWEENNESS_SOURCES = 96
SEED = 42
PREFERRED_SOURCES = "HGNC|Gene_Name|BioMart_HUGO|Ensembl_HGNC"
COLUMNS = ["FE_log1p_PPI_degree", "FE_log1p_PPI_graph_degree", "FE_log1p_PPI_graph_avg_neighbor_degree",
           "FE_log1p_PPI_graph_weighted_degree", "FE_log1p_PPI_graph_max_neighbor_degree", "FE_graph_broker_score",
           "FE_weighted_degree_density", "PPI_graph_clustering", "PPI_graph_betweenness_approx"]


def protein_names(aliases: Path) -> dict[str, str]:
    alias = pd.read_csv(aliases, sep="\t", low_memory=False)
    alias.columns = ["protein", "alias", "source"]
    alias["alias"] = alias["alias"].astype(str).str.upper().str.strip()
    alias = alias[alias["source"].astype(str).str.contains(PREFERRED_SOURCES, case=False, na=False)]
    alias = alias.drop_duplicates(["protein", "alias"]).sort_values("source")
    names = {}
    for protein, name in alias[["protein", "alias"]].itertuples(index=False):
        names.setdefault(protein, name)
    return names


def edges(links: Path, names: dict[str, str]) -> pd.DataFrame:
    e = pd.read_csv(links, sep=" ", usecols=["protein1", "protein2", "combined_score"])
    e = e[e["combined_score"] >= MIN_SCORE]
    e = e.assign(g1=e["protein1"].map(names), g2=e["protein2"].map(names)).dropna(subset=["g1", "g2"])
    return e[e["g1"] != e["g2"]]


def graph(e: pd.DataFrame):
    adjacency, weights = defaultdict(set), defaultdict(float)
    for g1, g2, score in e[["g1", "g2", "combined_score"]].itertuples(index=False):
        key = tuple(sorted((g1, g2)))
        weights[key] = max(weights[key], score / 1000.0)
        adjacency[g1].add(g2)
        adjacency[g2].add(g1)
    return adjacency, weights


def clustering(node: str, adjacency) -> float:
    neighbors = adjacency.get(node, set())
    k = len(neighbors)
    if k < 2:
        return 0.0
    return sum(len(adjacency.get(n, set()) & neighbors) for n in neighbors) / (k * (k - 1))


def betweenness(adjacency, nodes: list[str]) -> dict[str, float]:
    node_set = set(nodes)
    sub = {g: sorted(adjacency.get(g, set()) & node_set) for g in nodes}
    active = [n for n, nbrs in sub.items() if nbrs]
    score = dict.fromkeys(nodes, 0.0)
    if len(active) < 3:
        return score
    sources = random.Random(SEED).sample(active, min(BETWEENNESS_SOURCES, len(active)))
    for s in sources:
        stack, pred = [], {w: [] for w in active}
        sigma, dist = dict.fromkeys(active, 0.0), dict.fromkeys(active, -1)
        sigma[s], dist[s] = 1.0, 0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in sub[v]:
                if dist[w] < 0:
                    queue.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = dict.fromkeys(active, 0.0)
        while stack:
            w = stack.pop()
            if sigma[w] > 0:
                for v in pred[w]:
                    delta[v] += sigma[v] * (1.0 + delta[w]) / sigma[w]
            if w != s:
                score[w] += delta[w]
    scale = len(active) / len(sources) / ((len(active) - 1) * (len(active) - 2))
    return {g: v * scale for g, v in score.items()}


def build(genes: list[str], links_path: Path, aliases_path: Path, hgnc_path: Path) -> pd.DataFrame:
    keys = [str(g).upper().strip() for g in genes]
    e = edges(links_path, protein_names(aliases_path))
    adjacency, weights = graph(e)
    names = resolve(keys, set(adjacency), HGNC(hgnc_path))
    nodes = sorted(set(names.values()))
    rows_degree = pd.concat([e["g1"], e["g2"]]).value_counts()
    full_degree = {g: len(n) for g, n in adjacency.items()}
    between = betweenness(adjacency, nodes)
    rows = []
    for k in keys:
        node = names.get(k)
        neighbors = adjacency.get(node, set()) if node else set()
        nd = [full_degree.get(n, 0) for n in neighbors]
        rows.append({
            "PPI_degree": float(rows_degree.get(node, 0)) if node else 0.0,
            "PPI_graph_degree": len(neighbors),
            "PPI_graph_weighted_degree": sum(weights[tuple(sorted((node, n)))] for n in neighbors),
            "PPI_graph_avg_neighbor_degree": float(np.mean(nd)) if nd else 0.0,
            "PPI_graph_max_neighbor_degree": max(nd) if nd else 0,
            "PPI_graph_clustering": clustering(node, adjacency) if node else 0.0,
            "PPI_graph_betweenness_approx": between.get(node, 0.0) if node else 0.0})
    t = pd.DataFrame(rows, index=genes).astype(float)
    for c in ["PPI_degree", "PPI_graph_degree", "PPI_graph_avg_neighbor_degree", "PPI_graph_weighted_degree",
              "PPI_graph_max_neighbor_degree"]:
        t[f"FE_log1p_{c}"] = np.log1p(t[c].clip(lower=0))
    t["FE_graph_broker_score"] = np.log1p(t["PPI_graph_degree"].clip(lower=0)) * t["PPI_graph_betweenness_approx"]
    t["FE_weighted_degree_density"] = t["PPI_graph_weighted_degree"] / (t["PPI_graph_degree"] + 1)
    return t[COLUMNS + ["PPI_degree", "PPI_graph_degree"]].rename_axis("Gene").reset_index()
