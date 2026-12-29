from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from mosve.benchmark import data, methods, stats
from mosve.data import ROOT
from mosve.model import select_features

OUT = ROOT / "results" / "benchmark"
PREDICTIONS = OUT / "predictions"
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def prediction_file(evaluation: str, method: str) -> Path:
    return PREDICTIONS / f"{evaluation}__{re.sub(r'[^A-Za-z0-9]+', '-', method).strip('-')}.csv"


def _frame(t: dict, s: dict, method: str, score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"Repeat": s["Repeat"], "Fold": s["Fold"], "Gene": t["genes"][s["test"]],
                         "Label": t["y"][s["test"]], "Method": method, "Score": score})


def _selected(t: dict, s: dict) -> list[str]:
    return select_features(t["X"].iloc[s["train"]], pd.Series(t["y"][s["train"]]))


def _cpu(t: dict, s: dict, method: str) -> pd.DataFrame:
    sel = _selected(t, s)
    Xtr, Xte, ytr = t["X"].iloc[s["train"]][sel], t["X"].iloc[s["test"]][sel], t["y"][s["train"]]
    if method == "MOSVE":
        score = methods.fit_mosve(Xtr, ytr, Xte)
    elif method == "20/20+":
        score = methods.fit_2020plus(Xtr.to_numpy(float), ytr, Xte.to_numpy(float))
    else:
        score = methods.fit_dorge(Xtr.to_numpy(float), ytr, Xte.to_numpy(float))
    return _frame(t, s, method, score)


def _gpu(t: dict, s: dict, method: str, ns: dict | None) -> pd.DataFrame:
    from mosve.benchmark import emogi
    sel = _selected(t, s)
    if method == "Trans-Driver":
        score = methods.fit_transdriver(t["X"].iloc[s["train"]][sel].to_numpy(float), t["y"][s["train"]],
                                        t["X"].iloc[s["test"]][sel].to_numpy(float), ns)
    else:
        score = emogi.fit(t["X"][sel], t["y"], s["train"], s["test"], emogi.identity_supports(len(t["y"])))
    return _frame(t, s, method, score)


def predict(evaluation: str, names: list[str], repeats: int, n_jobs: int, trans_driver: Path) -> None:
    t, splits = data.task(evaluation, repeats)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    ns = methods.trans_driver_classes(trans_driver) if "Trans-Driver" in names else None
    for method in names:
        if method in methods.GPU_METHODS:
            parts = [_gpu(t, s, method, ns) for s in splits]
        else:
            parts = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_cpu)(t, s, method) for s in splits)
        p = pd.concat(parts, ignore_index=True)
        p.insert(0, "Evaluation", evaluation)
        p.to_csv(prediction_file(evaluation, method), index=False)
        print(f"{data.EVALUATIONS[evaluation]} | {method}: {len(splits)} splits", flush=True)


def gcn(network: str, repeats: int) -> None:
    from mosve.benchmark import emogi
    t, splits = data.task(network, repeats)
    c = data.container(network, with_network=True)
    nodes = c["genes"]
    X = data.features(data.node_matrix(network), nodes)
    supports = emogi.network_supports(c["network"])
    index = pd.Series(range(len(nodes)), index=nodes)
    parts = []
    for s in splits:
        sel = _selected(t, s)
        train, test = index[t["genes"][s["train"]]].to_numpy(), index[t["genes"][s["test"]]].to_numpy()
        y = np.zeros(len(nodes), dtype=int)
        y[train] = t["y"][s["train"]]
        parts.append(_frame(t, s, "EMOGI-GCN", emogi.fit(X[sel], y, train, test, supports)))
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    p = pd.concat(parts, ignore_index=True)
    p.insert(0, "Evaluation", network)
    p.to_csv(prediction_file(network, "EMOGI-GCN"), index=False)
    print(f"{data.EVALUATIONS[network]} | EMOGI-GCN: {len(splits)} splits", flush=True)


def fold_metrics(p: pd.DataFrame) -> pd.DataFrame:
    return (p.groupby(["Method", "Repeat", "Fold"])
            .apply(lambda h: pd.Series({"ROC_AUC": roc_auc_score(h["Label"], h["Score"]),
                                        "AUPRC": average_precision_score(h["Label"], h["Score"])}),
                   include_groups=False).reset_index())


def compare(p: pd.DataFrame, f: pd.DataFrame, evaluation: str, protocol: str, others: list[str]) -> pd.DataFrame:
    rows = []
    single = len(f[f["Method"] == "MOSVE"]) == 1
    wide = p.pivot_table(index=["Repeat", "Fold", "Gene", "Label"], columns="Method", values="Score").reset_index()
    for metric in ("ROC_AUC", "AUPRC"):
        v = f.pivot(index=["Repeat", "Fold"], columns="Method", values=metric)
        part = []
        for o in others:
            d = (v["MOSVE"] - v[o]).to_numpy()
            if single:
                test = stats.delong if metric == "ROC_AUC" else stats.bootstrap_auprc
                p1, p2 = test(wide["Label"], wide["MOSVE"], wide[o]), np.nan
            else:
                p1, p2 = stats.wilcoxon(d), stats.corrected_t(d)
            part.append({"Evaluation": data.EVALUATIONS[evaluation], "Protocol": protocol, "Metric": metric,
                         "Method": o, "Difference": d.mean(), "Folds_MOSVE_better": int((d > 0).sum()),
                         "Test": ("DeLong" if metric == "ROC_AUC" else "Paired bootstrap") if single
                         else "Wilcoxon + corrected t", "p": p1, "p_corrected_t": p2})
        part = pd.DataFrame(part)
        part["p_Holm"] = stats.holm(part["p"])
        part["p_corrected_t_Holm"] = stats.holm(part["p_corrected_t"])
        part["Supported"] = (part["p_Holm"] < 0.05) & (part["p_corrected_t_Holm"].isna()
                                                       | (part["p_corrected_t_Holm"] < 0.05))
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def protocols(evaluation: str, p: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    if evaluation not in data.RESAMPLED:
        return [("Fixed partition", p)]
    out = [("1x10", p[p["Repeat"] == 1])]
    if p["Repeat"].nunique() == 5:
        out.append(("5x10", p))
    return out


def summarize(p: pd.DataFrame, evaluation: str, names: list[str]) -> tuple[list[dict], list[pd.DataFrame]]:
    table, tests = [], []
    for protocol, q in protocols(evaluation, p):
        f = fold_metrics(q)
        for m in names:
            g = f[f["Method"] == m]
            table.append({"Evaluation": data.EVALUATIONS[evaluation], "Protocol": protocol, "Method": m,
                          "Folds": len(g), "ROC_AUC": g["ROC_AUC"].mean(), "ROC_AUC_SD": g["ROC_AUC"].std(ddof=1),
                          "AUPRC": g["AUPRC"].mean(), "AUPRC_SD": g["AUPRC"].std(ddof=1)})
        tests.append(compare(q, f, evaluation, protocol, [m for m in names if m != "MOSVE"]))
    return table, tests


def summary() -> None:
    table, tests, network = [], [], []
    for evaluation in data.EVALUATIONS:
        files = {m: prediction_file(evaluation, m) for m in methods.METHODS}
        if all(f.exists() for f in files.values()):
            p = pd.concat([pd.read_csv(f) for f in files.values()], ignore_index=True)
            a, b = summarize(p, evaluation, methods.METHODS)
            table += a
            tests += b
        g = prediction_file(evaluation, "EMOGI-GCN")
        if evaluation in ("cpdb", "string") and g.exists() and all(f.exists() for f in files.values()):
            names = ["MOSVE", "EMOGI-GCN", "EMOGI-MLP"]
            q = pd.concat([pd.read_csv(f) for f in [files["MOSVE"], g, files["EMOGI-MLP"]]], ignore_index=True)
            a, b = summarize(q, evaluation, names)
            network.append((pd.DataFrame(a), pd.concat(b, ignore_index=True)))
    if not table:
        raise SystemExit("no complete evaluation found in " + str(PREDICTIONS))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(OUT / "published_methods_metrics.csv", index=False)
    pd.concat(tests, ignore_index=True).to_csv(OUT / "published_methods_tests.csv", index=False)
    pd.set_option("display.width", 200)
    t = pd.DataFrame(table)
    for metric in ("ROC_AUC", "AUPRC"):
        print(t.pivot_table(index=["Evaluation", "Protocol"], columns="Method", values=metric, sort=False)
              [methods.METHODS].round(4).to_string())
    if network:
        pd.concat([a for a, _ in network]).to_csv(OUT / "emogi_network_metrics.csv", index=False)
        pd.concat([b for _, b in network]).to_csv(OUT / "emogi_network_tests.csv", index=False)
        print(pd.concat([a for a, _ in network]).round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="task", required=True)
    p = sub.add_parser("predict")
    p.add_argument("evaluation", choices=list(data.EVALUATIONS))
    p.add_argument("--methods", nargs="+", default=methods.METHODS, choices=methods.METHODS)
    p.add_argument("--repeats", type=int, choices=[1, 5], default=5)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--trans-driver", type=Path, default=data.TRANS_DRIVER)
    g = sub.add_parser("gcn")
    g.add_argument("network", choices=["cpdb", "string"])
    g.add_argument("--repeats", type=int, choices=[1, 5], default=5)
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.task == "predict":
        predict(args.evaluation, args.methods, args.repeats, args.n_jobs, args.trans_driver)
    elif args.task == "gcn":
        gcn(args.network, args.repeats)
    else:
        summary()


if __name__ == "__main__":
    main()
