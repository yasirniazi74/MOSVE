from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from mosve import data, evaluation
from mosve.data import ROOT
from mosve.external import cptac, pcawg
from mosve.features.build import CPTAC_FEATURES, cptac_matrix

OUT = ROOT / "03_results"
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def external(matrix, features: list[str], labels: pd.DataFrame, out, name: str) -> pd.DataFrame:
    table = labels.merge(pd.read_csv(matrix), on="Gene", how="left", validate="one_to_one")
    folds, oof = evaluation.cross_validate(table[features], table["Label"].astype(int), table["Gene"])
    oof.to_csv(out / f"{name}_cv10_oof_predictions.csv", index=False)
    scores = {"MOSVE": oof["Score"], **{c: oof[c] for c in oof.columns if c not in ("Fold", "Gene", "Label", "Score")}}
    rows = [{"Dataset": name, "Model": m, **evaluation.metrics(oof["Label"].values, s.values)} for m, s in scores.items()]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["cv", "repeated", "holdout", "pcawg", "cptac", "all"])
    parser.add_argument("--matrix", type=Path, default=data.MATRIX)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.task in ("pcawg", "all"):
        t = external(pcawg.MATRIX, pcawg.FEATURES, pd.read_csv(pcawg.GENES), args.out, "pcawg")
        t.to_csv(args.out / "pcawg_metrics.csv", index=False)
        print(t.round(4).to_string(index=False))

    if args.task in ("cptac", "all"):
        labels = pd.read_csv(data.SPLIT_FILE, encoding="utf-8-sig")[["Gene", "Label"]]
        t = pd.concat([external(cptac_matrix(c), CPTAC_FEATURES, labels, args.out, f"cptac_{c.lower()}")
                       for c in cptac.COHORTS], ignore_index=True)
        t.to_csv(args.out / "cptac_metrics.csv", index=False)
        print(t.round(4).to_string(index=False))

    if args.task in ("pcawg", "cptac"):
        return
    (X_dev, y_dev, g_dev), (X_test, y_test, g_test) = data.load(args.matrix)

    if args.task in ("cv", "all"):
        folds, oof = evaluation.cross_validate(X_dev, y_dev, g_dev)
        folds.to_csv(args.out / "cv10_fold_metrics.csv", index=False)
        oof.to_csv(args.out / "cv10_oof_predictions.csv", index=False)
        evaluation.summarize(folds).to_csv(args.out / "cv10_summary.csv")
        print(evaluation.summarize(folds).round(4).to_string())

    if args.task in ("repeated", "all"):
        folds, oof = evaluation.repeated_cross_validate(X_dev, y_dev, g_dev)
        folds.to_csv(args.out / "cv5x10_fold_metrics.csv", index=False)
        oof.to_csv(args.out / "cv5x10_oof_predictions.csv", index=False)
        evaluation.summarize(folds).to_csv(args.out / "cv5x10_summary.csv")
        print(evaluation.summarize(folds).round(4).to_string())

    if args.task in ("holdout", "all"):
        result, pred = evaluation.holdout(X_dev, y_dev, X_test, y_test, g_test)
        pred.to_csv(args.out / "holdout_predictions.csv", index=False)
        (args.out / "holdout_metrics.json").write_text(json.dumps(result, indent=2, default=lambda v: v.item()), encoding="utf-8")
        print(json.dumps(result, indent=2, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
