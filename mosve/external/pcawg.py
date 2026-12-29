from __future__ import annotations

from mosve.data import MATRIX, ROOT

GENES = ROOT / "02_data" / "data_files" / "pcawg_genes.csv"
FEATURES = (ROOT / "config" / "pcawg_features.txt").read_text(encoding="utf-8").split()
MATRIX = MATRIX.parent / "pcawg_feature_matrix.csv"
