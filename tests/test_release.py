import json
import unittest

import pandas as pd

from mosve.data import FEATURES, ROOT, SPLIT_FILE
from mosve.features import annotation, methylation, mutation, network, omics, sequence

DATA = ROOT / "02_data" / "data_files"


class ReleaseTests(unittest.TestCase):
    def test_labels(self):
        pos = pd.read_csv(DATA / "positive_genes.csv")
        neg = pd.read_csv(DATA / "negative_genes.csv")
        self.assertEqual((len(pos), len(neg)), (1689, 2731))
        self.assertFalse(set(pos["Gene"]) & set(neg["Gene"]))

    def test_split(self):
        split = pd.read_csv(SPLIT_FILE, encoding="utf-8-sig")
        labels = pd.read_csv(DATA / "verified_gene_labels.csv").set_index("Gene")["Label"]
        self.assertEqual(split["Split"].value_counts().to_dict(), {"development": 3536, "reserved_holdout": 884})
        self.assertTrue((split.set_index("Gene")["Label"] == labels.reindex(split["Gene"])).all())

    def test_policy(self):
        policy = json.loads((ROOT / "02_data" / "metadata" / "label_policy.json").read_text(encoding="utf-8"))
        self.assertEqual(policy["counts"], {"genes": 4420, "positive": 1689, "negative": 2731})

    def test_external(self):
        pcawg = pd.read_csv(DATA / "pcawg_genes.csv")
        split = pd.read_csv(SPLIT_FILE, encoding="utf-8-sig")
        self.assertEqual((len(pcawg), int(pcawg["Label"].sum())), (591, 226))
        self.assertFalse(set(pcawg["Gene"]) & set(split["Gene"]))
        files = pd.read_csv(DATA / "cptac_ccrcc_methylation_files.tsv", sep="\t")
        self.assertEqual(files["case_submitter_id"].nunique(), 95)
        cptac_features = (ROOT / "config" / "cptac_features.txt").read_text().split()
        pcawg_features = (ROOT / "config" / "pcawg_features.txt").read_text().split()
        self.assertEqual((len(cptac_features), len(pcawg_features)), (171, 136))
        self.assertTrue(set(cptac_features) <= set(FEATURES))

    def test_features(self):
        made = set(sequence.COLUMNS) | set(mutation.COLUMNS) | set(omics.COLUMNS) | set(methylation.COLUMNS)
        made |= set(annotation.COLUMNS) | set(network.COLUMNS)
        made |= {"FE_cpg_promoter_meth", "FE_expr_meth_interaction", "FE_pathway_graph_load"}
        self.assertEqual(len(FEATURES), 183)
        self.assertTrue(set(FEATURES) <= made)


if __name__ == "__main__":
    unittest.main()
