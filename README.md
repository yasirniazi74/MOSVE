# MOSVE

Code for **MOSVE: A Sequence Aware Multi-Omics Soft-Voting Ensemble for Pan-Cancer Driver Gene Prediction**.

MOSVE describes each gene with 183 features from DNA sequence, somatic mutation, copy-number variation, gene
expression, DNA methylation, ClinVar, pathway membership and the STRING protein–protein interaction network.
Within each training fold, the 150 features with the highest mutual information are selected. Extra Trees,
HistGradientBoosting, logistic regression and LightGBM are then combined by soft voting.

## Repository

| Path | Content |
|---|---|
| `mosve/model.py` | Feature selection, the four classifiers and the soft-voting ensemble |
| `mosve/evaluation.py` | Metrics, 10-fold cross-validation, 5×10 repeated cross-validation and holdout evaluation |
| `mosve/data.py` | Loads the feature matrix, the labels and the development/holdout split |
| `mosve/features/` | Builds the 183 features from the public source files |
| `mosve/external/` | PCAWG gene set and CPTAC cohort-derived features |
| `mosve/run.py` | Runs the evaluations and writes the results to `results/` |
| `mosve/benchmark/` | Comparison with published methods on the community benchmark gene sets |
| `config/features.txt` | The 183 features |
| `config/pcawg_features.txt`, `config/cptac_features.txt` | The 136 PCAWG and 171 CPTAC features |
| `config/sources.json` | File names of the source files |
| `data/data_files/` | The 4,420 labelled genes: 1,689 drivers and 2,731 non-drivers |
| `data/manifests/split_membership.csv` | Development (3,536 genes) and holdout (884 genes) split |
| `data/data_files/pcawg_genes.csv` | The 591 PCAWG genes: 226 PCAWG consensus drivers and 365 matched background genes |
| `data/data_files/cptac_ccrcc_methylation_files.tsv` | The 95 CPTAC-CCRCC primary-tumor methylation files, one per case, in GDC manifest format |
| `data/manifests/input_manifest.csv` | Source files, releases and download locations |
| `scripts/epic_annotation.R` | Writes the EPIC probe annotation used for CPTAC methylation |
| `results/` | Fold metrics and summaries of the 10-fold and 5×10 repeated cross-validation |

## Setup

Python 3.10.11

```bash
pip install -r requirements.txt
```

## Source files

Download the files listed in `data/manifests/input_manifest.csv` and place them in `data/raw_sources/`.
These files are not included in this repository. COSMIC requires registration and acceptance of its license terms.

## Usage

Build the feature matrix:

```bash
python -m mosve.features.build
```

This writes `data/final_model_inputs/mosve_feature_matrix.csv`.

For the external evaluations, place the CPTAC files listed in the input manifest in `data/raw_sources/cptac/`.
The CCRCC methylation files can be downloaded with the GDC Data Transfer Tool using
`data/data_files/cptac_ccrcc_methylation_files.tsv` as the manifest. The EPIC annotation is written with

```bash
Rscript scripts/epic_annotation.R <IlluminaHumanMethylationEPICanno.ilm10b4.hg19>/data/Other.rda data/raw_sources/cptac/EPIC_ilm10b4_hg19_probe_gene_region_annotation.csv
```

Then build the PCAWG and CPTAC matrices. The CPTAC matrices are built from the main matrix, so build it first.

```bash
python -m mosve.features.build --set pcawg
python -m mosve.features.build --set cptac
```

Run the evaluations:

```bash
python -m mosve.run cv
python -m mosve.run repeated
python -m mosve.run holdout
python -m mosve.run pcawg
python -m mosve.run cptac
python -m mosve.run all
```

| Task | Protocol |
|---|---|
| `cv` | Stratified 10-fold cross-validation on the 3,536 development genes, fold seed 42 |
| `repeated` | 5×10 repeated cross-validation, fold seeds 42, 2027, 2028, 2029 and 2030 |
| `holdout` | Model trained on the development genes and evaluated on the 884 holdout genes |
| `pcawg` | Stratified 10-fold cross-validation within the 591 PCAWG genes, which are absent from the 4,420-gene panel |
| `cptac` | Stratified 10-fold cross-validation on the 4,420 genes with mutation, CNV, expression and methylation features recomputed from CPTAC-CCRCC (95 tumors) or CPTAC-HNSCC (102 tumors) |

The model seed is 42, the fold seed of `pcawg` and `cptac` is 42, and the classification threshold is 0.5.

## Comparison with published methods

20/20+, DORGE, Trans-Driver and EMOGI-MLP (the EMOGI architecture with message passing disabled) are retrained
on the same 183-feature matrix and the same labels as MOSVE. In every training split all five models receive the
150 features that MOSVE selects there. The evaluations are the development genes, the CPDB (2,983 genes) and
STRING (3,198 genes) benchmark gene sets of EMOGI, the reserved holdout, the official EMOGI CPDB and STRING test
splits, and the ten GRAFT folds.

```bash
pip install -r requirements-benchmark.txt
```

Place the benchmark files listed in the input manifest in `data/raw_sources/benchmark/`. Extract
`CPDB_multiomics.h5` from `EMOGI_model_CPDB.tar.gz` into `data/raw_sources/benchmark/EMOGI_CPDB/` and
`STRINGdb_multiomics.h5` from `EMOGI_model_STRINGdb.tar.gz` into `data/raw_sources/benchmark/EMOGI_STRINGdb/`.
Trans-Driver is run with
the model classes of its own `program/Trans-Driver.py`, which is read from that folder. Build the benchmark
matrices after the main matrix:

```bash
python -m mosve.features.build --set benchmark
```

Run each evaluation, then the summary:

```bash
python -m mosve.benchmark.run predict panel
python -m mosve.benchmark.run predict cpdb
python -m mosve.benchmark.run predict string
python -m mosve.benchmark.run predict holdout
python -m mosve.benchmark.run predict cpdb_split
python -m mosve.benchmark.run predict string_split
python -m mosve.benchmark.run predict graft_folds
python -m mosve.benchmark.run gcn cpdb
python -m mosve.benchmark.run gcn string
python -m mosve.benchmark.run summary
```

`panel`, `cpdb` and `string` use 5×10 repeated cross-validation (fold seeds 42, 2027, 2028, 2029 and 2030); the
first repeat is the 1×10 run. `--methods` runs a subset of the methods and `--n-jobs` sets the number of parallel
folds for MOSVE, 20/20+ and DORGE. `gcn` trains EMOGI with the CPDB or STRING network of its benchmark
(EMOGI-GCN). Trans-Driver and EMOGI were run on a GPU. The sparse matrix products of EMOGI-GCN are not
deterministic on a GPU, so repeated EMOGI-GCN runs give slightly different values.

The summary writes `results/benchmark/published_methods_metrics.csv` and `published_methods_tests.csv`. Fold-based
evaluations are compared with the paired Wilcoxon signed-rank test and the corrected resampled t-test, single
partitions with the DeLong test (ROC-AUC) and a paired bootstrap (AUPRC), with Holm adjustment over the four
comparisons within each evaluation and metric.

## Results reported in the paper

| Evaluation | ROC-AUC | AUPRC |
|---|---|---|
| 10-fold cross-validation (mean ± SD) | 0.8846 ± 0.0188 | 0.8465 ± 0.0254 |
| 5×10 repeated cross-validation (mean ± SD) | 0.8837 ± 0.0180 | 0.8463 ± 0.0231 |
| Holdout | 0.8832 | 0.8446 |
| PCAWG (pooled out-of-fold) | 0.8916 | 0.8260 |
| CPTAC-CCRCC (pooled out-of-fold) | 0.8693 | 0.8220 |
| CPTAC-HNSCC (pooled out-of-fold) | 0.8709 | 0.8259 |
| CPDB benchmark gene set, 10-fold cross-validation (mean) | 0.9440 | 0.8799 |
| CPDB benchmark gene set, 5×10 repeated cross-validation (mean) | 0.9444 | 0.8814 |
| STRING benchmark gene set, 10-fold cross-validation (mean) | 0.9480 | 0.8811 |
| STRING benchmark gene set, 5×10 repeated cross-validation (mean) | 0.9479 | 0.8804 |
| EMOGI CPDB official split | 0.9272 | 0.8480 |
| EMOGI STRING official split | 0.9426 | 0.8824 |
| GRAFT folds (mean of 10 folds) | 0.9339 | 0.9075 |

The fold metrics and summaries of both cross-validation protocols are in `results/`
(`cv10_fold_metrics.csv`, `cv10_summary.csv`, `cv5x10_fold_metrics.csv`, `cv5x10_summary.csv`).

Some source files, such as ClinVar, are updated over time. A matrix built from newer files can therefore give
slightly different values.

## Tests

```bash
python -m unittest discover tests
```
