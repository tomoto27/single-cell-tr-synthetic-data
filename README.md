# Single-Cell Synthetic Data Generation Using a Transcriptional Regulation Model

This repository contains three Python pipelines developed for the project **Single-Cell Synthetic Data Generation Using Transcriptional Regulation Model**. The project adapts a process-driven transcriptional regulation (TR) model, originally designed for bulk ovarian cancer transcriptomes, to single-cell RNA-seq synthetic data generation.

The code implements a stepwise comparison of three model versions:

1. **Model 1**: Original fixed-parameter TR-style baseline
2. **Model 2**: Adaptive five-parameter single-cell TR model without Gaussian extrinsic noise
3. **Model 3**: Adaptive five-parameter TR model with gene-centric Gaussian extrinsic noise

The main objective is to test whether a biologically interpretable TR scaffold can be extended from bulk-level transcriptome simulation to heterogeneous single-cell RNA-seq data while preserving the meaning of the five kinetic parameters: `kon`, `koff`, `theta`, `lambda`, and `epsilon`.

---

## Project Overview

Single-cell RNA-seq data contain strong cell-to-cell heterogeneity, sparsity, overdispersion, and latent transcriptional-state variation. A fixed global transcriptional regime that works for bulk transcriptomes may therefore be too rigid for single-cell data.

This project keeps the original TR model structure but progressively adapts its internal parameterization:

| Model | Description | Main Purpose |
|---|---|---|
| Model 1 | Fixed-parameter TR baseline | Tests whether the original fixed regulatory setting can reproduce single-cell heterogeneity |
| Model 2 | Adaptive TR parameterization | Tests whether gene-, cluster-, and cell-state-aware kinetic parameters improve single-cell realism |
| Model 3 | Adaptive TR + gene-centric Gaussian noise | Tests whether localized extrinsic noise further improves pairwise variability and dispersion |

The evaluation compares real and synthetic data using expression distributions, pairwise cell scatter plots, PCA diagnostics, and quantitative metrics including Noise Level, Pearson correlation coefficient, Shannon entropy, and Fano factor.

---

## Repository Structure

```text
.
├── model1.py                     # Fixed-parameter TR baseline
├── model2.py                     # Adaptive five-parameter TR model without Gaussian extrinsic noise
├── model3.py                     # Adaptive TR model with gene-centric Gaussian extrinsic noise
├── Report - Liu Xinyu.pdf        # Project report describing motivation, methods, results, and discussion
└── README.md                     # Project documentation
```

---

## Dataset

The scripts are designed for the ovarian cancer single-cell RNA-seq dataset **GSE192898**.

The expected input files are:

```python
ANN_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_cell_annotation.tsv.gz"
MTX_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_raw_UMI_matrix.tsv.gz"
```

The annotation file should contain cell-level metadata, including columns such as:

```text
Index, Patient, Class, Sample, Cell_type
```

The raw UMI count matrix should contain genes as rows and cells as columns.

By default, the pipeline focuses on tumor cells only:

```python
AUTO_SELECT_TUMOR = True
USE_TUMOR_CELL_ONLY = True
```

The default analysis uses:

```python
N_CELLS_AFTER_FILTER = 1500
N_DEMO_GENES = 5000
N_RUNS = 10
EVAL_N_PAIRS = 30
N_PCA_CELLS = 180
```

---

## Environment Requirements

The scripts were developed for Google Colab-style execution and use standard scientific Python packages.

Recommended Python version:

```text
Python 3.9+
```

Required packages:

```text
numpy
pandas
matplotlib
scipy
scikit-learn
```

Install dependencies with:

```bash
pip install numpy pandas matplotlib scipy scikit-learn
```

For Google Colab, the data paths should be updated after mounting Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Model Descriptions

### Model 1: Fixed-Parameter TR Baseline

File:

```text
model1.py
```

Model 1 reproduces the original TR-style baseline for the single-cell dataset. It uses fixed global regulatory parameters:

```python
KON = 0.9
KOFF = 10.0
THETA = 5000.0
```

Gene-level `lambda` and `epsilon` are sampled from lognormal distributions:

```python
lambda ~ LogNormal(mu=0.27, sigma=1.95)
epsilon ~ LogNormal(mu=-0.45, sigma=1.38)
```

Model 1 also applies a global multiplicative Gaussian extrinsic-noise term:

```python
multiplier ~ Normal(mu=1.3, sigma=0.35)
```

This model is used as the baseline to test whether a fixed parameter regime can directly represent heterogeneous single-cell expression patterns.

Default output directory:

```python
OUTDIR = "/content/model1_0503"
```

Key outputs include:

```text
model1_original_TR_parameters_5000genes.csv
model1_10run_metrics_by_run_raw_count_based.csv
model1_30pair_average_metric_summary.csv
model1_expression_distribution.png
model1_pairwise_scatter_stability.png
model1_pca_run01.png
model1_pca_10runs.png
model1_result_summary_table.png
```

---

### Model 2: Adaptive Five-Parameter TR Model without Gaussian Noise

File:

```text
model2.py
```

Model 2 preserves the five-parameter TR scaffold but makes the kinetic parameters adaptive to single-cell structure. It includes:

- Tumor-cell filtering
- Library-size filtering
- Gene filtering
- log1p(CPM) normalization for clustering and PCA
- K-means clustering with `N_CLUSTERS = 3`
- Latent-state construction from local PCA coordinates
- Adaptive estimation of `kon`, `koff`, `theta`, `lambda`, and `epsilon`
- Full Stochastic Simulation Algorithm (SSA) generation
- No global, gene-aware, or binned Gaussian extrinsic-noise layer

This model isolates the effect of adaptive TR parameterization alone.

Default output directory:

```python
OUTDIR = "/content/model2_0503"
```

Key outputs include:

```text
synthetic_model2_no_gaussian_top5000_raw.csv
synthetic_model2_no_gaussian_top5000_normalized.csv
all_gene_parameter_table_model2_no_gaussian.csv
top_de_parameter_table_model2_no_gaussian.csv
tenrun_model2_no_gaussian_metrics.csv
tenrun_model2_no_gaussian_summary_by_method.csv
expression_distribution_10run_model2_no_gaussian.png
scatter_10run_model2_no_gaussian_normalized.png
full_gene_pca_model2_no_gaussian.png
full_gene_pca_model2_no_gaussian_zoomed.png
full_gene_pca_model2_no_gaussian_labeled.png
pc2_loading_top_genes_model2_no_gaussian.csv
de_summary_model2_no_gaussian.png
kon_koff_theta_distributions_model2_no_gaussian.png
```

---

### Model 3: Adaptive TR Model with Gene-Centric Gaussian Extrinsic Noise

File:

```text
model3.py
```

Model 3 builds on Model 2 by adding a gene-centric Gaussian extrinsic-noise layer after the adaptive SSA-generated counts. The goal is to preserve the original TR model's intrinsic/extrinsic noise logic while making the Gaussian noise more suitable for single-cell data.

Main features include:

- Adaptive five-parameter TR core
- Full SSA generation
- Gene-centric Gaussian multiplicative noise
- Expression-bin-level sigma estimation
- RMS-based sigma aggregation
- No Fano-factor-based sigma fitting

Important sigma settings:

```python
SIGMA_BIN_SIZE = 1000
PRIMARY_SIGMA_BIN_SIZE = 1000
SIGMA_SCALE_CANDIDATES = [1.00]
PRIMARY_SIGMA_SCALE = 1.00
SIGMA_ESTIMATION_MODE = "binned_normalized_logcpm_rms_sigma_no_fano"
SIGMA_AGGREGATION_MODE = "rms"
GAUSSIAN_SIGMA_MAX = 0.75
```

Model 3 is the final model in the stepwise comparison and is designed to improve residual pairwise variability, Fano-factor behavior, and local dispersion while retaining the adaptive expression distribution achieved by Model 2.

Default output directory:

```python
OUTDIR = "/content/model3_0503"
```

Key outputs include:

```text
synthetic_improved_top5000_raw_tuned.csv
synthetic_improved_top5000_normalized.csv
all_gene_parameter_table.csv
top_de_parameter_table.csv
model3_binned_gaussian_sigma_by_gene_primary.csv
model3_binned_gaussian_sigma_by_bin_primary.csv
tenrun_model3_rms_metrics.csv
tenrun_model3_rms_summary_by_method.csv
model3_expression_distribution_10runs.png
model3_pairwise_scatter_10runs.png
expression_distribution_real_vs_model3_binned_gaussian.png
full_gene_pca_model3_binned_gaussian.png
full_gene_pca_model3_binned_gaussian_zoomed.png
full_gene_pca_model3_binned_gaussian_labeled.png
pc2_loading_top_genes.csv
pc2_loading_removal_sweep_model3_binned_gaussian.csv
de_summary.png
kon_koff_theta_distributions.png
```

---

## How to Run

### 1. Update input and output paths

At the top of each script, update the following paths if needed:

```python
ANN_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_cell_annotation.tsv.gz"
MTX_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_raw_UMI_matrix.tsv.gz"
OUTDIR = "/content/modelX_0503"
```

Replace `modelX_0503` with the desired output folder.

### 2. Run each model separately

```bash
python model1.py
python model2.py
python model3.py
```

In Google Colab, run the full script cell or execute:

```python
!python model1.py
!python model2.py
!python model3.py
```

### 3. Check the output folders

Each script creates its own output directory and saves figures, metric tables, parameter tables, and intermediate matrices.

---

## Evaluation Strategy

The same broad evaluation logic is used across the three models to ensure fair comparison.

### Data scales

| Analysis step | Data scale |
|---|---|
| Noise Level | Raw UMI counts |
| Shannon entropy | Raw UMI counts |
| Fano factor | Raw UMI counts |
| PCC | log1p-transformed raw counts |
| Clustering | log1p(CPM) |
| PCA | Normalized log1p(CPM) |
| Gene-expression distribution | Normalized log1p(CPM) |
| Pairwise scatter visualization | Normalized log1p(CPM) |

### Main metrics

| Metric | Purpose |
|---|---|
| Noise Level | Measures pairwise variability between selected cell pairs |
| PCC | Measures expression similarity between real and synthetic cell pairs |
| Shannon entropy | Measures transcriptome-level expression complexity |
| Fano factor | Measures dispersion relative to mean expression |
| PCA diagnostics | Evaluates global manifold reconstruction |
| Gene-expression distribution | Evaluates global marginal expression profile matching |

---

## Main Findings Summarized from the Report

The stepwise results indicate that the original fixed-parameter TR baseline is insufficient for heterogeneous single-cell data because it tends to generate synthetic cells that are too homogeneous.

Model 2 substantially improves global expression realism by making the TR parameters gene-, cluster-, and state-aware while preserving the biological interpretation of the original five-parameter scaffold.

Model 3 provides the strongest overall performance by adding gene-centric Gaussian extrinsic noise after the adaptive TR core. This improves pairwise variability and Fano-factor similarity while preserving the improved expression distribution of Model 2.

However, PCA-level reconstruction remains challenging. Even Model 3 produces synthetic cells that are more compact than the full real-cell manifold, suggesting that future work should improve global manifold matching and validate the method across additional datasets, tissues, and cell types.

---

## Runtime Notes

Based on the report, approximate runtimes for the 5,000-gene setting are:

| Model | Runtime for 5,000 genes | Estimated runtime for 26,906 genes |
|---|---:|---:|
| Model 1 | 232 s / 3.87 min | 1,248 s / 20.8 min |
| Model 2 | 3,713 s / 61.9 min | 19,984 s / 333.1 min / 5.55 h |
| Model 3 | 4,495 s / 74.9 min | 24,188 s / 403.1 min / 6.72 h |

Model 2 and Model 3 are much slower because they rely on full SSA simulation. For faster debugging, reduce the number of selected cells, genes, or simulation runs before running the full pipeline.

Useful parameters to reduce for testing:

```python
N_CELLS_AFTER_FILTER = 200
N_DEMO_GENES = 500
N_RUNS = 1
N_GAUSSIAN_RUNS = 1
N_MODEL2_RUNS = 1
```

---

## Important Implementation Notes

- The scripts are self-contained and do not require output files from the other model scripts.
- Model 1 uses the same real-data preprocessing logic as Model 2 and Model 3 for fair comparison, but its TR core remains fixed-parameter.
- Model 2 intentionally excludes Gaussian extrinsic noise to isolate the effect of adaptive kinetic parameterization.
- Model 3 does not use Fano factor to fit Gaussian sigma. Sigma is estimated using expression-bin-level variability with RMS aggregation.
- The expression-distribution plots use normalized log1p(CPM) values directly. No additional log1p transformation is applied to already log-transformed normalized data.
- Raw-count-based metrics and normalized visualization outputs are intentionally separated.
- PCA is used for evaluation and visualization, not for fitting the Model 3 Gaussian noise layer.

---

## Reproducibility

The scripts use a fixed random seed:

```python
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
```

However, exact runtime and output may vary depending on hardware, Python package versions, and whether the scripts are executed in Google Colab or another environment.

---

## Suggested Citation / Acknowledgement

This code was developed as part of the MSc Biomedical Data Science practicum project:

**Single-Cell Synthetic Data Generation Using Transcriptional Regulation Model**  
Liu Xinyu  
Nanyang Technological University / Bioinformatics Institute, A*STAR

---

## Limitations and Future Work

Current limitations include:

- The framework has been evaluated mainly on one ovarian cancer scRNA-seq dataset.
- The synthetic PCA manifold remains more compact than the empirical single-cell manifold.
- Full SSA simulation is computationally expensive for transcriptome-scale multi-sample generation.
- Biological validation of inferred kinetic parameters against external regulatory data remains future work.

Potential future directions:

- Validate the model across additional patients, tissues, and cell types.
- Improve PCA-level and manifold-level structure matching.
- Parallelize or optimize the SSA simulation engine.
- Compare inferred TR parameters with marker genes, pathway activity, transcription-factor programs, or independent kinetic measurements.
- Extend the framework to multi-omics or perturbation-based synthetic data generation.
