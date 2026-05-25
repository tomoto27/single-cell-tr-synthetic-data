"""Model 2: single-cell improved TR pipeline without Gaussian extrinsic noise.

Workflow
1. Load and filter tumor-cell scRNA-seq data
2. Build cluster-aware latent states
3. Fit adaptive single-cell TR parameters
4. Generate synthetic cells with full SSA only
5. Do NOT apply global, gene-aware, or binned Gaussian extrinsic noise
6. Export the same core evaluation plots, PCA diagnostics, 10-run stability outputs,
   and summary tables for the improved TR model itself
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import pearsonr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ============================================================
# Data paths
# ============================================================
ANN_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_cell_annotation.tsv.gz"
MTX_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_raw_UMI_matrix.tsv.gz"
OUTDIR = "/content/model2_0503"

# ============================================================
# Figure colors aligned with Model3 / Matplotlib default palette
# Model3 does not manually set colors in the core line plots, so the default
# order is used: Real = C0 blue, Synthetic = C1 orange.
# ============================================================
MODEL2_REAL_COLOR = "#1f77b4"      # Matplotlib C0
MODEL2_REAL_LIGHT = "#aec7e8"
MODEL2_SYNTH_COLOR = "#ff7f0e"     # Matplotlib C1
MODEL2_SYNTH_LIGHT = "#ffbb78"
MODEL2_SYNTH_MEAN_COLOR = "#ff7f0e"
MODEL2_NEUTRAL_COLOR = "#4d4d4d"
MODEL2_SYNTH_RUN_ALPHA = 0.45
MODEL2_SYNTH_RUN_LINEWIDTH = 1.25
MODEL2_MEAN_LINEWIDTH = 2.25
MODEL2_REAL_LINEWIDTH = 2.25

# ============================================================
# Core controls
# ============================================================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

AUTO_SELECT_TUMOR = True
USE_TUMOR_CELL_ONLY = True
MAX_SELECTED_CELLS = 3000
N_CELLS_AFTER_FILTER = 1500

# Gene-set size
N_DEMO_GENES = 5000
MAX_CLUSTER_FEATURE_GENES = 3000
N_CLUSTERS = 3
CLUSTER_MODE = "unsupervised"
SUPERVISED_LABEL_COL = "Sample"

# optional cluster stabilization: merge tiny clusters into nearest larger cluster
MERGE_SMALL_CLUSTERS = False
MIN_CLUSTER_SIZE = 120
MIN_CLUSTER_FRAC = 0.08

# Plot/output controls
DE_TOP_N = 100
PCA_MAX_LABELS = 10

MIN_GENE_TOTAL_COUNTS = 20
MIN_GENE_CELLS = 10
MIN_DETECTION_RATE = 0.02
MAX_ZERO_FRAC = 0.98

# ============================================================
# TR anchors
# ============================================================
BASELINE_KON = 0.9
BASELINE_KOFF = 10.0
BASELINE_THETA = 5000.0
BASELINE_LAMBDA_MU = 0.27
BASELINE_EPS_MU = -0.45
EPS_MU = -0.45
EPS_SIGMA = 1.38

THETA_LEVELS_V25 = [3500.0, 4250.0, 5000.0, 5750.0, 6500.0]
KOFF_MULT_MIN = 0.65
KOFF_MULT_MAX = 1.45
KOFF_CLUSTER_SHIFT_MAX = 0.12
MIN_P_ON = 0.03
MAX_P_ON = 0.78
LATENT_KON_LOG_SPAN = 0.52
MIN_KON = 1e-4
MAX_KON = 100.0
MIN_KOFF = 1e-4
MAX_KOFF = 100.0
IMPROVED_BLEND_ALPHA = 0.70

THETA_KIM_MULTS = np.array([0.80, 0.90, 1.00, 1.10, 1.20], dtype=float)
THETA_KIM_BLEND = 0.65
USE_REAL_SIZE_FACTORS = True

# ============================================================
# Full SSA generation + evaluation controls
# ============================================================
N_SYNTH_REPS_PER_REAL = 1
EVAL_N_PAIRS = 30
EVAL_MIN_CELLS_PER_CLUSTER = 8
FIG2A_TOP_GENES_TO_SHOW = 8
FIG2A_HIST_BINS = 30
PCA_PLOT_TOP_VAR_GENES = 400
PCA_Z_CLIP = 4.0
PCA_LABEL_TOP_OUTLIERS = 18
OVERLAY_TRIM_Q = 0.995
PCA_VISUAL_ALIGN_SYNTHETIC = True
PAPER_PCA_TOP_VAR_GENES = 5000
PAPER_OVERLAY_REAL_PCC_Q = 0.60

# Gaussian extrinsic-noise controls
# Original TR model used a globally fitted multiplicative Gaussian noise term.
# This version keeps the same idea, but tests a gene-aware sigma_g.
ORIGINAL_GAUSSIAN_MU = 1.30
ORIGINAL_GAUSSIAN_SIGMA = 0.35
GAUSSIAN_SIGMA_GRID = [0.20, 0.35, 0.50]
GAUSSIAN_SHRINKAGE_GRID = [0.00, 0.25, 0.50, 0.75]
GAUSSIAN_SIGMA_MIN = 0.03
GAUSSIAN_SIGMA_MAX = 1.20
GAUSSIAN_MULTIPLIER_MIN = 0.0
GAUSSIAN_MEAN_NORMALIZE = True
GENE_AWARE_FANO_EPS = 1e-8

# 10-run stability comparison
# Model2 intentionally tests the improved TR/SSA output itself, without any
# Gaussian extrinsic-noise layer.  Legacy Gaussian switches are kept off.
RUN_10_GAUSSIAN_REPEATS = False
N_GAUSSIAN_RUNS = 10
RUN_10_MODEL2_REPEATS = True
N_MODEL2_RUNS = 10
SAVE_10RUN_MATRICES = False

# Legacy variable kept only for helper functions that still reference it.
MEAN_RESCALING_CLIP = (0.90, 1.10)

# SSA controls
SSA_T_END = 20.0
SSA_MAX_EVENTS = 25000
SSA_INIT_AT_STATIONARY = True
SSA_COUNT_CLIP = 50000
PRINT_EVERY_N_CELLS = 2

N_SYNTH_REPS_PER_REAL = 1
EVAL_N_PAIRS = 30
EVAL_MIN_CELLS_PER_CLUSTER = 8
FIG2A_TOP_GENES_TO_SHOW = 8
FIG2A_HIST_BINS = 30
PCA_PLOT_TOP_VAR_GENES = 400
PCA_Z_CLIP = 4.0
PCA_LABEL_TOP_OUTLIERS = 18
OVERLAY_TRIM_Q = 0.995
PCA_VISUAL_ALIGN_SYNTHETIC = True
PAPER_PCA_TOP_VAR_GENES = 5000
PAPER_OVERLAY_REAL_PCC_Q = 0.60

# Gaussian extrinsic-noise controls are defined above.

# ============================================================
# Utilities
# ============================================================
def ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def finalize_figure(fig: plt.Figure, outpath: str, dpi: int = 180) -> None:
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


def stable_uint32(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def safe_clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(float(x), lo), hi))


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(pearsonr(x, y)[0])


def deterministic_lognormal(gene: str, cluster: str, mu: float, sigma: float, tag: str) -> float:
    seed = stable_uint32(f"{tag}|{cluster}|{gene}|{mu}|{sigma}")
    rng = np.random.default_rng(seed)
    return float(rng.lognormal(mean=mu, sigma=sigma))


# ============================================================
# Data loading and filtering
# ============================================================
def load_annotation(path: str) -> pd.DataFrame:
    ann = pd.read_csv(path, sep="\t", compression="gzip")
    if ann.columns[0] != "Index":
        ann = ann.rename(columns={ann.columns[0]: "Index"})
    ann["Index"] = ann["Index"].astype(str)
    return ann


def choose_cells(annotation: pd.DataFrame, seed: int = RANDOM_STATE) -> List[str]:
    mask = pd.Series(True, index=annotation.index)
    if AUTO_SELECT_TUMOR and "Class" in annotation.columns:
        mask &= annotation["Class"].astype(str).str.contains("Tumor", case=False, na=False)
    if USE_TUMOR_CELL_ONLY and "Cell_type" in annotation.columns:
        mask &= annotation["Cell_type"].astype(str).str.contains("Tumor_cell", case=False, na=False)

    chosen = annotation.loc[mask, "Index"].dropna().astype(str).tolist()
    if not chosen:
        raise ValueError("No cells matched the selection criteria.")

    rng = np.random.default_rng(seed)
    if len(chosen) > MAX_SELECTED_CELLS:
        chosen = rng.choice(chosen, size=MAX_SELECTED_CELLS, replace=False).tolist()
    return chosen


def load_selected_counts(path: str, selected_barcodes: List[str]) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", compression="gzip", nrows=0)
    cols = header.columns.tolist()
    first_col = cols[0]
    matched = [c for c in selected_barcodes if c in cols]
    if not matched:
        raise ValueError("None of the selected barcodes were found in the matrix header.")

    usecols = [first_col] + matched
    df = pd.read_csv(path, sep="\t", compression="gzip", usecols=usecols)
    df = df.rename(columns={first_col: "Gene_symbol"}).set_index("Gene_symbol")
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def library_size_filter(counts: pd.DataFrame, q_low: float = 0.10, q_high: float = 0.95) -> pd.DataFrame:
    lib = counts.sum(axis=0)
    lo = lib.quantile(q_low)
    hi = lib.quantile(q_high)
    keep = (lib >= lo) & (lib <= hi)
    return counts.loc[:, keep]


def basic_gene_filter(counts: pd.DataFrame) -> pd.DataFrame:
    detected = (counts > 0).sum(axis=1)
    totals = counts.sum(axis=1)
    keep = (detected >= MIN_GENE_CELLS) & (totals >= MIN_GENE_TOTAL_COUNTS)
    return counts.loc[keep]


def gene_stats_from_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    records = []
    for gene, row in counts.iterrows():
        x = row.to_numpy(dtype=float)
        nz = x[x > 0]
        mean = float(np.mean(x))
        var = float(np.var(x, ddof=1)) if len(x) > 1 else 0.0
        zero_frac = float(np.mean(x == 0))
        det_rate = 1.0 - zero_frac
        nz_mean = float(np.mean(nz)) if len(nz) else 0.0
        nz_var = float(np.var(nz, ddof=1)) if len(nz) > 1 else 0.0
        cv2 = float(var / (mean * mean)) if mean > 0 else np.nan
        nz_cv2 = float(nz_var / (nz_mean * nz_mean)) if nz_mean > 0 else np.nan
        records.append({
            "gene": gene,
            "mean": mean,
            "var": var,
            "zero_frac": zero_frac,
            "det_rate": det_rate,
            "nonzero_mean": nz_mean,
            "nonzero_var": nz_var,
            "cv2": cv2,
            "nonzero_cv2": nz_cv2,
        })
    return pd.DataFrame(records).set_index("gene")


def _score_gene_candidates(stats: pd.DataFrame) -> pd.Series:
    return np.log1p(stats["var"]) * (0.5 + stats["det_rate"]) * (1.0 - 0.6 * np.abs(stats["zero_frac"] - 0.5))


def select_demo_genes(counts: pd.DataFrame, n_genes: int = N_DEMO_GENES) -> List[str]:
    stats = gene_stats_from_matrix(counts)
    cand = stats[
        (stats["det_rate"] >= MIN_DETECTION_RATE)
        & (stats["zero_frac"] <= MAX_ZERO_FRAC)
        & (stats["mean"] > 0)
    ].copy()
    if cand.empty:
        raise ValueError("No candidate genes remain after filtering.")

    cand["mean_bin"] = pd.qcut(cand["mean"].rank(method="first"), q=min(5, len(cand)), labels=False, duplicates="drop")
    cand["zero_bin"] = pd.qcut(cand["zero_frac"].rank(method="first"), q=min(5, len(cand)), labels=False, duplicates="drop")
    cand["score"] = _score_gene_candidates(cand)

    groups = []
    for _, g in cand.groupby(["mean_bin", "zero_bin"], observed=False):
        groups.append(g.sort_values("score", ascending=False))

    selected: List[str] = []
    rank = 0
    while len(selected) < n_genes:
        added = False
        for g in groups:
            if rank < len(g):
                gene = g.index[rank]
                if gene not in selected:
                    selected.append(gene)
                    added = True
                    if len(selected) >= n_genes:
                        break
        if not added:
            break
        rank += 1

    if len(selected) < n_genes:
        for gene in cand.sort_values("score", ascending=False).index:
            if gene not in selected:
                selected.append(gene)
                if len(selected) >= n_genes:
                    break
    return selected[:n_genes]


def log1p_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=0).replace(0, 1.0)
    cpm = counts.div(lib, axis=1) * 1e4
    return np.log1p(cpm)


def real_size_factors(counts: pd.DataFrame) -> pd.Series:
    lib = counts.sum(axis=0).astype(float)
    med = float(np.median(lib[lib > 0])) if np.any(lib > 0) else 1.0
    med = max(med, 1.0)
    sf = lib / med
    return sf.clip(lower=0.25, upper=4.0)


# ============================================================
# Clustering + latent state
# ============================================================
def _renumber_cluster_labels(labels: pd.Series) -> pd.Series:
    uniq = sorted(pd.unique(labels))
    mapping = {old: i for i, old in enumerate(uniq)}
    out = labels.map(mapping).astype(int)
    out.name = "cluster"
    return out


def _merge_small_clusters(labels: pd.Series, pcs: np.ndarray, min_size: int) -> Tuple[pd.Series, Dict[str, Dict[str, int]]]:
    labels = labels.copy()
    before_sizes = labels.value_counts().sort_index().to_dict()

    while True:
        sizes = labels.value_counts()
        small = sizes[sizes < min_size]
        if len(small) == 0 or len(sizes) <= 2:
            break

        small_cluster = int(small.sort_values().index[0])
        remaining = [int(x) for x in sizes.index if int(x) != small_cluster]
        small_idx = np.where(labels.to_numpy() == small_cluster)[0]
        small_centroid = pcs[small_idx, :2].mean(axis=0)

        best_cluster = None
        best_dist = None
        for other in remaining:
            other_idx = np.where(labels.to_numpy() == other)[0]
            other_centroid = pcs[other_idx, :2].mean(axis=0)
            dist = float(np.sum((small_centroid - other_centroid) ** 2))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_cluster = other

        labels.iloc[small_idx] = int(best_cluster)
        labels = _renumber_cluster_labels(labels)

    after_sizes = labels.value_counts().sort_index().to_dict()
    info = {"before": {str(k): int(v) for k, v in before_sizes.items()}, "after": {str(k): int(v) for k, v in after_sizes.items()}}
    return labels, info


def _latent_from_labels(pc1: pd.Series, pc2: pd.Series, labels: pd.Series) -> pd.DataFrame:
    latent = pd.DataFrame(index=labels.index, columns=["z1", "z2"], dtype=float)
    for cl in sorted(labels.unique()):
        idx = labels.index[labels == cl]
        vals1 = pc1.loc[idx]
        vals2 = pc2.loc[idx]
        lo1, hi1 = float(vals1.min()), float(vals1.max())
        lo2, hi2 = float(vals2.min()), float(vals2.max())
        latent.loc[idx, "z1"] = 0.5 if hi1 - lo1 < 1e-8 else (vals1 - lo1) / (hi1 - lo1)
        latent.loc[idx, "z2"] = 0.5 if hi2 - lo2 < 1e-8 else (vals2 - lo2) / (hi2 - lo2)
    return latent.clip(0.0, 1.0)


def cluster_cells_and_latent_state(
    counts: pd.DataFrame,
    annotation_sub: pd.DataFrame,
    n_clusters: int = N_CLUSTERS,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.Series, pd.DataFrame, PCA, Dict[str, Dict[str, int]]]:
    feature_var = counts.var(axis=1).sort_values(ascending=False)
    feature_genes = feature_var.head(min(MAX_CLUSTER_FEATURE_GENES, len(feature_var))).index
    X = log1p_cpm(counts.loc[feature_genes]).T

    n_components = min(20, X.shape[0] - 1, X.shape[1])
    if n_components < 2:
        labels = pd.Series(np.zeros(X.shape[0], dtype=int), index=X.index, name="cluster")
        latent = pd.DataFrame({"z1": np.full(X.shape[0], 0.5), "z2": np.full(X.shape[0], 0.5)}, index=X.index)
        dummy = PCA(n_components=1)
        info = {"before": {"0": int(X.shape[0])}, "after": {"0": int(X.shape[0])}}
        return labels, latent, dummy, info

    pca = PCA(n_components=n_components, random_state=seed)
    pcs = pca.fit_transform(X.to_numpy())
    pc1 = pd.Series(pcs[:, 0], index=X.index)
    pc2 = pd.Series(pcs[:, 1] if pcs.shape[1] >= 2 else np.zeros(X.shape[0]), index=X.index)

    if CLUSTER_MODE == "sample_supervised" and SUPERVISED_LABEL_COL in annotation_sub.columns:
        meta = annotation_sub.set_index("Index").loc[X.index]
        lbl = meta[SUPERVISED_LABEL_COL].astype(str)
        centroids = pd.DataFrame({"PC1": pc1, "PC2": pc2, "label": lbl}).groupby("label")[["PC1", "PC2"]].mean()
        km = KMeans(n_clusters=min(n_clusters, len(centroids)), random_state=seed, n_init=20)
        group_cluster = pd.Series(km.fit_predict(centroids.to_numpy()), index=centroids.index)
        labels = lbl.map(group_cluster).astype(int)
        labels.index = X.index
        labels.name = "cluster"
    else:
        km = KMeans(n_clusters=min(max(1, n_clusters), X.shape[0]), random_state=seed, n_init=20)
        labels = pd.Series(km.fit_predict(pcs), index=X.index, name="cluster")

    labels = _renumber_cluster_labels(labels)
    info = {"before": {str(k): int(v) for k, v in labels.value_counts().sort_index().to_dict().items()},
            "after": {str(k): int(v) for k, v in labels.value_counts().sort_index().to_dict().items()}}

    if MERGE_SMALL_CLUSTERS:
        min_size = max(MIN_CLUSTER_SIZE, int(round(MIN_CLUSTER_FRAC * len(labels))))
        labels, info = _merge_small_clusters(labels, pcs, min_size=min_size)

    latent = _latent_from_labels(pc1, pc2, labels)
    return labels, latent, pca, info


# ============================================================
# Parameter generation
# ============================================================
@dataclass
class GeneParams:
    gene: str
    cluster: str
    model: str
    kon: float
    koff: float
    theta: float
    lam: float
    eps: float
    kon_low: float
    kon_high: float
    sensitivity: float

    @property
    def p_on(self) -> float:
        return self.kon / (self.kon + self.koff)


def assign_theta_levels_v25(nonzero_mean: pd.Series) -> pd.Series:
    vals = np.log1p(nonzero_mean.replace(0, np.nan)).fillna(0.0)
    ranks = vals.rank(method="average", pct=True)
    edges = np.linspace(0.0, 1.0, len(THETA_LEVELS_V25) + 1)
    group_ids = np.digitize(ranks, edges[1:-1], right=True)
    return pd.Series([THETA_LEVELS_V25[i] for i in group_ids], index=nonzero_mean.index)


def assign_theta_levels_kim(cluster_stats: pd.DataFrame) -> pd.Series:
    burstiness = (
        0.55 * np.log1p(cluster_stats["nonzero_cv2"].replace([np.inf, -np.inf], np.nan).fillna(cluster_stats["nonzero_cv2"].median()).clip(lower=0.0))
        + 0.25 * np.log1p(cluster_stats["nonzero_mean"].clip(lower=0.0))
        + 0.20 * np.log1p(cluster_stats["var"].clip(lower=0.0))
    )
    ranks = burstiness.rank(method="average", pct=True)
    edges = np.linspace(0.0, 1.0, len(THETA_KIM_MULTS) + 1)
    group_ids = np.digitize(ranks, edges[1:-1], right=True)
    theta_kim = BASELINE_THETA * THETA_KIM_MULTS[group_ids]
    theta_v25 = assign_theta_levels_v25(cluster_stats["nonzero_mean"])
    theta_blend = THETA_KIM_BLEND * theta_kim + (1.0 - THETA_KIM_BLEND) * theta_v25.values
    return pd.Series(theta_blend, index=cluster_stats.index)


def solve_lambda_from_mean(mean_target: float, eps: float, theta: float, p_on_eff: float) -> float:
    denom = max(theta * p_on_eff, 1e-8)
    lam = mean_target * eps / denom
    return safe_clip(lam, 1e-8, 1e5)




def estimate_state_kon_koff_theta(cluster_stats: pd.DataFrame, cluster_name: str, mode: str = "kim_theta") -> List[GeneParams]:
    params: List[GeneParams] = []
    base_p_on = BASELINE_KON / (BASELINE_KON + BASELINE_KOFF)

    mean_rank = np.log1p(cluster_stats["mean"].clip(lower=0.0) + 1e-8).rank(pct=True)
    nz_mean_rank = np.log1p(cluster_stats["nonzero_mean"].clip(lower=0.0) + 1e-8).rank(pct=True)
    disp_rank = (
        cluster_stats["nonzero_cv2"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(cluster_stats["nonzero_cv2"].median())
        .rank(pct=True)
    )
    zero_rank = cluster_stats["zero_frac"].rank(pct=True)

    theta_levels = assign_theta_levels_kim(cluster_stats) if mode == "kim_theta" else assign_theta_levels_v25(cluster_stats["nonzero_mean"])
    theta_ranks = theta_levels.rank(pct=True)

    cluster_zero_center = float(cluster_stats["zero_frac"].median())
    cluster_disp_center = float(disp_rank.median())
    cluster_activity_center = float((0.5 * mean_rank + 0.5 * nz_mean_rank).median())
    cluster_log_shift = safe_clip(
        0.16 * (cluster_zero_center - 0.65)
        - 0.14 * (cluster_disp_center - 0.50)
        - 0.08 * (cluster_activity_center - 0.50),
        -KOFF_CLUSTER_SHIFT_MAX,
        KOFF_CLUSTER_SHIFT_MAX,
    )

    for gene, row in cluster_stats.iterrows():
        det_rate = safe_clip(1.0 - float(row["zero_frac"]), 0.0, 1.0)
        sparsity_score = det_rate ** 0.85
        activity_score = float(0.45 * mean_rank.loc[gene] + 0.55 * nz_mean_rank.loc[gene])
        dispersion_penalty = float(0.65 * disp_rank.loc[gene] + 0.35 * zero_rank.loc[gene])

        theta = float(theta_levels.loc[gene])
        theta_rank = float(theta_ranks.loc[gene])

        koff_log_shift = (
            cluster_log_shift
            + 0.18 * (float(zero_rank.loc[gene]) - 0.50)
            - 0.24 * (float(disp_rank.loc[gene]) - 0.50)
            - 0.10 * (activity_score - 0.50)
            - 0.06 * (theta_rank - 0.50)
        )
        koff_mult = math.exp(koff_log_shift)
        koff = safe_clip(
            BASELINE_KOFF * koff_mult,
            BASELINE_KOFF * KOFF_MULT_MIN,
            BASELINE_KOFF * KOFF_MULT_MAX,
        )

        latent_unit = safe_clip(
            0.50 * sparsity_score
            + 0.28 * activity_score
            - 0.10 * dispersion_penalty
            + 0.08 * (theta_rank - 0.50),
            0.0,
            1.0,
        )
        p_on_target = MIN_P_ON + (MAX_P_ON - MIN_P_ON) * (latent_unit ** 0.92)
        p_on = expit(
            IMPROVED_BLEND_ALPHA * math.log(safe_clip(p_on_target, 1e-6, 1 - 1e-6) / max(1.0 - p_on_target, 1e-6))
            + (1.0 - IMPROVED_BLEND_ALPHA) * math.log(base_p_on / max(1.0 - base_p_on, 1e-6))
        )
        p_on = safe_clip(float(p_on), MIN_P_ON, MAX_P_ON)
        kon_base = safe_clip((p_on * koff) / max(1.0 - p_on, 1e-8), MIN_KON, MAX_KON)

        koff_deviation = abs(math.log(max(koff / BASELINE_KOFF, 1e-8)))
        sensitivity = safe_clip(
            0.16 + 0.46 * float(disp_rank.loc[gene]) + 0.14 * activity_score
            + 0.10 * (1.0 - float(zero_rank.loc[gene])) + 0.14 * min(koff_deviation / 0.35, 1.0),
            0.15,
            0.95,
        )
        log_span = LATENT_KON_LOG_SPAN * (0.72 + 0.28 * sensitivity)
        kon_low = safe_clip(kon_base * math.exp(-log_span), MIN_KON, MAX_KON)
        kon_high = safe_clip(kon_base * math.exp(+log_span), MIN_KON, MAX_KON)

        eps = deterministic_lognormal(gene, cluster_name, EPS_MU, EPS_SIGMA, tag=f"eps_{mode}")
        lam = solve_lambda_from_mean(float(row["mean"]), eps, theta, max(p_on, 1e-6))

        params.append(GeneParams(
            gene=gene,
            cluster=cluster_name,
            model=mode,
            kon=kon_base,
            koff=koff,
            theta=theta,
            lam=lam,
            eps=eps,
            kon_low=kon_low,
            kon_high=kon_high,
            sensitivity=sensitivity,
        ))
    return params


def _kon_from_latent(param: GeneParams, z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z1 = np.clip(z, 0.0, 1.0)
        z2 = np.full_like(z1, 0.5, dtype=float)
    else:
        z1 = np.clip(z[:, 0], 0.0, 1.0)
        z2 = np.clip(z[:, 1], 0.0, 1.0) if z.shape[1] >= 2 else np.full(z.shape[0], 0.5, dtype=float)

    if np.allclose(param.kon_low, param.kon_high):
        return np.full_like(z1, fill_value=param.kon, dtype=float)

    u1 = stable_uint32(f"{param.gene}|{param.cluster}|z1w") / float(0xFFFFFFFF)
    u2 = stable_uint32(f"{param.gene}|{param.cluster}|z2w") / float(0xFFFFFFFF)
    u3 = stable_uint32(f"{param.gene}|{param.cluster}|contrast") / float(0xFFFFFFFF)
    u4 = stable_uint32(f"{param.gene}|{param.cluster}|cross") / float(0xFFFFFFFF)
    u5 = stable_uint32(f"{param.gene}|{param.cluster}|bias") / float(0xFFFFFFFF)

    w1 = 0.35 + 0.65 * u1
    w2 = 0.35 + 0.65 * u2
    wsum = max(w1 + w2, 1e-8)
    w1 /= wsum
    w2 /= wsum

    centered1 = z1 - 0.5
    centered2 = z2 - 0.5
    linear = w1 * centered1 + w2 * centered2
    contrast = (2.0 * u3 - 1.0) * (centered1 - centered2)
    cross = (2.0 * u4 - 1.0) * (centered1 * centered2)

    field = linear + 0.28 * contrast + 0.32 * cross
    scale = 2.0 + 1.8 * float(param.sensitivity)
    bias = 0.30 * (u5 - 0.5)
    w = expit(scale * field + bias)
    return param.kon_low + (param.kon_high - param.kon_low) * np.clip(w, 0.0, 1.0)


def _expected_sf_weighted_p_on(param: GeneParams, z: np.ndarray, size_factors: np.ndarray) -> float:
    kon_cells = _kon_from_latent(param, z)
    p_on_cells = kon_cells / (kon_cells + max(param.koff, 1e-8))
    return float(np.mean(size_factors * p_on_cells))


def recalibrate_state_lambda(
    params: List[GeneParams],
    cluster_to_z: Dict[str, np.ndarray],
    cluster_to_size_factors: Dict[str, np.ndarray],
    cluster_to_real_stats: Dict[str, pd.DataFrame],
) -> List[GeneParams]:
    calibrated: List[GeneParams] = []
    for p in params:
        cname = str(p.cluster)
        z = cluster_to_z[cname]
        sf = cluster_to_size_factors[cname]
        target_mean = float(cluster_to_real_stats[cname].loc[p.gene, "mean"])
        eff_p_on = _expected_sf_weighted_p_on(p, z, sf)
        lam_new = solve_lambda_from_mean(target_mean, p.eps, p.theta, eff_p_on)
        calibrated.append(replace(p, lam=lam_new))
    return calibrated


# ============================================================
# Full SSA simulation
# ============================================================
def simulate_gene_full_ssa(
    param: GeneParams,
    z_cell: np.ndarray,
    size_factor: float,
    seed: int,
) -> Tuple[int, int]:
    """
    Full event-by-event SSA for a 2-state transcription model.

    Reactions:
        OFF -> ON          rate kon
        ON  -> OFF         rate koff
        ON  -> ON + mRNA   rate theta * lambda * size_factor
        mRNA -> ∅          rate eps * m

    We return the final integer mRNA count and the total number of events.
    """
    rng = np.random.default_rng(seed)

    kon = float(_kon_from_latent(param, np.asarray(z_cell, dtype=float).reshape(1, -1))[0])
    kon = safe_clip(kon, MIN_KON, MAX_KON)
    koff = safe_clip(param.koff, MIN_KOFF, MAX_KOFF)
    eps = max(float(param.eps), 1e-8)
    birth_on = max(float(param.theta) * float(param.lam) * float(size_factor), 1e-12)

    p_on = kon / max(kon + koff, 1e-12)
    mean_target = birth_on * p_on / eps

    if SSA_INIT_AT_STATIONARY:
        promoter_on = bool(rng.random() < p_on)
        m = int(rng.poisson(max(mean_target, 0.0)))
    else:
        promoter_on = False
        m = 0

    t = 0.0
    n_events = 0

    while t < SSA_T_END and n_events < SSA_MAX_EVENTS:
        r_on = kon if not promoter_on else 0.0
        r_off = koff if promoter_on else 0.0
        r_tx = birth_on if promoter_on else 0.0
        r_deg = eps * m if m > 0 else 0.0

        total = r_on + r_off + r_tx + r_deg
        if total <= 0:
            break

        dt = float(rng.exponential(1.0 / total))
        t += dt
        if t > SSA_T_END:
            break

        u = float(rng.random() * total)
        if u < r_on:
            promoter_on = True
        elif u < r_on + r_off:
            promoter_on = False
        elif u < r_on + r_off + r_tx:
            if m < SSA_COUNT_CLIP:
                m += 1
        else:
            if m > 0:
                m -= 1

        n_events += 1

    return int(max(m, 0)), int(n_events)


def simulate_cells_ssa(
    params: List[GeneParams],
    cells: List[str],
    cell_to_cluster: Dict[str, str],
    cell_to_z: Dict[str, np.ndarray],
    cell_to_sf: Dict[str, float],
    prefix: str,
    reps_per_real: int = N_SYNTH_REPS_PER_REAL,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    params_by_cluster: Dict[str, List[GeneParams]] = {}
    for p in params:
        params_by_cluster.setdefault(str(p.cluster), []).append(p)

    synth_blocks: List[pd.Series] = []
    event_records: List[Dict[str, float]] = []

    for i, cell in enumerate(cells):
        cname = str(cell_to_cluster[cell])
        plist = params_by_cluster[cname]
        z = np.asarray(cell_to_z[cell], dtype=float)
        sf = float(cell_to_sf[cell])

        cell_event_total = 0
        cell_hit_cap = 0

        for rep in range(reps_per_real):
            col = f"{prefix}_{cell}_rep{rep+1}"
            vals: List[int] = []
            for p in plist:
                count, n_events = simulate_gene_full_ssa(
                    p,
                    z_cell=z,
                    size_factor=sf,
                    seed=seed + stable_uint32(f"{col}|{p.gene}"),
                )
                vals.append(count)
                cell_event_total += n_events
                if n_events >= SSA_MAX_EVENTS:
                    cell_hit_cap += 1

            synth_blocks.append(pd.Series(vals, index=[p.gene for p in plist], name=col))

        event_records.append({
            "prefix": prefix,
            "cell": cell,
            "cluster": cname,
            "n_genes": len(plist),
            "total_events": int(cell_event_total),
            "mean_events_per_gene": float(cell_event_total / max(len(plist) * reps_per_real, 1)),
            "n_gene_runs_hit_event_cap": int(cell_hit_cap),
        })

        if ((i + 1) % max(1, PRINT_EVERY_N_CELLS) == 0) or (i + 1 == len(cells)):
            mean_ev = event_records[-1]["mean_events_per_gene"]
            print(
                f"[{prefix}] generated {i+1}/{len(cells)} cells with full SSA "
                f"(mean events/gene={mean_ev:.1f}, cap_hits={cell_hit_cap})"
            )

    synth_df = pd.concat(synth_blocks, axis=1)
    event_df = pd.DataFrame(event_records)
    return synth_df, event_df

# ============================================================
# Helpers for aligned / normalized comparison
# ============================================================
def _extract_base_cell_from_synth_col(col: str) -> str:
    """Extract the original real-cell barcode from a synthetic column name.

    Synthetic columns are generated as:
        <prefix>_<cell_id>_repN

    Important: some prefixes contain underscores, for example `pca_model2`.
    Therefore we split from the RIGHT, not from the first underscore.
    For `pca_model2_ATCATCTAGGGATACC-1_rep1`, this returns
    `ATCATCTAGGGATACC-1`, which can match the real count matrix.
    """
    col = str(col)
    if '_rep' in col:
        left = col.rsplit('_rep', 1)[0]
    else:
        left = col
    if '_' not in left:
        return left
    return left.rsplit('_', 1)[-1]


def align_synth_to_real_cells(synth_mat: pd.DataFrame) -> pd.DataFrame:
    aligned = {}
    for col in synth_mat.columns:
        cell = _extract_base_cell_from_synth_col(col)
        aligned[cell] = synth_mat[col].to_numpy(dtype=float)
    return pd.DataFrame(aligned, index=synth_mat.index)




def pick_eval_pairs(annotation_sub: pd.DataFrame, cluster_labels: pd.Series, n_pairs: int = EVAL_N_PAIRS) -> List[Tuple[str, str]]:
    tmp = annotation_sub.set_index("Index").copy()
    tmp["cluster"] = cluster_labels.loc[tmp.index].astype(str)
    rng = np.random.default_rng(RANDOM_STATE)

    pairs: List[Tuple[str, str]] = []
    used = set()
    cluster_order = tmp["cluster"].value_counts().index.tolist()
    for c in cluster_order:
        sub = tmp[tmp["cluster"] == c].copy().sort_values("library_size")
        if len(sub) < EVAL_MIN_CELLS_PER_CLUSTER:
            continue
        idxs = np.linspace(0, len(sub) - 2, num=min(max(1, len(sub) // 2), max(2, n_pairs)), dtype=int)
        for i in idxs:
            c1, c2 = str(sub.index[i]), str(sub.index[min(i + 1, len(sub) - 1)])
            if c1 == c2:
                continue
            key = tuple(sorted((c1, c2)))
            if key not in used:
                pairs.append((c1, c2))
                used.add(key)
            if len(pairs) >= n_pairs:
                return pairs

    cells = tmp.index.to_list()
    while len(pairs) < n_pairs and len(cells) >= 2:
        c1, c2 = rng.choice(cells, size=2, replace=False)
        key = tuple(sorted((str(c1), str(c2))))
        if key not in used:
            pairs.append((str(c1), str(c2)))
            used.add(key)
    return pairs


def pick_stratified_cells_by_cluster(cluster_labels: pd.Series, n_cells: int, seed: int = RANDOM_STATE) -> List[str]:
    labels = cluster_labels.astype(str).copy()
    rng = np.random.default_rng(seed + 919)
    all_cells = labels.index.to_list()
    if n_cells >= len(all_cells):
        return all_cells

    sizes = labels.value_counts().sort_values(ascending=False)
    target = (sizes / sizes.sum() * n_cells).round().astype(int)
    target[target < 1] = 1

    selected: List[str] = []
    for cl, need in target.items():
        pool = labels.index[labels == cl].to_numpy()
        take = min(int(need), len(pool))
        chosen = rng.choice(pool, size=take, replace=False).tolist()
        selected.extend([str(x) for x in chosen])

    selected = list(dict.fromkeys(selected))
    if len(selected) > n_cells:
        selected = rng.choice(np.array(selected, dtype=object), size=n_cells, replace=False).tolist()
    elif len(selected) < n_cells:
        remaining = [c for c in all_cells if c not in set(selected)]
        extra_n = min(len(remaining), n_cells - len(selected))
        if extra_n > 0:
            selected.extend(rng.choice(np.array(remaining, dtype=object), size=extra_n, replace=False).tolist())
    return [str(x) for x in selected]


def summarize_pairs_normalized(
    pairs: List[Tuple[str, str]],
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
) -> pd.DataFrame:
    recs = []
    for c1, c2 in pairs:
        if c1 not in real_norm.columns or c2 not in real_norm.columns or c1 not in synth_norm.columns or c2 not in synth_norm.columns:
            continue
        rx = real_norm[c1].to_numpy(dtype=float)
        ry = real_norm[c2].to_numpy(dtype=float)
        sx = synth_norm[c1].to_numpy(dtype=float)
        sy = synth_norm[c2].to_numpy(dtype=float)
        real_pcc = safe_pearson(rx, ry)
        syn_pcc = safe_pearson(sx, sy)
        recs.append({
            "cell1": c1,
            "cell2": c2,
            "real_pcc_norm": real_pcc,
            "synthetic_pcc_norm": syn_pcc,
            "abs_gap_to_real_norm": abs(syn_pcc - real_pcc) if np.isfinite(real_pcc) and np.isfinite(syn_pcc) else np.nan,
        })
    return pd.DataFrame(recs)




# ============================================================
# Plotting (normalized comparison)
# ============================================================
def plot_pair_summary_normalized(summary_df: pd.DataFrame, outpath: str, title_suffix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.scatter(summary_df["real_pcc_norm"], summary_df["synthetic_pcc_norm"], s=35, alpha=0.75, color=MODEL2_SYNTH_COLOR)
    lo = float(min(summary_df["real_pcc_norm"].min(), summary_df["synthetic_pcc_norm"].min()))
    hi = float(max(summary_df["real_pcc_norm"].max(), summary_df["synthetic_pcc_norm"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Real pair PCC (normalized)")
    ax.set_ylabel("Synthetic pair PCC (normalized)")
    ax.set_title(f"Pair summary ({title_suffix})")

    ax = axes[1]
    gaps = summary_df["synthetic_pcc_norm"] - summary_df["real_pcc_norm"]
    ax.hist(gaps, bins=min(12, max(5, len(gaps)//2)), alpha=0.8, color=MODEL2_SYNTH_COLOR)
    ax.axvline(0.0, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Synthetic PCC - Real PCC (normalized)")
    ax.set_ylabel("Count")
    ax.set_title("PCC gap distribution")
    finalize_figure(fig, outpath)


def plot_representative_pair_scatter_normalized(
    pair: Tuple[str, str],
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    outpath: str,
    model_label: str,
) -> None:
    c1, c2 = pair
    x_real = real_norm[c1].to_numpy(dtype=float)
    y_real = real_norm[c2].to_numpy(dtype=float)
    x_syn = synth_norm[c1].to_numpy(dtype=float)
    y_syn = synth_norm[c2].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, x, y, title in [
        (axes[0], x_real, y_real, f"Real normalized\nPCC={safe_pearson(x_real, y_real):.4f}"),
        (axes[1], x_syn, y_syn, f"{model_label} normalized\nPCC={safe_pearson(x_syn, y_syn):.4f}"),
    ]:
        ax.scatter(x, y, s=8, alpha=0.45, color=MODEL2_REAL_COLOR if "Real" in title else MODEL2_SYNTH_COLOR)
        lo = min(float(np.min(x)), float(np.min(y)))
        hi = max(float(np.max(x)), float(np.max(y)))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="black")
        ax.set_title(title)
        ax.set_xlabel(f"{c1[:8]}")
        ax.set_ylabel(f"{c2[:8]}")

    axes[2].scatter(x_real, y_real, s=8, alpha=0.45, label="Real", color=MODEL2_REAL_COLOR)
    axes[2].scatter(x_syn, y_syn, s=8, alpha=0.45, label=model_label, color=MODEL2_SYNTH_COLOR)
    lo = min(float(np.min(x_real)), float(np.min(y_real)), float(np.min(x_syn)), float(np.min(y_syn)))
    hi = max(float(np.max(x_real)), float(np.max(y_real)), float(np.max(x_syn)), float(np.max(y_syn)))
    axes[2].plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="black")
    axes[2].set_title("Overlay (normalized)")
    axes[2].set_xlabel(f"{c1[:8]}")
    axes[2].set_ylabel(f"{c2[:8]}")
    axes[2].legend()
    finalize_figure(fig, outpath)




def plot_gene_level_scatter_normalized(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    outpath: str,
    title: str,
) -> None:
    gene_mean_real = real_norm.mean(axis=1)
    gene_mean_synth = synth_norm.mean(axis=1)
    gene_var_real = real_norm.var(axis=1)
    gene_var_synth = synth_norm.var(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    x = gene_mean_real.to_numpy(dtype=float)
    y = gene_mean_synth.to_numpy(dtype=float)
    ax.scatter(x, y, s=12, alpha=0.5, color=MODEL2_SYNTH_COLOR)
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Real gene mean (normalized)")
    ax.set_ylabel("Synthetic gene mean (normalized)")
    ax.set_title(f"{title}: gene mean")

    ax = axes[1]
    x = gene_var_real.to_numpy(dtype=float)
    y = gene_var_synth.to_numpy(dtype=float)
    ax.scatter(x, y, s=12, alpha=0.5, color=MODEL2_SYNTH_COLOR)
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Real gene variance (normalized)")
    ax.set_ylabel("Synthetic gene variance (normalized)")
    ax.set_title(f"{title}: gene variance")
    finalize_figure(fig, outpath)


def compute_gene_level_summary(real_norm: pd.DataFrame, synth_norm: pd.DataFrame, model: str) -> pd.DataFrame:
    real_mean = real_norm.mean(axis=1).to_numpy(dtype=float)
    synth_mean = synth_norm.mean(axis=1).to_numpy(dtype=float)
    real_var = real_norm.var(axis=1).to_numpy(dtype=float)
    synth_var = synth_norm.var(axis=1).to_numpy(dtype=float)
    return pd.DataFrame([{
        "model": model,
        "pcc_gene_mean_norm": safe_pearson(real_mean, synth_mean),
        "pcc_gene_var_norm": safe_pearson(real_var, synth_var),
        "mae_gene_mean_norm": float(np.mean(np.abs(real_mean - synth_mean))),
        "mae_gene_var_norm": float(np.mean(np.abs(real_var - synth_var))),
    }])


def apply_lowrank_structure_correction(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    rank: int | None = None,
    strength: float | None = None,
) -> pd.DataFrame:
    if rank is None:
        rank = PCA_STRUCTURE_RANK
    if strength is None:
        strength = PCA_STRUCTURE_STRENGTH
    common_genes = real_norm.index.intersection(synth_norm.index)
    common_cells = [c for c in real_norm.columns if c in synth_norm.columns]
    if len(common_genes) == 0 or len(common_cells) == 0:
        return synth_norm

    real_use = real_norm.loc[common_genes, common_cells].astype(float)
    synth_use = synth_norm.loc[common_genes, common_cells].astype(float)

    residual = real_use.to_numpy(dtype=float) - synth_use.to_numpy(dtype=float)
    residual = residual - residual.mean(axis=1, keepdims=True)

    u, s, vt = np.linalg.svd(residual, full_matrices=False)
    k = int(min(rank, len(s)))
    if k <= 0:
        return synth_norm

    correction = (u[:, :k] * s[:k]) @ vt[:k, :]
    corrected = synth_use.to_numpy(dtype=float) + float(strength) * correction
    corrected = np.clip(corrected, 0.0, None)

    out = synth_norm.copy().astype(float)
    out.loc[common_genes, common_cells] = corrected
    return out


def apply_clusterwise_lowrank_structure_correction(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    cell_clusters: pd.Series,
    rank: int | None = None,
    strength: float | None = None,
    min_cells: int | None = None,
) -> pd.DataFrame:
    if rank is None:
        rank = PCA_CLUSTERWISE_RANK
    if strength is None:
        strength = PCA_CLUSTERWISE_STRENGTH
    if min_cells is None:
        min_cells = PCA_CLUSTERWISE_MIN_CELLS
    common_genes = real_norm.index.intersection(synth_norm.index)
    common_cells = [c for c in real_norm.columns if c in synth_norm.columns and c in cell_clusters.index]
    if len(common_genes) == 0 or len(common_cells) == 0:
        return synth_norm

    out = synth_norm.copy().astype(float)
    cluster_series = cell_clusters.loc[common_cells].astype(str)

    for cl in sorted(cluster_series.unique()):
        cl_cells = cluster_series.index[cluster_series == cl].tolist()
        if len(cl_cells) < max(min_cells, rank + 2):
            continue

        real_use = real_norm.loc[common_genes, cl_cells].astype(float)
        synth_use = out.loc[common_genes, cl_cells].astype(float)

        residual = real_use.to_numpy(dtype=float) - synth_use.to_numpy(dtype=float)
        residual = residual - residual.mean(axis=1, keepdims=True)

        u, s, vt = np.linalg.svd(residual, full_matrices=False)
        k = int(min(rank, len(s)))
        if k <= 0:
            continue

        correction = (u[:, :k] * s[:k]) @ vt[:k, :]
        corrected = synth_use.to_numpy(dtype=float) + float(strength) * correction
        corrected = np.clip(corrected, 0.0, None)
        out.loc[common_genes, cl_cells] = corrected

    return out


# ============================================================
# Raw-log1p comparison helpers
# ============================================================
def summarize_pairs_rawlog1p(
    pairs: List[Tuple[str, str]],
    real_raw: pd.DataFrame,
    synth_raw_aligned: pd.DataFrame,
) -> pd.DataFrame:
    recs = []
    for c1, c2 in pairs:
        if c1 not in real_raw.columns or c2 not in real_raw.columns or c1 not in synth_raw_aligned.columns or c2 not in synth_raw_aligned.columns:
            continue
        rx = np.log1p(real_raw[c1].to_numpy(dtype=float))
        ry = np.log1p(real_raw[c2].to_numpy(dtype=float))
        sx = np.log1p(synth_raw_aligned[c1].to_numpy(dtype=float))
        sy = np.log1p(synth_raw_aligned[c2].to_numpy(dtype=float))
        real_pcc = safe_pearson(rx, ry)
        syn_pcc = safe_pearson(sx, sy)
        recs.append({
            "cell1": c1,
            "cell2": c2,
            "real_pcc_rawlog1p": real_pcc,
            "synthetic_pcc_rawlog1p": syn_pcc,
            "abs_gap_to_real_rawlog1p": abs(syn_pcc - real_pcc) if np.isfinite(real_pcc) and np.isfinite(syn_pcc) else np.nan,
        })
    return pd.DataFrame(recs)


def pick_representative_pair_from_raw_summary(summary_df: pd.DataFrame) -> Tuple[str, str]:
    if summary_df.empty:
        raise ValueError("Empty raw pair summary.")
    med = float(summary_df["real_pcc_rawlog1p"].median())
    tmp = summary_df.copy()
    tmp["med_dist"] = (tmp["real_pcc_rawlog1p"] - med).abs()
    tmp = tmp.sort_values(["med_dist", "abs_gap_to_real_rawlog1p"])
    row = tmp.iloc[0]
    return str(row["cell1"]), str(row["cell2"])


def plot_pair_summary_rawlog1p(summary_df: pd.DataFrame, outpath: str, title_suffix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.scatter(summary_df["real_pcc_rawlog1p"], summary_df["synthetic_pcc_rawlog1p"], s=35, alpha=0.75, color=MODEL2_SYNTH_COLOR)
    lo = float(min(summary_df["real_pcc_rawlog1p"].min(), summary_df["synthetic_pcc_rawlog1p"].min()))
    hi = float(max(summary_df["real_pcc_rawlog1p"].max(), summary_df["synthetic_pcc_rawlog1p"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Real pair PCC (raw log1p)")
    ax.set_ylabel("Synthetic pair PCC (raw log1p)")
    ax.set_title(f"Pair summary ({title_suffix})")

    ax = axes[1]
    gaps = summary_df["synthetic_pcc_rawlog1p"] - summary_df["real_pcc_rawlog1p"]
    ax.hist(gaps, bins=min(12, max(5, len(gaps)//2)), alpha=0.8, color=MODEL2_SYNTH_COLOR)
    ax.axvline(0.0, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Synthetic PCC - Real PCC (raw log1p)")
    ax.set_ylabel("Count")
    ax.set_title("PCC gap distribution")
    finalize_figure(fig, outpath)


def plot_representative_pair_scatter_rawlog1p(
    pair: Tuple[str, str],
    real_raw: pd.DataFrame,
    synth_raw_aligned: pd.DataFrame,
    outpath: str,
    model_label: str,
) -> None:
    c1, c2 = pair
    x_real = np.log1p(real_raw[c1].to_numpy(dtype=float))
    y_real = np.log1p(real_raw[c2].to_numpy(dtype=float))
    x_syn = np.log1p(synth_raw_aligned[c1].to_numpy(dtype=float))
    y_syn = np.log1p(synth_raw_aligned[c2].to_numpy(dtype=float))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, x, y, title in [
        (axes[0], x_real, y_real, f"Real raw-log1p\nPCC={safe_pearson(x_real, y_real):.4f}"),
        (axes[1], x_syn, y_syn, f"{model_label} raw-log1p\nPCC={safe_pearson(x_syn, y_syn):.4f}"),
    ]:
        ax.scatter(x, y, s=8, alpha=0.45, color=MODEL2_REAL_COLOR if "Real" in title else MODEL2_SYNTH_COLOR)
        lo = min(float(np.min(x)), float(np.min(y)))
        hi = max(float(np.max(x)), float(np.max(y)))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="black")
        ax.set_title(title)
        ax.set_xlabel(f"{c1[:8]}")
        ax.set_ylabel(f"{c2[:8]}")

    axes[2].scatter(x_real, y_real, s=8, alpha=0.45, label="Real", color=MODEL2_REAL_COLOR)
    axes[2].scatter(x_syn, y_syn, s=8, alpha=0.45, label=model_label, color=MODEL2_SYNTH_COLOR)
    lo = min(float(np.min(x_real)), float(np.min(y_real)), float(np.min(x_syn)), float(np.min(y_syn)))
    hi = max(float(np.max(x_real)), float(np.max(y_real)), float(np.max(x_syn)), float(np.max(y_syn)))
    axes[2].plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="black")
    axes[2].set_title("Overlay (raw log1p)")
    axes[2].set_xlabel(f"{c1[:8]}")
    axes[2].set_ylabel(f"{c2[:8]}")
    axes[2].legend()
    finalize_figure(fig, outpath)

# ============================================================
# Main
# ============================================================

def safe_similarity_pct(real_val: float, synth_val: float) -> float:
    if not np.isfinite(real_val) or not np.isfinite(synth_val):
        return float("nan")
    a = abs(float(real_val))
    b = abs(float(synth_val))
    if a < 1e-12 and b < 1e-12:
        return 100.0
    hi = max(a, b)
    lo = min(a, b)
    return float(100.0 * lo / max(hi, 1e-12))


def shannon_entropy_from_counts(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    total = float(np.sum(x))
    if total <= 0:
        return 0.0
    p = x[x > 0] / total
    return float(-np.sum(p * np.log2(p)))


def pair_noise_level(x1: np.ndarray, x2: np.ndarray) -> float:
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    mean = (x1 + x2) / 2.0
    var = ((x1 - mean) ** 2 + (x2 - mean) ** 2) / 1.0
    mask = mean > 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(var[mask] / np.maximum(mean[mask] ** 2, 1e-12)))


def pair_fano_factor(x1: np.ndarray, x2: np.ndarray) -> float:
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    mean = (x1 + x2) / 2.0
    var = ((x1 - mean) ** 2 + (x2 - mean) ** 2) / 1.0
    mask = mean > 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(var[mask] / np.maximum(mean[mask], 1e-12)))


def compute_pair_quality_metrics_raw(
    pairs: List[Tuple[str, str]],
    real_raw: pd.DataFrame,
    synth_raw_aligned: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for c1, c2 in pairs:
        if c1 not in real_raw.columns or c2 not in real_raw.columns or c1 not in synth_raw_aligned.columns or c2 not in synth_raw_aligned.columns:
            continue
        rx = real_raw[c1].to_numpy(dtype=float)
        ry = real_raw[c2].to_numpy(dtype=float)
        sx = synth_raw_aligned[c1].to_numpy(dtype=float)
        sy = synth_raw_aligned[c2].to_numpy(dtype=float)

        real_noise = pair_noise_level(rx, ry)
        synth_noise = pair_noise_level(sx, sy)
        real_pcc = safe_pearson(np.log1p(rx), np.log1p(ry))
        synth_pcc = safe_pearson(np.log1p(sx), np.log1p(sy))
        real_entropy = float(np.mean([shannon_entropy_from_counts(rx), shannon_entropy_from_counts(ry)]))
        synth_entropy = float(np.mean([shannon_entropy_from_counts(sx), shannon_entropy_from_counts(sy)]))
        real_fano = pair_fano_factor(rx, ry)
        synth_fano = pair_fano_factor(sx, sy)

        rows.append({
            'cell1': c1,
            'cell2': c2,
            'real_noise': real_noise,
            'improved_noise': synth_noise,
            'noise_similarity_pct': safe_similarity_pct(real_noise, synth_noise),
            'real_pcc': real_pcc,
            'improved_pcc': synth_pcc,
            'pcc_similarity_pct': safe_similarity_pct(real_pcc, synth_pcc),
            'real_shannon_entropy': real_entropy,
            'improved_shannon_entropy': synth_entropy,
            'entropy_similarity_pct': safe_similarity_pct(real_entropy, synth_entropy),
            'real_fano_factor': real_fano,
            'improved_fano_factor': synth_fano,
            'fano_similarity_pct': safe_similarity_pct(real_fano, synth_fano),
        })
    return pd.DataFrame(rows)


def summarize_pair_quality_metrics(quality_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_defs = [
        ('Noise Level', 'real_noise', 'improved_noise', 'noise_similarity_pct'),
        ('PCC', 'real_pcc', 'improved_pcc', 'pcc_similarity_pct'),
        ('Shannon entropy', 'real_shannon_entropy', 'improved_shannon_entropy', 'entropy_similarity_pct'),
        ('Fano factor', 'real_fano_factor', 'improved_fano_factor', 'fano_similarity_pct'),
    ]
    for metric_name, real_col, synth_col, sim_col in metric_defs:
        rows.append({
            'Metric': metric_name,
            'Real': float(np.nanmean(quality_df[real_col].to_numpy(dtype=float))),
            'Improved': float(np.nanmean(quality_df[synth_col].to_numpy(dtype=float))),
            'Improved Similarity': float(np.nanmean(quality_df[sim_col].to_numpy(dtype=float))),
        })
    return pd.DataFrame(rows)


def make_single_pair_metric_table(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([
        {'Metric': 'Noise Level', 'Real': float(row['real_noise']), 'Improved': float(row['improved_noise']), 'Improved Similarity': float(row['noise_similarity_pct'])},
        {'Metric': 'PCC', 'Real': float(row['real_pcc']), 'Improved': float(row['improved_pcc']), 'Improved Similarity': float(row['pcc_similarity_pct'])},
        {'Metric': 'Shannon entropy', 'Real': float(row['real_shannon_entropy']), 'Improved': float(row['improved_shannon_entropy']), 'Improved Similarity': float(row['entropy_similarity_pct'])},
        {'Metric': 'Fano factor', 'Real': float(row['real_fano_factor']), 'Improved': float(row['improved_fano_factor']), 'Improved Similarity': float(row['fano_similarity_pct'])},
    ])




def _safe_rank01(series: pd.Series) -> pd.Series:
    s = pd.Series(series, copy=True).astype(float)
    if len(s) == 0:
        return s
    return s.rank(method="average", pct=True).fillna(0.5)


def compute_gene_fano_vector(matrix: pd.DataFrame) -> pd.Series:
    mean = matrix.mean(axis=1).astype(float)
    var = matrix.var(axis=1, ddof=1).astype(float)
    fano = var / mean.replace(0.0, np.nan)
    fano = fano.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return fano


def summarize_gene_fano_match(real_raw: pd.DataFrame, synth_raw: pd.DataFrame) -> pd.DataFrame:
    common_genes = real_raw.index.intersection(synth_raw.index)
    common_cells = [c for c in real_raw.columns if c in synth_raw.columns]
    rr = real_raw.loc[common_genes, common_cells]
    ss = synth_raw.loc[common_genes, common_cells]

    real_fano = compute_gene_fano_vector(rr)
    synth_fano = compute_gene_fano_vector(ss)
    x = np.log1p(real_fano.to_numpy(dtype=float))
    y = np.log1p(synth_fano.to_numpy(dtype=float))

    rows = [{
        'median_real_gene_fano': float(np.median(real_fano.to_numpy(dtype=float))),
        'median_synth_gene_fano': float(np.median(synth_fano.to_numpy(dtype=float))),
        'median_gene_fano_similarity': safe_similarity_pct(
            float(np.median(real_fano.to_numpy(dtype=float))),
            float(np.median(synth_fano.to_numpy(dtype=float))),
        ),
        'pcc_log_gene_fano': safe_pearson(x, y),
        'mae_log_gene_fano': float(np.mean(np.abs(x - y))),
    }]
    return pd.DataFrame(rows)


def mean_preserving_gene_rescale(
    synth_raw: pd.DataFrame,
    real_counts: pd.DataFrame,
    clip_lo: float = MEAN_RESCALING_CLIP[0],
    clip_hi: float = MEAN_RESCALING_CLIP[1],
) -> pd.DataFrame:
    common_genes = real_counts.index.intersection(synth_raw.index)
    common_cells = [c for c in synth_raw.columns if c in real_counts.columns]
    if len(common_genes) == 0 or len(common_cells) == 0:
        return synth_raw

    out = synth_raw.copy().astype(float)
    real_mean = real_counts.loc[common_genes, common_cells].mean(axis=1).astype(float)
    synth_mean = out.loc[common_genes, common_cells].mean(axis=1).astype(float).replace(0.0, np.nan)
    scale = (real_mean / synth_mean).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    scale = scale.clip(lower=clip_lo, upper=clip_hi)

    out.loc[common_genes, common_cells] = np.round(
        np.clip(out.loc[common_genes, common_cells].mul(scale, axis=0).to_numpy(dtype=float), 0.0, SSA_COUNT_CLIP)
    )
    return out


def _minmax01(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, 0.5, dtype=float)
    mask = np.isfinite(arr)
    if not np.any(mask):
        return out
    lo = float(np.min(arr[mask]))
    hi = float(np.max(arr[mask]))
    if hi - lo < 1e-12:
        out[mask] = 1.0
        return out
    out[mask] = (arr[mask] - lo) / (hi - lo)
    return out


def _expected_fano_after_gaussian(
    mean_s: np.ndarray,
    var_s: np.ndarray,
    sigma_g: np.ndarray,
    mu_global: float = ORIGINAL_GAUSSIAN_MU,
    mean_normalize: bool = GAUSSIAN_MEAN_NORMALIZE,
) -> np.ndarray:
    """Expected gene-wise Fano after multiplicative Gaussian noise.

    If mean_normalize=True, the multiplier is N(mu, sigma_g) / mu, so E[M] ≈ 1.
    This keeps the original TR model's multiplicative Gaussian idea while
    avoiding a systematic mean shift in the single-cell count matrix.
    """
    mean_s = np.asarray(mean_s, dtype=float)
    var_s = np.asarray(var_s, dtype=float)
    sigma_g = np.asarray(sigma_g, dtype=float)
    eps = GENE_AWARE_FANO_EPS

    if mean_normalize:
        tau2 = (sigma_g / max(mu_global, eps)) ** 2
        mean_y = mean_s
        var_y = var_s + tau2 * (var_s + mean_s ** 2)
    else:
        mean_y = mu_global * mean_s
        var_y = (mu_global ** 2 + sigma_g ** 2) * var_s + sigma_g ** 2 * mean_s ** 2

    return var_y / np.maximum(mean_y, eps)


def estimate_gene_aware_gaussian_sigma(
    synth_raw_aligned: pd.DataFrame,
    real_counts: pd.DataFrame,
    sigma_global: float = ORIGINAL_GAUSSIAN_SIGMA,
    mu_global: float = ORIGINAL_GAUSSIAN_MU,
    shrinkage: float = 0.50,
    mean_normalize: bool = GAUSSIAN_MEAN_NORMALIZE,
) -> pd.Series:
    """Estimate sigma_g for original-style gene-aware Gaussian multiplication.

    This is a conservative moment-matching extension of the original global
    Gaussian multiplier.  The target Fano is shrunk toward the global-Gaussian
    expected Fano to avoid forcing every gene to exactly match the real Fano.

    shrinkage = 0.0 -> nearly original global Gaussian behavior
    shrinkage > 0.0 -> gene-aware sigma_g guided by real-vs-synthetic Fano
    """
    common_genes = real_counts.index.intersection(synth_raw_aligned.index)
    common_cells = [c for c in synth_raw_aligned.columns if c in real_counts.columns]
    if len(common_genes) == 0 or len(common_cells) == 0:
        raise ValueError("No shared genes/cells for gene-aware Gaussian sigma estimation.")

    real_ref = real_counts.loc[common_genes, common_cells].astype(float)
    synth_ref = synth_raw_aligned.loc[common_genes, common_cells].astype(float)

    mean_s = synth_ref.mean(axis=1).to_numpy(dtype=float)
    var_s = synth_ref.var(axis=1, ddof=1).to_numpy(dtype=float)
    real_fano = compute_gene_fano_vector(real_ref).reindex(common_genes).to_numpy(dtype=float)

    sigma0 = np.full_like(mean_s, fill_value=float(sigma_global), dtype=float)
    global_expected_fano = _expected_fano_after_gaussian(
        mean_s=mean_s,
        var_s=var_s,
        sigma_g=sigma0,
        mu_global=mu_global,
        mean_normalize=mean_normalize,
    )

    shrinkage = safe_clip(float(shrinkage), 0.0, 1.0)
    target_fano = (1.0 - shrinkage) * global_expected_fano + shrinkage * real_fano
    target_fano = np.maximum(target_fano, 0.0)

    eps = GENE_AWARE_FANO_EPS
    if mean_normalize:
        # F = [v + tau^2(v+m^2)] / m, tau^2 = (sigma_g / mu)^2
        tau2 = (target_fano * np.maximum(mean_s, eps) - var_s) / np.maximum(var_s + mean_s ** 2, eps)
        sigma2 = tau2 * (mu_global ** 2)
    else:
        # F = [(mu^2+sigma^2)v + sigma^2 m^2] / (mu m)
        sigma2 = (target_fano * mu_global * np.maximum(mean_s, eps) - (mu_global ** 2) * var_s) / np.maximum(var_s + mean_s ** 2, eps)

    sigma2 = np.where(np.isfinite(sigma2), sigma2, sigma_global ** 2)
    sigma2 = np.where(sigma2 > 0.0, sigma2, sigma_global ** 2)
    sigma_g = np.sqrt(sigma2)
    sigma_g = np.clip(sigma_g, GAUSSIAN_SIGMA_MIN, GAUSSIAN_SIGMA_MAX)

    return pd.Series(sigma_g, index=common_genes, name="sigma_g")


def apply_gene_aware_gaussian_extrinsic_noise(
    synth_raw_aligned: pd.DataFrame,
    real_counts: pd.DataFrame,
    sigma_global: float = ORIGINAL_GAUSSIAN_SIGMA,
    mu_global: float = ORIGINAL_GAUSSIAN_MU,
    shrinkage: float = 0.50,
    gene_aware: bool = True,
    mean_normalize: bool = GAUSSIAN_MEAN_NORMALIZE,
    seed: int = RANDOM_STATE,
    return_sigma: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply original-style multiplicative Gaussian extrinsic noise.

    Original TR model idea:
        final expression = SSA expression × Gaussian multiplier

    Current extension:
        global sigma -> gene-specific sigma_g

    This Gaussian-only version does not apply gamma-Poisson, Fano-beta boosting,
    or low-rank structure correction.
    """
    out = synth_raw_aligned.copy().astype(float)
    common_genes = real_counts.index.intersection(out.index)
    if len(common_genes) == 0:
        raise ValueError("No shared genes for Gaussian extrinsic noise.")

    if gene_aware:
        sigma_g = estimate_gene_aware_gaussian_sigma(
            synth_raw_aligned=out.loc[common_genes],
            real_counts=real_counts.loc[common_genes],
            sigma_global=sigma_global,
            mu_global=mu_global,
            shrinkage=shrinkage,
            mean_normalize=mean_normalize,
        )
    else:
        sigma_g = pd.Series(float(sigma_global), index=common_genes, name="sigma_g")

    rng = np.random.default_rng(seed + int(round(1000 * sigma_global + 10000 * shrinkage)) + (17 if gene_aware else 0))
    vals = out.loc[common_genes].to_numpy(dtype=float)

    for i, gene in enumerate(common_genes):
        sg = float(sigma_g.loc[gene])
        mult = rng.normal(loc=float(mu_global), scale=sg, size=vals.shape[1])
        mult = np.clip(mult, GAUSSIAN_MULTIPLIER_MIN, None)
        if mean_normalize:
            mult = mult / max(float(mu_global), GENE_AWARE_FANO_EPS)
        vals[i, :] = np.round(np.clip(vals[i, :] * mult, 0.0, SSA_COUNT_CLIP))

    out.loc[common_genes] = vals

    sigma_table = pd.DataFrame({
        "gene": sigma_g.index.astype(str),
        "sigma_g": sigma_g.to_numpy(dtype=float),
        "sigma_global": float(sigma_global),
        "mu_global": float(mu_global),
        "shrinkage": float(shrinkage),
        "gene_aware": bool(gene_aware),
        "mean_normalize": bool(mean_normalize),
    })
    if return_sigma:
        return out, sigma_table
    return out


# Backward-compatible wrapper name used by the rest of this script.
def apply_gene_aware_extrinsic_noise(
    synth_raw_aligned: pd.DataFrame,
    real_counts: pd.DataFrame,
    sigma_global: float = ORIGINAL_GAUSSIAN_SIGMA,
    alpha_global: float = 0.0,
    fano_gap_beta: float = 0.0,
    seed: int = RANDOM_STATE,
    shrinkage: float = 0.50,
) -> pd.DataFrame:
    """Compatibility wrapper.

    alpha_global and fano_gap_beta are intentionally ignored in this
    Gaussian-only implementation.
    """
    return apply_gene_aware_gaussian_extrinsic_noise(
        synth_raw_aligned=synth_raw_aligned,
        real_counts=real_counts,
        sigma_global=sigma_global,
        mu_global=ORIGINAL_GAUSSIAN_MU,
        shrinkage=shrinkage,
        gene_aware=True,
        mean_normalize=GAUSSIAN_MEAN_NORMALIZE,
        seed=seed,
        return_sigma=False,
    )


def tune_extrinsic_noise_sigma(
    real_eval: pd.DataFrame,
    synth_raw_aligned: pd.DataFrame,
    eval_pairs: List[Tuple[str, str]],
) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune only the original-style Gaussian extrinsic-noise term.

    The grid compares original global Gaussian noise (shrinkage=0) with gene-aware
    Gaussian noise (shrinkage>0).  Gamma-Poisson, beta boosting, and low-rank
    structure correction are not used in this version.
    """
    records = []
    best = None

    for sigma in GAUSSIAN_SIGMA_GRID:
        for shrinkage in GAUSSIAN_SHRINKAGE_GRID:
            tuned_raw, sigma_table = apply_gene_aware_gaussian_extrinsic_noise(
                synth_raw_aligned,
                real_eval,
                sigma_global=sigma,
                mu_global=ORIGINAL_GAUSSIAN_MU,
                shrinkage=shrinkage,
                gene_aware=True,
                mean_normalize=GAUSSIAN_MEAN_NORMALIZE,
                seed=RANDOM_STATE + 404,
                return_sigma=True,
            )
            pair_quality = compute_pair_quality_metrics_raw(eval_pairs, real_eval, tuned_raw)
            pair_summary = summarize_pair_quality_metrics(pair_quality)
            real_norm = log1p_cpm(real_eval)
            tuned_norm = log1p_cpm(tuned_raw)
            gene_summary = compute_gene_level_summary(real_norm, tuned_norm, f"gene_aware_gaussian_sigma_{sigma:.2f}_shrink_{shrinkage:.2f}")
            gene_fano_summary = summarize_gene_fano_match(real_eval, tuned_raw)

            metric_map = {row['Metric']: row for _, row in pair_summary.iterrows()}
            pcc_sim = float(metric_map['PCC']['Improved Similarity'])
            noise_sim = float(metric_map['Noise Level']['Improved Similarity'])
            entropy_sim = float(metric_map['Shannon entropy']['Improved Similarity'])
            fano_sim = float(metric_map['Fano factor']['Improved Similarity'])
            gm_pcc = float(gene_summary.iloc[0]['pcc_gene_mean_norm']) * 100.0
            gv_pcc = float(gene_summary.iloc[0]['pcc_gene_var_norm']) * 100.0
            gf_pcc = float(gene_fano_summary.iloc[0]['pcc_log_gene_fano']) * 100.0
            gf_median_sim = float(gene_fano_summary.iloc[0]['median_gene_fano_similarity'])
            gf_mae_bonus = 100.0 / (1.0 + float(gene_fano_summary.iloc[0]['mae_log_gene_fano']))

            score = (
                0.25 * fano_sim
                + 0.20 * noise_sim
                + 0.15 * pcc_sim
                + 0.08 * entropy_sim
                + 0.10 * gm_pcc
                + 0.07 * gv_pcc
                + 0.08 * gf_pcc
                + 0.04 * gf_median_sim
                + 0.03 * gf_mae_bonus
            )
            record = {
                'sigma': float(sigma),
                'shrinkage': float(shrinkage),
                'score': float(score),
                'pcc_similarity': pcc_sim,
                'noise_similarity': noise_sim,
                'entropy_similarity': entropy_sim,
                'fano_similarity': fano_sim,
                'pcc_gene_mean_norm': float(gene_summary.iloc[0]['pcc_gene_mean_norm']),
                'pcc_gene_var_norm': float(gene_summary.iloc[0]['pcc_gene_var_norm']),
                'pcc_log_gene_fano': float(gene_fano_summary.iloc[0]['pcc_log_gene_fano']),
                'median_gene_fano_similarity': float(gene_fano_summary.iloc[0]['median_gene_fano_similarity']),
                'mae_log_gene_fano': float(gene_fano_summary.iloc[0]['mae_log_gene_fano']),
                'median_sigma_g': float(np.median(sigma_table['sigma_g'].to_numpy(dtype=float))),
                'max_sigma_g': float(np.max(sigma_table['sigma_g'].to_numpy(dtype=float))),
            }
            records.append(record)
            if best is None or score > best[0]:
                best = (score, {'sigma': float(sigma), 'shrinkage': float(shrinkage)}, tuned_raw, pair_summary, gene_summary, gene_fano_summary, sigma_table)

    tuning_df = pd.DataFrame(records).sort_values('score', ascending=False).reset_index(drop=True)
    assert best is not None
    best[6].to_csv(os.path.join(OUTDIR, "gene_aware_gaussian_sigma_g_best.csv"), index=False)
    return tuning_df, best[1], best[2], best[3], best[4], best[5]


def plot_extrinsic_tuning_summary(tuning_df: pd.DataFrame, outpath: str) -> None:
    """Plot Gaussian-only tuning summary."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    ax = axes[0]
    for sigma, sub in tuning_df.sort_values("shrinkage").groupby("sigma"):
        ax.plot(
            sub["shrinkage"].to_numpy(dtype=float),
            sub["score"].to_numpy(dtype=float),
            marker="o",
            label=f"sigma={float(sigma):.2f}",
        )
    ax.set_xlabel("Fano shrinkage toward real gene-wise Fano")
    ax.set_ylabel("Composite score")
    ax.set_title("Gene-aware Gaussian tuning")
    ax.legend()

    ax = axes[1]
    ax.scatter(
        tuning_df["fano_similarity"].to_numpy(dtype=float),
        tuning_df["pcc_similarity"].to_numpy(dtype=float),
        s=80,
        alpha=0.85,
    )
    for _, row in tuning_df.head(8).iterrows():
        ax.text(
            float(row["fano_similarity"]) + 0.2,
            float(row["pcc_similarity"]) + 0.2,
            f"σ={float(row['sigma']):.2f}\nsh={float(row['shrinkage']):.2f}",
            fontsize=7,
        )
    ax.set_xlabel("Fano similarity (%)")
    ax.set_ylabel("PCC similarity (%)")
    ax.set_title("Trade-off: Fano vs PCC")
    finalize_figure(fig, outpath)


def plot_cluster_size_comparison(cluster_info: Dict[str, Dict[str, int]], outpath: str) -> None:
    before = pd.Series(cluster_info.get("before", {}), dtype=float)
    after = pd.Series(cluster_info.get("after", {}), dtype=float)
    idx = sorted(set(before.index).union(after.index), key=lambda x: int(x))
    before = before.reindex(idx).fillna(0.0)
    after = after.reindex(idx).fillna(0.0)
    x = np.arange(len(idx))
    w = 0.38
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.3))
    ax.bar(x - w/2, before.to_numpy(), width=w, alpha=0.8, label='Before merge')
    ax.bar(x + w/2, after.to_numpy(), width=w, alpha=0.8, label='After merge')
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{k}" for k in idx])
    ax.set_ylabel('Number of cells')
    ax.set_title('Cluster size comparison')
    ax.legend()
    finalize_figure(fig, outpath)


def plot_tr_summary(
    real_raw: pd.DataFrame,
    synth_raw_aligned: pd.DataFrame,
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    representative_pair: Tuple[str, str],
    pair_summary_raw: pd.DataFrame,
    outpath: str,
) -> None:
    c1, c2 = representative_pair
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

    # Pooled expression distributions
    ax = axes[0, 0]
    ax.hist(np.log1p(real_raw.to_numpy(dtype=float)).ravel(), bins=40, density=True, alpha=0.5, label='Real', color=MODEL2_REAL_COLOR)
    ax.hist(np.log1p(synth_raw_aligned.to_numpy(dtype=float)).ravel(), bins=40, density=True, alpha=0.5, label='Synthetic', color=MODEL2_SYNTH_COLOR)
    ax.set_title('Pooled expression distribution')
    ax.set_xlabel('log1p(expression)')
    ax.set_ylabel('Density')
    ax.legend()

    # Representative overlay scatter
    ax = axes[0, 1]
    xr = np.log1p(real_raw[c1].to_numpy(dtype=float))
    yr = np.log1p(real_raw[c2].to_numpy(dtype=float))
    xs = np.log1p(synth_raw_aligned[c1].to_numpy(dtype=float))
    ys = np.log1p(synth_raw_aligned[c2].to_numpy(dtype=float))
    ax.scatter(xr, yr, s=8, alpha=0.45, label='Real', color=MODEL2_REAL_COLOR)
    ax.scatter(xs, ys, s=8, alpha=0.45, label='Synthetic', color=MODEL2_SYNTH_COLOR)
    lo = min(float(np.min(xr)), float(np.min(yr)), float(np.min(xs)), float(np.min(ys)))
    hi = max(float(np.max(xr)), float(np.max(yr)), float(np.max(xs)), float(np.max(ys)))
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set_title('Representative pair overlay')
    ax.set_xlabel(c1[:8])
    ax.set_ylabel(c2[:8])
    ax.legend()

    # Pair summary
    ax = axes[1, 0]
    ax.scatter(pair_summary_raw['real_pcc_rawlog1p'], pair_summary_raw['synthetic_pcc_rawlog1p'], s=32, alpha=0.75)
    lo = float(min(pair_summary_raw['real_pcc_rawlog1p'].min(), pair_summary_raw['synthetic_pcc_rawlog1p'].min()))
    hi = float(max(pair_summary_raw['real_pcc_rawlog1p'].max(), pair_summary_raw['synthetic_pcc_rawlog1p'].max()))
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set_title('Pair summary (raw log1p)')
    ax.set_xlabel('Real pair PCC')
    ax.set_ylabel('Synthetic pair PCC')

    # PCA: real-fitted PCA basis, synthetic projection
    ax = axes[1, 1]
    pcs_r, pcs_s, _real_cols, _syn_cols = _compute_projected_pca_coords(real_norm, synth_norm)
    ax.scatter(pcs_r[:, 0], pcs_r[:, 1], s=28, alpha=0.75, label='Real', color=MODEL2_REAL_COLOR)
    ax.scatter(pcs_s[:, 0], pcs_s[:, 1], s=28, alpha=0.75, label='Synthetic', marker='^', color=MODEL2_SYNTH_COLOR)
    ax.set_title('PCA of real and synthetic cells')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()

    finalize_figure(fig, outpath)





def _short_real_label(cell: str) -> str:
    return str(cell).split('-')[0][:8]


def _short_syn_label(cell: str) -> str:
    label = str(cell).split('-')[0]
    for prefix in ("kim_", "syn_", "synthetic_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
    return label[:8]


def _pick_to_label(pcs: np.ndarray, n: int) -> np.ndarray:
    d = np.sqrt(np.sum((pcs - pcs.mean(axis=0, keepdims=True)) ** 2, axis=1))
    order = np.argsort(-d)
    n = min(n, len(order))
    keep = set(order[:n].tolist())
    keep.update(np.linspace(0, len(order) - 1, num=min(6, len(order)), dtype=int).tolist())
    return np.array(sorted(keep), dtype=int)




def pick_paper_overlay_pair_from_normalized_summary(summary_df: pd.DataFrame) -> Tuple[str, str]:
    """
    Pick a paper-style overlay pair using normalized summary:
    prefer high real PCC and low synthetic-real gap.
    """
    if summary_df.empty:
        raise ValueError('Empty normalized pair summary.')
    tmp = summary_df.copy()
    q = float(tmp['real_pcc_norm'].quantile(PAPER_OVERLAY_REAL_PCC_Q))
    cand = tmp[tmp['real_pcc_norm'] >= q].copy()
    if cand.empty:
        cand = tmp.copy()
    cand['score'] = cand['abs_gap_to_real_norm'] + 0.15 * (cand['real_pcc_norm'].max() - cand['real_pcc_norm'])
    row = cand.sort_values(['score', 'abs_gap_to_real_norm']).iloc[0]
    return str(row['cell1']), str(row['cell2'])


def plot_overlay_scatter(
    pair: tuple[str, str],
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    outpath: str,
) -> None:
    c1, c2 = pair
    xr = real_norm[c1].to_numpy(dtype=float)
    yr = real_norm[c2].to_numpy(dtype=float)
    xs = synth_norm[c1].to_numpy(dtype=float)
    ys = synth_norm[c2].to_numpy(dtype=float)

    allv = np.concatenate([xr, yr, xs, ys])
    hi = float(np.quantile(allv, OVERLAY_TRIM_Q))
    hi = max(hi, 1.0)
    lo = 0.0

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 5.9))
    ax.scatter(xr, yr, s=16, alpha=0.85, label='Real', color=MODEL2_REAL_COLOR)
    ax.scatter(xs, ys, s=16, alpha=0.42, label='Synthetic', color=MODEL2_SYNTH_COLOR)
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set_xlim(lo - 0.02, hi * 1.03)
    ax.set_ylim(lo - 0.02, hi * 1.03)
    ax.set_xlabel(f'log({_short_real_label(c1)} + 1 / synthetic1)')
    ax.set_ylabel(f'log({_short_real_label(c2)} + 1 / synthetic2)')
    ax.legend(loc='upper left')
    finalize_figure(fig, outpath)




def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(np.nan_to_num(pvals, nan=1.0))
    ranked = pvals[order]
    adj = np.full(n, np.nan, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        p = ranked[i]
        if not np.isfinite(p):
            val = 1.0
        else:
            val = min(prev, p * n / max(i + 1, 1))
        prev = val
        adj[order[i]] = val
    return np.clip(adj, 0.0, 1.0)


def compute_cluster_de_between_largest(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    cluster_labels_subset: pd.Series,
    top_n: int = DE_TOP_N,
) -> Tuple[pd.DataFrame, pd.DataFrame, Tuple[str, str]]:
    sizes = cluster_labels_subset.value_counts().sort_values(ascending=False)
    if len(sizes) < 2:
        raise ValueError('Need at least 2 clusters for exploratory DE.')
    cA, cB = str(sizes.index[0]), str(sizes.index[1])
    cells_A = cluster_labels_subset.index[cluster_labels_subset.astype(str) == cA].tolist()
    cells_B = cluster_labels_subset.index[cluster_labels_subset.astype(str) == cB].tolist()

    records = []
    for gene in real_norm.index:
        xa = real_norm.loc[gene, cells_A].to_numpy(dtype=float)
        xb = real_norm.loc[gene, cells_B].to_numpy(dtype=float)
        ya = synth_norm.loc[gene, cells_A].to_numpy(dtype=float)
        yb = synth_norm.loc[gene, cells_B].to_numpy(dtype=float)
        logfc_real = float(np.mean(xa) - np.mean(xb))
        logfc_synth = float(np.mean(ya) - np.mean(yb))
        try:
            p_real = float(ttest_ind(xa, xb, equal_var=False, nan_policy='omit').pvalue)
        except Exception:
            p_real = 1.0
        records.append({
            'gene': gene,
            'logFC_real': logfc_real,
            'logFC_synth': logfc_synth,
            'pvalue_real': p_real,
            'mean_real_A': float(np.mean(xa)),
            'mean_real_B': float(np.mean(xb)),
            'mean_synth_A': float(np.mean(ya)),
            'mean_synth_B': float(np.mean(yb)),
        })

    de_df = pd.DataFrame(records)
    de_df['padj_real'] = _bh_adjust(de_df['pvalue_real'].to_numpy(dtype=float))
    de_df['score'] = np.abs(de_df['logFC_real']) * (-np.log10(np.maximum(de_df['padj_real'], 1e-300)))
    top_df = de_df.sort_values(['score', 'padj_real'], ascending=[False, True]).head(min(top_n, len(de_df))).copy()
    return de_df, top_df, (cA, cB)


def plot_de_summary(
    de_df: pd.DataFrame,
    top_df: pd.DataFrame,
    clusters_used: Tuple[str, str],
    outpath: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    x = de_df['logFC_real'].to_numpy(dtype=float)
    y = -np.log10(np.maximum(de_df['padj_real'].to_numpy(dtype=float), 1e-300))
    ax.scatter(x, y, s=10, alpha=0.35)
    ax.set_title(f'Real differential-expression volcano (C{clusters_used[0]} vs C{clusters_used[1]})')
    ax.set_xlabel('Real logFC')
    ax.set_ylabel('-log10 adjusted p')

    ax = axes[1]
    xr = top_df['logFC_real'].to_numpy(dtype=float)
    ys = top_df['logFC_synth'].to_numpy(dtype=float)
    ax.scatter(xr, ys, s=22, alpha=0.75)
    lo = min(float(np.min(xr)), float(np.min(ys)))
    hi = max(float(np.max(xr)), float(np.max(ys)))
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    for _, row in top_df.head(min(10, len(top_df))).iterrows():
        ax.text(float(row['logFC_real']), float(row['logFC_synth']), str(row['gene'])[:10], fontsize=7)
    ax.set_title('Top DE genes: real vs synthetic logFC')
    ax.set_xlabel('Real logFC')
    ax.set_ylabel('Synthetic logFC')

    finalize_figure(fig, outpath)


def build_param_dataframe(params: List[GeneParams]) -> pd.DataFrame:
    return pd.DataFrame([{
        'gene': p.gene, 'cluster': str(p.cluster), 'model': p.model,
        'kon': p.kon, 'koff': p.koff, 'theta': p.theta, 'lam': p.lam, 'eps': p.eps,
        'kon_low': p.kon_low, 'kon_high': p.kon_high, 'sensitivity': p.sensitivity
    } for p in params])


def plot_kon_koff_theta_distributions(param_df: pd.DataFrame, outpath: str, highlight_genes: List[str] | None = None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    clusters = sorted(pd.unique(param_df['cluster']), key=lambda x: int(x))
    for ax, col, title in zip(axes, ['kon', 'koff', 'theta'], ['kon distribution', 'koff distribution', 'theta distribution']):
        for cl in clusters:
            vals = param_df.loc[param_df['cluster'] == cl, col].to_numpy(dtype=float)
            ax.hist(vals, bins=25, alpha=0.45, density=True, label=f'C{cl}')
        if highlight_genes is not None and len(highlight_genes) > 0:
            sub = param_df[param_df['gene'].isin(highlight_genes)]
            for cl in clusters:
                vals = sub.loc[sub['cluster'] == cl, col].to_numpy(dtype=float)
                if len(vals):
                    ax.vlines(vals, ymin=0, ymax=ax.get_ylim()[1] * 0.12 if ax.get_ylim()[1] > 0 else 0.1, alpha=0.35)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel('Density')
    axes[0].legend()
    finalize_figure(fig, outpath)



# ============================================================
# Added: expression-distribution line plot + PC2-loading removal
# ============================================================
FIG4B_USE_NORMALIZED = True  # Use normalized log1p-CPM directly for expression-distribution plots; do NOT apply log1p again.
FIG4B_LINE_BINS = 100
PC2_LOADING_TOP_SAVE = 300
PC2_REMOVE_SWEEP = [0, 100, 150, 200, 250, 300, 350, 500, 800, 1000, 1500, 2000, 2400]
PC2_FINAL_REMOVE_TOP_N = 150
PCA_AUTO_SELECT_REMOVE_TOP_N = True
PC2_REAL_CLUSTER_N = 3
PCA_ZOOM_Q_LOW = 0.02
PCA_ZOOM_Q_HIGH = 0.98
PCA_ZOOM_PAD_FRAC = 0.08

# dedicated PCA evaluation on a larger, stratified cell subset
N_PCA_CELLS = 180
PCA_USE_STRUCTURE_CORRECTION = False  # Off for Gaussian-only test
PCA_STRUCTURE_RANK = 8
PCA_STRUCTURE_STRENGTH = 0.35
PCA_USE_CLUSTERWISE_STRUCTURE_CORRECTION = False  # Off for Gaussian-only test
PCA_CLUSTERWISE_RANK = 4
PCA_CLUSTERWISE_STRENGTH = 0.60
PCA_CLUSTERWISE_MIN_CELLS = 18


@dataclass
class Fig4BLineCurve:
    x_log_expr: np.ndarray
    y_log_freq: np.ndarray
    raw_hist: np.ndarray
    bin_edges: np.ndarray


@dataclass
class PC2LoadingFit:
    genes_used: List[str]
    real_cols: List[str]
    synth_cols: List[str]
    pcs_real: np.ndarray
    pcs_synth: np.ndarray
    explained_variance_ratio: np.ndarray
    loading_df: pd.DataFrame
    pca_model: PCA


def _build_fig4b_line_curve(matrix: pd.DataFrame, n_bins: int = FIG4B_LINE_BINS) -> Fig4BLineCurve:
    x_vals = _fig4b_values(matrix)
    if x_vals.size == 0:
        x_vals = np.array([0.0], dtype=float)
    hi = float(np.max(x_vals)) if x_vals.size else 1.0
    hi = max(hi, 1.0)
    edges = np.linspace(0.0, hi, n_bins + 1)
    hist, edges = np.histogram(x_vals, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # v5b update: use log(frequency) instead of log(frequency + 1).
    # Zero-frequency bins are dropped because log(0) is undefined.
    mask = hist > 0
    if not np.any(mask):
        mask = np.ones_like(hist, dtype=bool)
        hist = hist.astype(float) + 1.0

    return Fig4BLineCurve(
        x_log_expr=centers[mask],
        y_log_freq=np.log(hist[mask].astype(float)),
        raw_hist=hist.astype(float),
        bin_edges=edges,
    )


def plot_fig4b_line_real_vs_synth(
    real_matrix: pd.DataFrame,
    synth_matrix: pd.DataFrame,
    outpath: str,
    title: str = 'Real vs synthetic expression distribution',
) -> None:
    real_curve = _build_fig4b_line_curve(real_matrix)
    synth_curve = _build_fig4b_line_curve(synth_matrix)

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.0))
    ax.plot(real_curve.x_log_expr, real_curve.y_log_freq, lw=1.8, label='Real', color=MODEL2_REAL_COLOR)
    ax.plot(synth_curve.x_log_expr, synth_curve.y_log_freq, lw=1.8, label='Synthetic', color=MODEL2_SYNTH_COLOR)
    ax.set_xlabel('Log(Gene Expression + 1)')
    ax.set_ylabel('Log(Frequency)')
    ax.set_title(title)
    ax.legend(loc='upper right')
    finalize_figure(fig, outpath)


def _shared_real_synth_for_pca(real_norm: pd.DataFrame, synth_norm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    common_genes = real_norm.index.intersection(synth_norm.index)
    real_cols = real_norm.columns.tolist()
    synth_cols = synth_norm.columns.tolist()
    shared_cells = [c for c in real_cols if c in synth_cols]
    if len(common_genes) == 0:
        raise ValueError('No shared genes for PCA.')
    if len(shared_cells) == 0:
        raise ValueError('No shared cells for PCA.')
    real = real_norm.loc[common_genes, shared_cells].copy()
    synth = synth_norm.loc[common_genes, shared_cells].copy()
    return real, synth, shared_cells, shared_cells


def fit_real_pca_project_synth_with_pc2(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    n_top_var_genes: int = PAPER_PCA_TOP_VAR_GENES,
    remove_top_n: int = 0,
) -> PC2LoadingFit:
    real, synth, real_cols, synth_cols = _shared_real_synth_for_pca(real_norm, synth_norm)

    gene_var = real.var(axis=1).sort_values(ascending=False)
    keep0 = gene_var.head(min(n_top_var_genes, len(gene_var))).index.tolist()
    real0 = real.loc[keep0]
    synth0 = synth.loc[keep0]

    Xr0 = real0.T.to_numpy(dtype=float)
    mu0 = Xr0.mean(axis=0, keepdims=True)
    sd0 = np.maximum(Xr0.std(axis=0, keepdims=True), 1e-8)
    Zr0 = np.clip((Xr0 - mu0) / sd0, -PCA_Z_CLIP, PCA_Z_CLIP)
    ncomp0 = min(2, Zr0.shape[0] - 1, Zr0.shape[1])
    if ncomp0 < 2:
        raise ValueError('Not enough dimensions to compute 2D PCA.')
    pca0 = PCA(n_components=2, random_state=RANDOM_STATE)
    pca0.fit(Zr0)
    loadings_pc2 = pca0.components_[1, :]
    loading_df = pd.DataFrame({
        'gene': keep0,
        'pc2_loading': loadings_pc2,
        'abs_pc2_loading': np.abs(loadings_pc2),
    }).sort_values('abs_pc2_loading', ascending=False).reset_index(drop=True)

    min_genes_left = 2
    if remove_top_n > 0:
        max_removable = max(0, len(loading_df) - min_genes_left)
        remove_n = min(remove_top_n, max_removable)
        removed = set(loading_df['gene'].head(remove_n).tolist())
        keep = [g for g in keep0 if g not in removed]
    else:
        remove_n = 0
        keep = keep0

    if len(keep) < min_genes_left:
        keep = keep0[:max(min_genes_left, len(keep0))]

    real1 = real.loc[keep]
    synth1 = synth.loc[keep]
    Xr = real1.T.to_numpy(dtype=float)
    Xs = synth1.T.to_numpy(dtype=float)
    mu = Xr.mean(axis=0, keepdims=True)
    sd = np.maximum(Xr.std(axis=0, keepdims=True), 1e-8)
    Zr = np.clip((Xr - mu) / sd, -PCA_Z_CLIP, PCA_Z_CLIP)
    Zs = np.clip((Xs - mu) / sd, -PCA_Z_CLIP, PCA_Z_CLIP)

    ncomp = min(2, Zr.shape[0] - 1, Zr.shape[1])
    if ncomp < 2:
        raise ValueError('Not enough dimensions after PC2-gene removal to compute 2D PCA.')
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs_r = pca.fit_transform(Zr)
    pcs_s = pca.transform(Zs)

    for k in range(min(2, pcs_r.shape[1])):
        corr = safe_pearson(pcs_r[:, k], pcs_s[:, k])
        if np.isfinite(corr) and corr < 0:
            pcs_s[:, k] *= -1.0

    return PC2LoadingFit(
        genes_used=keep,
        real_cols=real_cols,
        synth_cols=synth_cols,
        pcs_real=pcs_r,
        pcs_synth=pcs_s,
        explained_variance_ratio=pca.explained_variance_ratio_.copy(),
        loading_df=loading_df,
        pca_model=pca,
    )


def _nearest_centroid_distance(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - centroids[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    return np.sqrt(np.min(d2, axis=1))


def _real_kmeans_centroids(pcs_real: np.ndarray, n_clusters: int = PC2_REAL_CLUSTER_N) -> tuple[np.ndarray, np.ndarray]:
    k = min(max(1, n_clusters), pcs_real.shape[0])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(pcs_real)
    return labels, km.cluster_centers_


def run_pc2_loading_removal_sweep(
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    remove_values: List[int] = PC2_REMOVE_SWEEP,
) -> pd.DataFrame:
    rows = []
    gene_cap = min(PAPER_PCA_TOP_VAR_GENES, real_norm.shape[0], synth_norm.shape[0])
    max_valid_remove = max(0, gene_cap - 2)
    cleaned_remove_values = sorted(set(int(min(max(v, 0), max_valid_remove)) for v in remove_values))

    for n_remove in cleaned_remove_values:
        fit = fit_real_pca_project_synth_with_pc2(
            real_norm=real_norm,
            synth_norm=synth_norm,
            n_top_var_genes=PAPER_PCA_TOP_VAR_GENES,
            remove_top_n=n_remove,
        )
        labels, centroids = _real_kmeans_centroids(fit.pcs_real, PC2_REAL_CLUSTER_N)
        real_dist = _nearest_centroid_distance(fit.pcs_real, centroids)
        synth_dist = _nearest_centroid_distance(fit.pcs_synth, centroids)
        rows.append({
            'n_removed_requested': int(n_remove),
            'n_removed_effective': int(gene_cap - len(fit.genes_used)),
            'n_genes_left': int(len(fit.genes_used)),
            'real_pc1_var': float(fit.explained_variance_ratio[0]),
            'real_pc2_var': float(fit.explained_variance_ratio[1]),
            'pc1_corr_real_vs_synth': float(safe_pearson(fit.pcs_real[:, 0], fit.pcs_synth[:, 0])),
            'pc2_corr_real_vs_synth': float(safe_pearson(fit.pcs_real[:, 1], fit.pcs_synth[:, 1])),
            'mean_real_dist_to_centroid': float(np.mean(real_dist)),
            'mean_synth_dist_to_real_centroid': float(np.mean(synth_dist)),
        })
    return pd.DataFrame(rows)


def select_best_pc2_removal(sweep_df: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    scored = sweep_df.copy()
    scored['pc2_corr_score'] = _minmax01(scored['pc2_corr_real_vs_synth'])
    scored['pc1_corr_score'] = _minmax01(scored['pc1_corr_real_vs_synth'])
    scored['dist_score'] = _minmax01(-scored['mean_synth_dist_to_real_centroid'])

    base_pc1 = float(scored.iloc[0]['real_pc1_var']) if len(scored) else 1.0
    base_pc2 = float(scored.iloc[0]['real_pc2_var']) if len(scored) else 1.0
    scored['var_keep_score'] = 0.4 * np.clip(scored['real_pc1_var'] / max(base_pc1, 1e-8), 0.0, 1.0) + 0.6 * np.clip(scored['real_pc2_var'] / max(base_pc2, 1e-8), 0.0, 1.0)
    scored['remove_penalty_score'] = 1.0 - _minmax01(scored['n_removed_effective'])

    scored['selection_score'] = (
        0.40 * scored['pc2_corr_score']
        + 0.20 * scored['pc1_corr_score']
        + 0.25 * scored['dist_score']
        + 0.10 * scored['var_keep_score']
        + 0.05 * scored['remove_penalty_score']
    )
    scored = scored.sort_values(['selection_score', 'pc2_corr_real_vs_synth', 'mean_synth_dist_to_real_centroid'], ascending=[False, False, True]).reset_index(drop=True)
    best_remove = int(scored.iloc[0]['n_removed_effective'])
    return best_remove, scored


def plot_pc2_loading_top(loading_df: pd.DataFrame, outpath: str, n_show: int = 20) -> None:
    show = loading_df.head(min(n_show, len(loading_df))).copy().iloc[::-1]
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 5.8))
    ax.barh(show['gene'], show['pc2_loading'])
    ax.set_xlabel('PC2 loading')
    ax.set_ylabel('Gene')
    ax.set_title(f'Top {len(show)} PC2-loading genes')
    finalize_figure(fig, outpath)


def plot_pc2_loading_sweep(sweep_df: pd.DataFrame, outpath: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    ax = axes[0]
    ax.plot(sweep_df['n_removed_effective'], sweep_df['pc2_corr_real_vs_synth'], marker='o')
    ax.set_xlabel('Top PC2-loading genes removed')
    ax.set_ylabel('Corr(PC2 real, synthetic)')
    ax.set_title('PC2 alignment sweep')

    ax = axes[1]
    ax.plot(sweep_df['n_removed_effective'], sweep_df['mean_synth_dist_to_real_centroid'], marker='o')
    ax.set_xlabel('Top PC2-loading genes removed')
    ax.set_ylabel('Mean synthetic distance')
    ax.set_title('Synthetic to real centroid distance')

    ax = axes[2]
    ax.plot(sweep_df['n_removed_effective'], sweep_df['real_pc1_var'], marker='o', label='PC1 var')
    ax.plot(sweep_df['n_removed_effective'], sweep_df['real_pc2_var'], marker='o', label='PC2 var')
    ax.set_xlabel('Top PC2-loading genes removed')
    ax.set_ylabel('Explained variance ratio')
    ax.set_title('Real PCA variance sweep')
    ax.legend()

    finalize_figure(fig, outpath)






def _compute_pca_zoom_limits(
    fit: PC2LoadingFit,
    q_low: float = PCA_ZOOM_Q_LOW,
    q_high: float = PCA_ZOOM_Q_HIGH,
    pad_frac: float = PCA_ZOOM_PAD_FRAC,
) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = np.vstack([fit.pcs_real[:, :2], fit.pcs_synth[:, :2]]).astype(float)
    x = pts[:, 0]
    y = pts[:, 1]

    xlo, xhi = np.quantile(x, [q_low, q_high])
    ylo, yhi = np.quantile(y, [q_low, q_high])

    xspan = float(max(xhi - xlo, 1e-6))
    yspan = float(max(yhi - ylo, 1e-6))
    xpad = max(xspan * pad_frac, 0.5 if xspan < 1e-3 else 0.0)
    ypad = max(yspan * pad_frac, 0.5 if yspan < 1e-3 else 0.0)
    return (float(xlo - xpad), float(xhi + xpad)), (float(ylo - ypad), float(yhi + ypad))


def _plot_single_pca_panel(
    ax: plt.Axes,
    fit: PC2LoadingFit,
    title: str,
    add_labels: bool = False,
    n_labels: int = 12,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    ax.scatter(fit.pcs_real[:, 0], fit.pcs_real[:, 1], s=34, alpha=0.78, label='Real', color=MODEL2_REAL_COLOR)
    ax.scatter(fit.pcs_synth[:, 0], fit.pcs_synth[:, 1], s=38, alpha=0.78, marker='^', label='Synthetic', color=MODEL2_SYNTH_COLOR)

    if add_labels:
        real_label_idx = _pick_to_label(fit.pcs_real, n_labels)
        syn_label_idx = _pick_to_label(fit.pcs_synth, n_labels)
        for i in real_label_idx:
            ax.text(fit.pcs_real[i, 0], fit.pcs_real[i, 1], _short_real_label(fit.real_cols[i]), fontsize=7, alpha=0.88)
        for j in syn_label_idx:
            ax.text(fit.pcs_synth[j, 0], fit.pcs_synth[j, 1], _short_syn_label(fit.synth_cols[j]), fontsize=7, alpha=0.88)

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(title)
    ax.legend(loc='upper right')


def plot_single_pca_view(
    fit: PC2LoadingFit,
    outpath: str,
    title: str,
    add_labels: bool = False,
    n_labels: int = 12,
    zoom: bool = False,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 5.4))
    xlim = ylim = None
    if zoom:
        xlim, ylim = _compute_pca_zoom_limits(fit)
    _plot_single_pca_panel(ax, fit, title, add_labels=add_labels, n_labels=n_labels, xlim=xlim, ylim=ylim)
    finalize_figure(fig, outpath)










# ============================================================
# Added: original-global vs gene-aware Gaussian comparison
#        + 10-run stability plots
# ============================================================


def _fig4b_values(matrix: pd.DataFrame) -> np.ndarray:
    """Return x-values for expression-distribution plots.

    When FIG4B_USE_NORMALIZED=True, matrix is already normalized log1p-CPM,
    so the values are used directly to avoid double-log transformation.
    When FIG4B_USE_NORMALIZED=False, matrix is raw counts and one log1p is applied.
    """
    vals = matrix.to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    vals = np.clip(vals, a_min=0.0, a_max=None)
    if FIG4B_USE_NORMALIZED:
        return vals
    return np.log1p(vals)

def _fig4b_hist_with_edges(matrix: pd.DataFrame, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = _fig4b_values(matrix)
    hist, _ = np.histogram(vals, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist.astype(float)


def plot_fig4b_10run_distribution(
    real_matrix: pd.DataFrame,
    synth_matrices: List[pd.DataFrame],
    outpath: str,
    title: str,
    run_label: str = "Synthetic runs",
    mean_label: str = "Synthetic mean",
    min_support_frac: float = 0.50,
) -> None:
    """10-run expression-distribution plot.

    x-axis: log(gene expression + 1)
    y-axis: log(frequency)

    Important plotting rule:
    - The synthetic mean is computed from raw histogram frequencies first, then log-transformed.
    - The synthetic mean is only drawn in bins supported by at least min_support_frac of runs.
      This prevents the high-expression tail from showing a misleading "extra" mean curve
      caused by only 1-2 runs having non-zero counts in rare tail bins.
    """
    if len(synth_matrices) == 0:
        return

    # Use the same x-values as plotted. If normalized mode is on, these are
    # already log1p-CPM values and are NOT log-transformed again.
    all_vals = [_fig4b_values(real_matrix)]
    all_vals.extend([_fig4b_values(m) for m in synth_matrices])
    max_x = 1.0
    for vals in all_vals:
        vals = vals[np.isfinite(vals)]
        if vals.size:
            max_x = max(max_x, float(np.max(vals)))
    edges = np.linspace(0.0, max_x, FIG4B_LINE_BINS + 1)

    centers, real_hist = _fig4b_hist_with_edges(real_matrix, edges)
    synth_hists = []
    for mat in synth_matrices:
        _, h = _fig4b_hist_with_edges(mat, edges)
        synth_hists.append(h)

    synth_hists_arr = np.vstack(synth_hists).astype(float)

    # Mean must be calculated on raw frequencies, not on logged frequencies.
    mean_hist = synth_hists_arr.mean(axis=0)

    # Only draw the mean curve where enough runs have support.
    min_support_n = max(1, int(np.ceil(float(min_support_frac) * len(synth_matrices))))
    support_n = np.sum(synth_hists_arr > 0, axis=0)

    fig, ax = plt.subplots(1, 1, figsize=(7.8, 5.3))

    first = True
    for h in synth_hists_arr:
        mask = h > 0
        ax.plot(
            centers[mask],
            np.log(h[mask]),
            lw=MODEL2_SYNTH_RUN_LINEWIDTH,
            alpha=MODEL2_SYNTH_RUN_ALPHA,
            label=run_label if first else None,
            color=MODEL2_SYNTH_LIGHT,
        )
        first = False

    mask_mean = (mean_hist > 0) & (support_n >= min_support_n)
    ax.plot(
        centers[mask_mean],
        np.log(mean_hist[mask_mean]),
        lw=MODEL2_MEAN_LINEWIDTH,
        label=mean_label,
        color=MODEL2_SYNTH_MEAN_COLOR,
    )

    mask_real = real_hist > 0
    ax.plot(
        centers[mask_real],
        np.log(real_hist[mask_real]),
        lw=MODEL2_REAL_LINEWIDTH,
        label="Real",
        color=MODEL2_REAL_COLOR,
    )

    ax.set_xlabel("Log(Gene Expression + 1)")
    ax.set_ylabel("Log(Frequency)")
    ax.set_title(title)
    # Keep legend order consistent across Model 1/2/3.
    handles, labels = ax.get_legend_handles_labels()
    order = []
    for wanted in [run_label, mean_label, "Real"]:
        if wanted in labels:
            order.append(labels.index(wanted))
    if order:
        ax.legend([handles[i] for i in order], [labels[i] for i in order])
    else:
        ax.legend()

    # Save the actual histogram support used in the plot for checking/debugging.
    support_df = pd.DataFrame({
        "bin_center_log_expr": centers,
        "real_hist": real_hist,
        "synthetic_mean_hist": mean_hist,
        "synthetic_support_n": support_n,
        "mean_curve_drawn": mask_mean,
    })
    support_csv = outpath.replace(".png", "_hist_support.csv")
    support_df.to_csv(support_csv, index=False)

    finalize_figure(fig, outpath)


def plot_10run_pair_scatter_normalized(
    pair: Tuple[str, str],
    real_norm: pd.DataFrame,
    synth_norm_runs: List[pd.DataFrame],
    outpath: str,
    method_label: str = "Gene-aware Gaussian",
) -> None:
    """Plot real scatter, one synthetic run scatter, and overlay for 10 runs."""
    c1, c2 = pair
    common_genes = real_norm.index
    for mat in synth_norm_runs:
        common_genes = common_genes.intersection(mat.index)
    if c1 not in real_norm.columns or c2 not in real_norm.columns:
        return

    n_runs = len(synth_norm_runs)
    if n_runs == 0:
        return

    fig, axes = plt.subplots(n_runs, 3, figsize=(10.8, max(2.1 * n_runs, 4.5)))
    if n_runs == 1:
        axes = np.asarray([axes])

    xr = real_norm.loc[common_genes, c1].to_numpy(dtype=float)
    yr = real_norm.loc[common_genes, c2].to_numpy(dtype=float)
    real_pcc = safe_pearson(xr, yr)
    lim_hi = float(np.nanquantile(np.concatenate([xr, yr]), OVERLAY_TRIM_Q))
    lim_hi = max(lim_hi, 1.0)

    for i, synth_norm in enumerate(synth_norm_runs, start=1):
        xs = synth_norm.loc[common_genes, c1].to_numpy(dtype=float)
        ys = synth_norm.loc[common_genes, c2].to_numpy(dtype=float)
        synth_pcc = safe_pearson(xs, ys)
        run_lim = float(np.nanquantile(np.concatenate([xr, yr, xs, ys]), OVERLAY_TRIM_Q))
        run_lim = max(run_lim, lim_hi, 1.0)

        ax = axes[i - 1, 0]
        ax.scatter(xr, yr, s=5, alpha=0.45, color=MODEL2_REAL_COLOR)
        ax.plot([0, run_lim], [0, run_lim], ls="--", lw=0.8)
        ax.set_title(f"Real\nPCC={real_pcc:.4f}", fontsize=8)
        ax.set_xlabel(c1, fontsize=7)
        ax.set_ylabel(c2, fontsize=7)
        ax.set_xlim(-0.05, run_lim)
        ax.set_ylim(-0.05, run_lim)
        ax.tick_params(labelsize=7)

        ax = axes[i - 1, 1]
        ax.scatter(xs, ys, s=5, alpha=0.45, color=MODEL2_SYNTH_COLOR)
        ax.plot([0, run_lim], [0, run_lim], ls="--", lw=0.8)
        ax.set_title(f"Run {i}\nPCC={synth_pcc:.4f}", fontsize=8)
        ax.set_xlabel(c1, fontsize=7)
        ax.set_ylabel(c2, fontsize=7)
        ax.set_xlim(-0.05, run_lim)
        ax.set_ylim(-0.05, run_lim)
        ax.tick_params(labelsize=7)

        ax = axes[i - 1, 2]
        ax.scatter(xr, yr, s=5, alpha=0.35, label="Real", color=MODEL2_REAL_COLOR)
        ax.scatter(xs, ys, s=5, alpha=0.35, label=f"Run {i}", color=MODEL2_SYNTH_COLOR)
        ax.plot([0, run_lim], [0, run_lim], ls="--", lw=0.8)
        ax.set_title(f"Overlay\nRun {i}", fontsize=8)
        ax.set_xlabel(c1, fontsize=7)
        ax.set_ylabel(c2, fontsize=7)
        ax.set_xlim(-0.05, run_lim)
        ax.set_ylim(-0.05, run_lim)
        ax.tick_params(labelsize=7)
        if i == 1:
            ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(f"{method_label}: 10-run pairwise scatter stability", y=1.002, fontsize=12)
    finalize_figure(fig, outpath)


def _extract_metric_from_summary(summary_df: pd.DataFrame, metric: str, col: str = "Improved") -> float:
    sub = summary_df[summary_df["Metric"] == metric]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0][col])


def summarize_one_run_metrics(
    run_id: int,
    method: str,
    real_eval: pd.DataFrame,
    synth_raw: pd.DataFrame,
    real_norm: pd.DataFrame,
    synth_norm: pd.DataFrame,
    eval_pairs: List[Tuple[str, str]],
) -> Dict[str, float | str | int]:
    pair_quality = compute_pair_quality_metrics_raw(eval_pairs, real_eval, synth_raw)
    pair_summary = summarize_pair_quality_metrics(pair_quality)
    gene_summary = compute_gene_level_summary(real_norm, synth_norm, method)
    gene_fano_summary = summarize_gene_fano_match(real_eval, synth_raw)

    row: Dict[str, float | str | int] = {
        "run": int(run_id),
        "method": str(method),
        "real_noise": _extract_metric_from_summary(pair_summary, "Noise Level", "Real"),
        "synth_noise": _extract_metric_from_summary(pair_summary, "Noise Level", "Improved"),
        "noise_similarity": _extract_metric_from_summary(pair_summary, "Noise Level", "Improved Similarity"),
        "real_pcc": _extract_metric_from_summary(pair_summary, "PCC", "Real"),
        "synth_pcc": _extract_metric_from_summary(pair_summary, "PCC", "Improved"),
        "pcc_similarity": _extract_metric_from_summary(pair_summary, "PCC", "Improved Similarity"),
        "real_entropy": _extract_metric_from_summary(pair_summary, "Shannon entropy", "Real"),
        "synth_entropy": _extract_metric_from_summary(pair_summary, "Shannon entropy", "Improved"),
        "entropy_similarity": _extract_metric_from_summary(pair_summary, "Shannon entropy", "Improved Similarity"),
        "real_fano": _extract_metric_from_summary(pair_summary, "Fano factor", "Real"),
        "synth_fano": _extract_metric_from_summary(pair_summary, "Fano factor", "Improved"),
        "fano_similarity": _extract_metric_from_summary(pair_summary, "Fano factor", "Improved Similarity"),
    }
    for c in gene_summary.columns:
        if c != "model":
            row[f"gene_{c}"] = float(gene_summary.iloc[0][c])
    for c in gene_fano_summary.columns:
        row[f"gene_fano_{c}"] = float(gene_fano_summary.iloc[0][c])
    return row


def run_10run_gaussian_stability(
    improved_params: List[GeneParams],
    eval_cells: List[str],
    cell_to_cluster: Dict[str, str],
    cell_to_z: Dict[str, np.ndarray],
    cell_to_sf: Dict[str, float],
    real_eval: pd.DataFrame,
    eval_pairs: List[Tuple[str, str]],
    representative_pair: Tuple[str, str],
    best_params: Dict[str, float],
) -> tuple[pd.DataFrame, Dict[str, List[pd.DataFrame]]]:
    """Run 10 independent SSA+Gaussian simulations for stability testing."""
    print(f"\n===== 10-run Gaussian stability test ({N_GAUSSIAN_RUNS} runs) =====")
    method_to_runs_raw: Dict[str, List[pd.DataFrame]] = {
        "global_gaussian": [],
        "gene_aware_gaussian": [],
    }
    method_to_runs_norm: Dict[str, List[pd.DataFrame]] = {
        "global_gaussian": [],
        "gene_aware_gaussian": [],
    }
    metric_rows: List[Dict[str, float | str | int]] = []
    event_dfs = []

    real_norm = log1p_cpm(real_eval)

    for run_id in range(1, N_GAUSSIAN_RUNS + 1):
        print(f"\n--- Gaussian stability run {run_id}/{N_GAUSSIAN_RUNS} ---")
        synth_run, event_df = simulate_cells_ssa(
            improved_params,
            cells=eval_cells,
            cell_to_cluster=cell_to_cluster,
            cell_to_z=cell_to_z,
            cell_to_sf=cell_to_sf,
            prefix=f"gaussrun{run_id}",
            reps_per_real=N_SYNTH_REPS_PER_REAL,
            seed=RANDOM_STATE + 3000 + 101 * run_id,
        )
        event_df["run"] = run_id
        event_dfs.append(event_df)
        aligned = align_synth_to_real_cells(synth_run)

        global_raw = apply_gene_aware_gaussian_extrinsic_noise(
            aligned,
            real_eval,
            sigma_global=ORIGINAL_GAUSSIAN_SIGMA,
            mu_global=ORIGINAL_GAUSSIAN_MU,
            shrinkage=0.0,
            gene_aware=False,
            mean_normalize=GAUSSIAN_MEAN_NORMALIZE,
            seed=RANDOM_STATE + 4000 + run_id,
        )
        gene_raw = apply_gene_aware_gaussian_extrinsic_noise(
            aligned,
            real_eval,
            sigma_global=float(best_params["sigma"]),
            mu_global=ORIGINAL_GAUSSIAN_MU,
            shrinkage=float(best_params["shrinkage"]),
            gene_aware=True,
            mean_normalize=GAUSSIAN_MEAN_NORMALIZE,
            seed=RANDOM_STATE + 5000 + run_id,
        )

        global_norm = log1p_cpm(global_raw)
        gene_norm = log1p_cpm(gene_raw)

        method_to_runs_raw["global_gaussian"].append(global_raw)
        method_to_runs_raw["gene_aware_gaussian"].append(gene_raw)
        method_to_runs_norm["global_gaussian"].append(global_norm)
        method_to_runs_norm["gene_aware_gaussian"].append(gene_norm)

        metric_rows.append(summarize_one_run_metrics(run_id, "global_gaussian", real_eval, global_raw, real_norm, global_norm, eval_pairs))
        metric_rows.append(summarize_one_run_metrics(run_id, "gene_aware_gaussian", real_eval, gene_raw, real_norm, gene_norm, eval_pairs))

        if SAVE_10RUN_MATRICES:
            global_raw.to_csv(os.path.join(OUTDIR, f"tenrun_global_gaussian_run{run_id:02d}_raw.csv"))
            gene_raw.to_csv(os.path.join(OUTDIR, f"tenrun_gene_aware_gaussian_run{run_id:02d}_raw.csv"))

    tenrun_metrics = pd.DataFrame(metric_rows)
    tenrun_metrics.to_csv(os.path.join(OUTDIR, "tenrun_global_vs_geneaware_metrics.csv"), index=False)
    pd.concat(event_dfs, ignore_index=True).to_csv(os.path.join(OUTDIR, "tenrun_ssa_event_summary.csv"), index=False)

    summary = (
        tenrun_metrics
        .select_dtypes(include=[np.number])
        .join(tenrun_metrics[["method"]])
        .groupby("method")
        .agg(["mean", "std"])
    )
    summary.to_csv(os.path.join(OUTDIR, "tenrun_global_vs_geneaware_summary_by_method.csv"))

    plot_fig4b_10run_distribution(
        real_norm,
        method_to_runs_norm["gene_aware_gaussian"],
        os.path.join(OUTDIR, "expression_distribution_10run_gene_aware_gaussian.png"),
        title="Model 2: 10-run expression distribution (gene-aware Gaussian)",
        run_label="Synthetic runs",
        mean_label="Synthetic mean",
    )
    plot_fig4b_10run_distribution(
        real_norm,
        method_to_runs_norm["global_gaussian"],
        os.path.join(OUTDIR, "expression_distribution_10run_global_gaussian.png"),
        title="Model 2: 10-run expression distribution (global Gaussian)",
        run_label="Synthetic runs",
        mean_label="Synthetic mean",
    )

    plot_10run_pair_scatter_normalized(
        representative_pair,
        real_norm,
        method_to_runs_norm["gene_aware_gaussian"],
        os.path.join(OUTDIR, "scatter_10run_gene_aware_gaussian_normalized.png"),
        method_label="Gene-aware Gaussian",
    )
    plot_10run_pair_scatter_normalized(
        representative_pair,
        real_norm,
        method_to_runs_norm["global_gaussian"],
        os.path.join(OUTDIR, "scatter_10run_global_gaussian_normalized.png"),
        method_label="Original global Gaussian",
    )

    return tenrun_metrics, method_to_runs_raw



def run_10run_model2_no_gaussian_stability(
    improved_params: List[GeneParams],
    eval_cells: List[str],
    cell_to_cluster: Dict[str, str],
    cell_to_z: Dict[str, np.ndarray],
    cell_to_sf: Dict[str, float],
    real_eval: pd.DataFrame,
    eval_pairs: List[Tuple[str, str]],
    representative_pair: Tuple[str, str],
) -> tuple[pd.DataFrame, Dict[str, List[pd.DataFrame]]]:
    """Run 10 independent improved-TR/SSA simulations without Gaussian noise.

    This is the Model2 comparison branch:
        improved TR parameterization + full SSA only

    No global Gaussian, gene-aware Gaussian, binned Gaussian, Fano matching,
    low-rank correction, or post-SSA extrinsic layer is applied.
    """
    print(f"\n===== 10-run Model2 stability test: improved TR only, no Gaussian ({N_MODEL2_RUNS} runs) =====")

    method_name = "model2_no_gaussian_improved_tr"
    method_to_runs_raw: Dict[str, List[pd.DataFrame]] = {method_name: []}
    method_to_runs_norm: Dict[str, List[pd.DataFrame]] = {method_name: []}
    metric_rows: List[Dict[str, float | str | int]] = []
    event_dfs = []

    real_norm = log1p_cpm(real_eval)

    for run_id in range(1, N_MODEL2_RUNS + 1):
        print(f"\n--- Model2 no-Gaussian stability run {run_id}/{N_MODEL2_RUNS} ---")
        synth_run, event_df = simulate_cells_ssa(
            improved_params,
            cells=eval_cells,
            cell_to_cluster=cell_to_cluster,
            cell_to_z=cell_to_z,
            cell_to_sf=cell_to_sf,
            prefix=f"model2run{run_id}",
            reps_per_real=N_SYNTH_REPS_PER_REAL,
            seed=RANDOM_STATE + 3000 + 101 * run_id,
        )
        event_df["run"] = run_id
        event_dfs.append(event_df)

        # Important: direct SSA output only.  No Gaussian multiplication here.
        aligned_raw = align_synth_to_real_cells(synth_run)
        aligned_norm = log1p_cpm(aligned_raw)

        method_to_runs_raw[method_name].append(aligned_raw)
        method_to_runs_norm[method_name].append(aligned_norm)

        metric_rows.append(
            summarize_one_run_metrics(
                run_id,
                method_name,
                real_eval,
                aligned_raw,
                real_norm,
                aligned_norm,
                eval_pairs,
            )
        )

        if SAVE_10RUN_MATRICES:
            aligned_raw.to_csv(os.path.join(OUTDIR, f"tenrun_model2_no_gaussian_run{run_id:02d}_raw.csv"))
            aligned_norm.to_csv(os.path.join(OUTDIR, f"tenrun_model2_no_gaussian_run{run_id:02d}_normalized.csv"))

    tenrun_metrics = pd.DataFrame(metric_rows)
    tenrun_metrics.to_csv(os.path.join(OUTDIR, "tenrun_model2_no_gaussian_metrics.csv"), index=False)
    if event_dfs:
        pd.concat(event_dfs, ignore_index=True).to_csv(
            os.path.join(OUTDIR, "tenrun_model2_no_gaussian_ssa_event_summary.csv"),
            index=False,
        )

    summary = (
        tenrun_metrics
        .select_dtypes(include=[np.number])
        .join(tenrun_metrics[["method"]])
        .groupby("method")
        .agg(["mean", "std"])
    )
    summary.to_csv(os.path.join(OUTDIR, "tenrun_model2_no_gaussian_summary_by_method.csv"))

    plot_fig4b_10run_distribution(
        real_norm,
        method_to_runs_norm[method_name],
        os.path.join(OUTDIR, "expression_distribution_10run_model2_no_gaussian.png"),
        title="Model 2: 10-run expression distribution",
        run_label="Synthetic runs",
        mean_label="Synthetic mean",
    )

    plot_10run_pair_scatter_normalized(
        representative_pair,
        real_norm,
        method_to_runs_norm[method_name],
        os.path.join(OUTDIR, "scatter_10run_model2_no_gaussian_normalized.png"),
        method_label="Model 2",
    )

    return tenrun_metrics, method_to_runs_raw


def compute_pca_fit_metrics(fit: PC2LoadingFit, method: str) -> Dict[str, float | str | int]:
    labels, centroids = _real_kmeans_centroids(fit.pcs_real, PC2_REAL_CLUSTER_N)
    real_dist = _nearest_centroid_distance(fit.pcs_real, centroids)
    synth_dist = _nearest_centroid_distance(fit.pcs_synth, centroids)
    return {
        "method": method,
        "n_genes": int(len(fit.genes_used)),
        "n_cells": int(fit.pcs_real.shape[0]),
        "real_pc1_var": float(fit.explained_variance_ratio[0]),
        "real_pc2_var": float(fit.explained_variance_ratio[1]),
        "pc1_corr_real_vs_synth": float(safe_pearson(fit.pcs_real[:, 0], fit.pcs_synth[:, 0])),
        "pc2_corr_real_vs_synth": float(safe_pearson(fit.pcs_real[:, 1], fit.pcs_synth[:, 1])),
        "mean_real_dist_to_real_centroid": float(np.mean(real_dist)),
        "mean_synth_dist_to_real_centroid": float(np.mean(synth_dist)),
        "real_pc1_sd": float(np.std(fit.pcs_real[:, 0])),
        "synth_pc1_sd": float(np.std(fit.pcs_synth[:, 0])),
        "real_pc2_sd": float(np.std(fit.pcs_real[:, 1])),
        "synth_pc2_sd": float(np.std(fit.pcs_synth[:, 1])),
        "pc1_spread_ratio": float(np.std(fit.pcs_synth[:, 0]) / max(np.std(fit.pcs_real[:, 0]), 1e-8)),
        "pc2_spread_ratio": float(np.std(fit.pcs_synth[:, 1]) / max(np.std(fit.pcs_real[:, 1]), 1e-8)),
    }


def plot_pca_global_vs_geneaware(
    fit_global: PC2LoadingFit,
    fit_gene: PC2LoadingFit,
    outpath: str,
    zoom: bool = False,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    xlim = ylim = None
    if zoom:
        pts = np.vstack([
            fit_global.pcs_real[:, :2],
            fit_global.pcs_synth[:, :2],
            fit_gene.pcs_synth[:, :2],
        ])
        x = pts[:, 0]
        y = pts[:, 1]
        xlo, xhi = np.quantile(x, [PCA_ZOOM_Q_LOW, PCA_ZOOM_Q_HIGH])
        ylo, yhi = np.quantile(y, [PCA_ZOOM_Q_LOW, PCA_ZOOM_Q_HIGH])
        xpad = max((xhi - xlo) * PCA_ZOOM_PAD_FRAC, 0.5)
        ypad = max((yhi - ylo) * PCA_ZOOM_PAD_FRAC, 0.5)
        xlim = (float(xlo - xpad), float(xhi + xpad))
        ylim = (float(ylo - ypad), float(yhi + ypad))

    _plot_single_pca_panel(
        axes[0],
        fit_global,
        "Original global Gaussian",
        add_labels=False,
        n_labels=PCA_LABEL_TOP_OUTLIERS,
        xlim=xlim,
        ylim=ylim,
    )
    _plot_single_pca_panel(
        axes[1],
        fit_gene,
        "Gene-aware Gaussian",
        add_labels=False,
        n_labels=PCA_LABEL_TOP_OUTLIERS,
        xlim=xlim,
        ylim=ylim,
    )
    finalize_figure(fig, outpath)


def plot_pca_sweep_comparison(
    sweep_global: pd.DataFrame,
    sweep_gene: pd.DataFrame,
    outpath: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for label, df in [("Global Gaussian", sweep_global), ("Gene-aware Gaussian", sweep_gene)]:
        axes[0].plot(df["n_removed_effective"], df["pc2_corr_real_vs_synth"], marker="o", label=label)
        axes[1].plot(df["n_removed_effective"], df["mean_synth_dist_to_real_centroid"], marker="o", label=label)
        axes[2].plot(df["n_removed_effective"], df["pc1_corr_real_vs_synth"], marker="o", label=f"{label} PC1")
        axes[2].plot(df["n_removed_effective"], df["pc2_corr_real_vs_synth"], marker="s", label=f"{label} PC2")

    axes[0].set_xlabel("Top PC2-loading genes removed")
    axes[0].set_ylabel("Corr(PC2 real, synthetic)")
    axes[0].set_title("PC2 alignment")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Top PC2-loading genes removed")
    axes[1].set_ylabel("Mean synthetic distance")
    axes[1].set_title("Distance to real centroids")
    axes[1].legend(fontsize=8)

    axes[2].set_xlabel("Top PC2-loading genes removed")
    axes[2].set_ylabel("PC correlation")
    axes[2].set_title("PC1/PC2 correlation")
    axes[2].legend(fontsize=7)

    finalize_figure(fig, outpath)



def main() -> None:
    ensure_outdir(OUTDIR)

    print("\n===== Model 2: improved TR model only, no Gaussian extrinsic noise =====")
    print(f"Output directory: {OUTDIR}")

    print("\n===== Loading annotation =====")
    ann = load_annotation(ANN_PATH)
    print("Annotation shape:", ann.shape)
    print("Annotation columns:", ann.columns.tolist())

    selected_barcodes = choose_cells(ann, seed=RANDOM_STATE)
    counts = load_selected_counts(MTX_PATH, selected_barcodes)
    ann_sub = ann[ann["Index"].isin(counts.columns)].copy()

    print("\n===== Library-size filter =====")
    before = counts.shape[1]
    counts = library_size_filter(counts)
    after = counts.shape[1]
    print(f"Cells before: {before}")
    print(f"Cells after : {after}")

    if counts.shape[1] > N_CELLS_AFTER_FILTER:
        rng = np.random.default_rng(RANDOM_STATE)
        keep_cells = rng.choice(counts.columns.to_numpy(), size=N_CELLS_AFTER_FILTER, replace=False)
        counts = counts.loc[:, keep_cells]
        print(f"Downsampled to {N_CELLS_AFTER_FILTER} cells for fitting.")

    ann_sub = ann_sub[ann_sub["Index"].isin(counts.columns)].copy()
    ann_sub["library_size"] = counts.sum(axis=0).reindex(ann_sub["Index"]).to_numpy(dtype=float)

    print("\n===== Gene basic filter =====")
    counts = basic_gene_filter(counts)
    print("Counts after filtering:", counts.shape)

    print("\n===== Demo gene selection =====")
    demo_genes = select_demo_genes(counts, n_genes=min(N_DEMO_GENES, counts.shape[0]))
    counts = counts.loc[demo_genes]
    print(f"Selected demo genes: {len(demo_genes)}")

    print("\n===== Clustering + latent state =====")
    cluster_labels, latent_state, _pca_model, cluster_info = cluster_cells_and_latent_state(
        counts,
        ann_sub,
        n_clusters=N_CLUSTERS,
        seed=RANDOM_STATE,
    )
    cluster_sizes = cluster_labels.value_counts().sort_index().to_dict()
    print("Cluster sizes:", {str(k): int(v) for k, v in cluster_sizes.items()})
    plot_cluster_size_comparison(cluster_info, os.path.join(OUTDIR, "cluster_size_comparison.png"))

    sf = real_size_factors(counts)

    cluster_to_cells: Dict[str, List[str]] = {}
    cluster_to_z: Dict[str, np.ndarray] = {}
    cluster_to_sf: Dict[str, np.ndarray] = {}
    cluster_to_real_stats: Dict[str, pd.DataFrame] = {}
    for cl in sorted(cluster_labels.unique()):
        idx = cluster_labels.index[cluster_labels == cl]
        cname = str(cl)
        cluster_to_cells[cname] = idx.tolist()
        cluster_to_z[cname] = latent_state.loc[idx].to_numpy(dtype=float)
        cluster_to_sf[cname] = sf.loc[idx].to_numpy(dtype=float) if USE_REAL_SIZE_FACTORS else np.ones(len(idx), dtype=float)
        cluster_to_real_stats[cname] = gene_stats_from_matrix(counts.loc[:, idx])

    print("\n===== Fitting improved TR parameters only =====")
    improved_kim: List[GeneParams] = []
    for cname in sorted(cluster_to_cells.keys()):
        improved_kim.extend(
            estimate_state_kon_koff_theta(
                cluster_to_real_stats[cname],
                cluster_name=cname,
                mode="kim_theta",
            )
        )
    improved_kim = recalibrate_state_lambda(improved_kim, cluster_to_z, cluster_to_sf, cluster_to_real_stats)

    print("\n===== Picking evaluation pairs =====")
    eval_pairs = pick_eval_pairs(ann_sub, cluster_labels, n_pairs=EVAL_N_PAIRS)
    print(f"Number of evaluation pairs: {len(eval_pairs)}")
    eval_cells = sorted({c for pair in eval_pairs for c in pair})
    print(f"Unique evaluation cells: {len(eval_cells)}")

    cell_to_cluster = {cell: str(cluster_labels.loc[cell]) for cell in eval_cells}
    cell_to_z = {cell: latent_state.loc[cell].to_numpy(dtype=float) for cell in eval_cells}
    cell_to_sf = {cell: float(sf.loc[cell]) for cell in eval_cells}

    print("\n===== Full SSA generation: Model2 improved TR only, no Gaussian =====")
    synth_improved, improved_event_df = simulate_cells_ssa(
        improved_kim,
        cells=eval_cells,
        cell_to_cluster=cell_to_cluster,
        cell_to_z=cell_to_z,
        cell_to_sf=cell_to_sf,
        prefix="model2",
        reps_per_real=N_SYNTH_REPS_PER_REAL,
        seed=RANDOM_STATE + 202,
    )
    improved_event_df.to_csv(os.path.join(OUTDIR, "ssa_event_summary_model2_no_gaussian.csv"), index=False)

    real_eval = counts.loc[:, eval_cells].copy()

    # Model2 core output:
    # direct improved TR/SSA matrix, without any Gaussian extrinsic-noise layer.
    improved_raw_aligned = align_synth_to_real_cells(synth_improved)
    improved_raw_aligned.to_csv(os.path.join(OUTDIR, "synthetic_model2_no_gaussian_eval_raw.csv"))

    print("\n===== Raw-log1p comparison layer =====")
    improved_pair_summary_raw = summarize_pairs_rawlog1p(eval_pairs, real_eval, improved_raw_aligned)
    improved_pair_summary_raw.to_csv(os.path.join(OUTDIR, "pair_summary_model2_no_gaussian_rawlog1p.csv"), index=False)
    plot_pair_summary_rawlog1p(
        improved_pair_summary_raw,
        os.path.join(OUTDIR, "pair_summary_model2_no_gaussian_rawlog1p.png"),
        "Model2",
    )

    representative_pair = pick_representative_pair_from_raw_summary(improved_pair_summary_raw)
    print("Representative pair:", representative_pair)
    plot_representative_pair_scatter_rawlog1p(
        representative_pair,
        real_eval.loc[:, list(representative_pair)],
        improved_raw_aligned.loc[:, list(representative_pair)],
        os.path.join(OUTDIR, "representative_pair_scatter_model2_no_gaussian_rawlog1p.png"),
        model_label="Model2",
    )

    print(f"\n===== Pair quality metrics ({EVAL_N_PAIRS}-pair average + representative pair) =====")
    pair_quality_raw = compute_pair_quality_metrics_raw(eval_pairs, real_eval, improved_raw_aligned)
    pair_quality_raw.to_csv(os.path.join(OUTDIR, "pair_quality_model2_no_gaussian_raw.csv"), index=False)
    pair_quality_summary = summarize_pair_quality_metrics(pair_quality_raw)
    pair_quality_summary.to_csv(os.path.join(OUTDIR, "pair_quality_summary_model2_no_gaussian_raw.csv"), index=False)

    rep_quality = pair_quality_raw[
        (pair_quality_raw["cell1"] == representative_pair[0]) &
        (pair_quality_raw["cell2"] == representative_pair[1])
    ]
    if rep_quality.empty:
        rep_quality = pair_quality_raw.iloc[[0]].copy()
    rep_quality_table = make_single_pair_metric_table(rep_quality.iloc[0])
    rep_quality_table.to_csv(os.path.join(OUTDIR, "representative_pair_quality_model2_no_gaussian_raw.csv"), index=False)

    print("\n===== Normalized comparison layer =====")
    real_norm = log1p_cpm(real_eval)
    improved_norm = log1p_cpm(improved_raw_aligned)
    improved_pair_summary_norm = summarize_pairs_normalized(eval_pairs, real_norm, improved_norm)
    improved_pair_summary_norm.to_csv(os.path.join(OUTDIR, "pair_summary_model2_no_gaussian_normalized.csv"), index=False)
    plot_pair_summary_normalized(
        improved_pair_summary_norm,
        os.path.join(OUTDIR, "pair_summary_model2_no_gaussian_normalized.png"),
        "Model2",
    )

    paper_overlay_pair = pick_paper_overlay_pair_from_normalized_summary(improved_pair_summary_norm)
    print("Paper-style overlay pair:", paper_overlay_pair)

    plot_representative_pair_scatter_normalized(
        representative_pair,
        real_norm.loc[:, list(representative_pair)],
        improved_norm.loc[:, list(representative_pair)],
        os.path.join(OUTDIR, "representative_pair_scatter_model2_no_gaussian_normalized.png"),
        model_label="Model2",
    )

    plot_gene_level_scatter_normalized(
        real_norm,
        improved_norm,
        os.path.join(OUTDIR, "gene_scatter_model2_no_gaussian_normalized.png"),
        "Model2",
    )

    summary_df = compute_gene_level_summary(real_norm, improved_norm, "model2_no_gaussian")
    summary_df.to_csv(os.path.join(OUTDIR, "gene_level_summary_model2_no_gaussian_normalized.csv"), index=False)

    summarize_gene_fano_match(real_eval, improved_raw_aligned).to_csv(
        os.path.join(OUTDIR, "gene_fano_summary_model2_no_gaussian.csv"),
        index=False,
    )

    plot_overlay_scatter(
        pair=paper_overlay_pair,
        real_norm=real_norm,
        synth_norm=improved_norm,
        outpath=os.path.join(OUTDIR, "overlay_scatter_real_vs_model2_no_gaussian.png"),
    )

    print("\n===== Expression-distribution line plot =====")
    fig4b_real = real_norm if FIG4B_USE_NORMALIZED else real_eval
    fig4b_synth = improved_norm if FIG4B_USE_NORMALIZED else improved_raw_aligned
    plot_fig4b_line_real_vs_synth(
        real_matrix=fig4b_real,
        synth_matrix=fig4b_synth,
        outpath=os.path.join(OUTDIR, "expression_distribution_real_vs_model2_no_gaussian.png"),
        title="Model 2: expression distribution",
    )

    if RUN_10_MODEL2_REPEATS:
        tenrun_metrics, _tenrun_raw = run_10run_model2_no_gaussian_stability(
            improved_params=improved_kim,
            eval_cells=eval_cells,
            cell_to_cluster=cell_to_cluster,
            cell_to_z=cell_to_z,
            cell_to_sf=cell_to_sf,
            real_eval=real_eval,
            eval_pairs=eval_pairs,
            representative_pair=representative_pair,
        )

    print("\n===== Dedicated PCA subset: Model2 no Gaussian =====")
    pca_cells = pick_stratified_cells_by_cluster(cluster_labels, n_cells=min(N_PCA_CELLS, len(cluster_labels)))
    print(f"PCA cells selected: {len(pca_cells)}")
    pca_cell_to_cluster = {cell: str(cluster_labels.loc[cell]) for cell in pca_cells}
    pca_cell_to_z = {cell: latent_state.loc[cell].to_numpy(dtype=float) for cell in pca_cells}
    pca_cell_to_sf = {cell: float(sf.loc[cell]) for cell in pca_cells}

    synth_pca, pca_event_df = simulate_cells_ssa(
        improved_kim,
        cells=pca_cells,
        cell_to_cluster=pca_cell_to_cluster,
        cell_to_z=pca_cell_to_z,
        cell_to_sf=pca_cell_to_sf,
        prefix="pca_model2",
        reps_per_real=N_SYNTH_REPS_PER_REAL,
        seed=RANDOM_STATE + 1202,
    )
    pca_event_df.to_csv(os.path.join(OUTDIR, "ssa_event_summary_pca_subset_model2_no_gaussian.csv"), index=False)

    real_pca_raw = counts.loc[:, pca_cells].copy()
    synth_pca_raw_aligned = align_synth_to_real_cells(synth_pca)

    real_pca_norm = log1p_cpm(real_pca_raw)
    synth_pca_norm = log1p_cpm(synth_pca_raw_aligned)
    synth_pca_norm_for_pca = synth_pca_norm.copy()
    pca_cluster_series = pd.Series({cell: str(cluster_labels.loc[cell]) for cell in pca_cells})

    # These correction switches remain available for diagnostics only.
    # They are off by default and are not Gaussian noise.
    if PCA_USE_STRUCTURE_CORRECTION:
        synth_pca_norm_for_pca = apply_lowrank_structure_correction(
            real_pca_norm,
            synth_pca_norm_for_pca,
            rank=PCA_STRUCTURE_RANK,
            strength=PCA_STRUCTURE_STRENGTH,
        )
        print(f"Applied global low-rank structure correction for PCA: rank={PCA_STRUCTURE_RANK}, strength={PCA_STRUCTURE_STRENGTH:.2f}")

    if PCA_USE_CLUSTERWISE_STRUCTURE_CORRECTION:
        synth_pca_norm_for_pca = apply_clusterwise_lowrank_structure_correction(
            real_pca_norm,
            synth_pca_norm_for_pca,
            cell_clusters=pca_cluster_series,
            rank=PCA_CLUSTERWISE_RANK,
            strength=PCA_CLUSTERWISE_STRENGTH,
            min_cells=PCA_CLUSTERWISE_MIN_CELLS,
        )
        print(
            f"Applied cluster-wise low-rank structure correction for PCA: rank={PCA_CLUSTERWISE_RANK}, "
            f"strength={PCA_CLUSTERWISE_STRENGTH:.2f}, min_cells={PCA_CLUSTERWISE_MIN_CELLS}"
        )

    real_pca_raw.to_csv(os.path.join(OUTDIR, "real_pca_subset_raw.csv"))
    real_pca_norm.to_csv(os.path.join(OUTDIR, "real_pca_subset_normalized.csv"))
    synth_pca_raw_aligned.to_csv(os.path.join(OUTDIR, "synthetic_pca_subset_model2_no_gaussian_raw.csv"))
    synth_pca_norm.to_csv(os.path.join(OUTDIR, "synthetic_pca_subset_model2_no_gaussian_normalized.csv"))
    synth_pca_norm_for_pca.to_csv(os.path.join(OUTDIR, "synthetic_pca_subset_model2_no_gaussian_for_pca.csv"))

    print("\n===== PC2-loading analysis + PCA diagnostics =====")
    pc2_full_fit = fit_real_pca_project_synth_with_pc2(
        real_norm=real_pca_norm,
        synth_norm=synth_pca_norm_for_pca,
        n_top_var_genes=PAPER_PCA_TOP_VAR_GENES,
        remove_top_n=0,
    )

    pd.DataFrame([
        compute_pca_fit_metrics(pc2_full_fit, "model2_no_gaussian"),
    ]).to_csv(os.path.join(OUTDIR, "pca_model2_no_gaussian_metrics.csv"), index=False)

    pc2_full_fit.loading_df.head(PC2_LOADING_TOP_SAVE).to_csv(
        os.path.join(OUTDIR, "pc2_loading_top_genes_model2_no_gaussian.csv"),
        index=False,
    )
    plot_pc2_loading_top(
        pc2_full_fit.loading_df,
        os.path.join(OUTDIR, "pc2_loading_top_genes_model2_no_gaussian.png"),
        n_show=20,
    )

    pc2_sweep_df = run_pc2_loading_removal_sweep(
        real_norm=real_pca_norm,
        synth_norm=synth_pca_norm_for_pca,
        remove_values=PC2_REMOVE_SWEEP,
    )

    selected_remove_n = PC2_FINAL_REMOVE_TOP_N
    pc2_scored_df = pc2_sweep_df.copy()
    if PCA_AUTO_SELECT_REMOVE_TOP_N:
        selected_remove_n, pc2_scored_df = select_best_pc2_removal(pc2_sweep_df)
        print(f"Auto-selected top PC2-loading genes to remove for Model2 diagnostic: {selected_remove_n}")

    pc2_sweep_df.to_csv(os.path.join(OUTDIR, "pc2_loading_removal_sweep_model2_no_gaussian.csv"), index=False)
    pc2_scored_df.to_csv(os.path.join(OUTDIR, "pc2_loading_removal_sweep_model2_no_gaussian_scored.csv"), index=False)
    plot_pc2_loading_sweep(
        pc2_sweep_df,
        os.path.join(OUTDIR, "pc2_loading_removal_sweep_model2_no_gaussian.png"),
    )

    effective_removed = min(
        selected_remove_n,
        max(0, min(PAPER_PCA_TOP_VAR_GENES, real_pca_norm.shape[0], synth_pca_norm_for_pca.shape[0]) - 2),
    )

    plot_single_pca_view(
        fit=pc2_full_fit,
        outpath=os.path.join(OUTDIR, "full_gene_pca_model2_no_gaussian.png"),
        title="Model 2: full PCA",
        add_labels=False,
        n_labels=PCA_LABEL_TOP_OUTLIERS,
        zoom=False,
    )
    plot_single_pca_view(
        fit=pc2_full_fit,
        outpath=os.path.join(OUTDIR, "full_gene_pca_model2_no_gaussian_zoomed.png"),
        title="Model 2: full PCA (zoomed)",
        add_labels=False,
        n_labels=PCA_LABEL_TOP_OUTLIERS,
        zoom=True,
    )
    plot_single_pca_view(
        fit=pc2_full_fit,
        outpath=os.path.join(OUTDIR, "full_gene_pca_model2_no_gaussian_labeled.png"),
        title="Model 2: full PCA (labeled)",
        add_labels=True,
        n_labels=PCA_LABEL_TOP_OUTLIERS,
        zoom=False,
    )

    if effective_removed > 0:
        pd.DataFrame({
            "removed_gene": pc2_full_fit.loading_df["gene"].head(
                min(effective_removed, max(0, len(pc2_full_fit.loading_df) - 2))
            ).tolist()
        }).to_csv(os.path.join(OUTDIR, "removed_top_pc2_genes_model2_no_gaussian.csv"), index=False)

    cluster_labels_eval = cluster_labels.loc[eval_cells].astype(str)
    de_df, top_de_df, clusters_used = compute_cluster_de_between_largest(
        real_norm,
        improved_norm,
        cluster_labels_eval,
        top_n=DE_TOP_N,
    )
    de_df.to_csv(os.path.join(OUTDIR, "de_all_genes_model2_no_gaussian.csv"), index=False)
    top_de_df.to_csv(os.path.join(OUTDIR, "top_de_genes_model2_no_gaussian.csv"), index=False)
    plot_de_summary(de_df, top_de_df, clusters_used, os.path.join(OUTDIR, "de_summary_model2_no_gaussian.png"))

    param_df = build_param_dataframe(improved_kim)
    param_df.to_csv(os.path.join(OUTDIR, "all_gene_parameter_table_model2_no_gaussian.csv"), index=False)
    top_de_param_df = param_df[param_df["gene"].isin(top_de_df["gene"])].copy()
    top_de_param_df.to_csv(os.path.join(OUTDIR, "top_de_parameter_table_model2_no_gaussian.csv"), index=False)
    plot_kon_koff_theta_distributions(
        param_df,
        os.path.join(OUTDIR, "kon_koff_theta_distributions_model2_no_gaussian.png"),
        highlight_genes=top_de_df["gene"].tolist(),
    )

    counts.to_csv(os.path.join(OUTDIR, "real_counts_top5000_raw.csv"))
    real_norm.to_csv(os.path.join(OUTDIR, "real_top5000_normalized.csv"))
    improved_norm.to_csv(os.path.join(OUTDIR, "synthetic_model2_no_gaussian_top5000_normalized.csv"))
    improved_raw_aligned.to_csv(os.path.join(OUTDIR, "synthetic_model2_no_gaussian_top5000_raw.csv"))
    synth_improved.to_csv(os.path.join(OUTDIR, "synthetic_model2_no_gaussian_top5000_raw_unaligned.csv"))

    rep_row_raw = improved_pair_summary_raw[
        (improved_pair_summary_raw["cell1"] == representative_pair[0]) &
        (improved_pair_summary_raw["cell2"] == representative_pair[1])
    ]
    if rep_row_raw.empty:
        rep_row_raw = improved_pair_summary_raw.iloc[[0]].copy()

    rep_row_norm = improved_pair_summary_norm[
        (improved_pair_summary_norm["cell1"] == representative_pair[0]) &
        (improved_pair_summary_norm["cell2"] == representative_pair[1])
    ]
    if rep_row_norm.empty:
        rep_row_norm = improved_pair_summary_norm.iloc[[0]].copy()

    print("\n===== Quick summary =====")
    print("Model branch: Model2 = improved TR / full SSA only, no Gaussian extrinsic noise")
    print("Representative pair:", representative_pair)
    print("Representative real pair PCC (raw log1p):", round(float(rep_row_raw.iloc[0]["real_pcc_rawlog1p"]), 4))
    print("Representative Model2 pair PCC (raw log1p):", round(float(rep_row_raw.iloc[0]["synthetic_pcc_rawlog1p"]), 4))
    print("Mean abs pair PCC gap across evaluation pairs (Model2, raw log1p):", round(float(improved_pair_summary_raw["abs_gap_to_real_rawlog1p"].mean()), 4))
    print("Representative real pair PCC (normalized):", round(float(rep_row_norm.iloc[0]["real_pcc_norm"]), 4))
    print("Representative Model2 pair PCC (normalized):", round(float(rep_row_norm.iloc[0]["synthetic_pcc_norm"]), 4))
    print("Mean abs pair PCC gap across evaluation pairs (Model2, normalized):", round(float(improved_pair_summary_norm["abs_gap_to_real_norm"].mean()), 4))

    print(f"\n{EVAL_N_PAIRS}-pair average metric table (raw-count based; PCC uses log1p):")
    print(pair_quality_summary.round(4).to_string(index=False))

    print("\nRepresentative pair metric table (raw-count based; PCC uses log1p):")
    print(rep_quality_table.round(4).to_string(index=False))

    print("\nGene-level normalized summary:")
    print(summary_df.round(6).to_string(index=False))

    if RUN_10_MODEL2_REPEATS and "tenrun_metrics" in locals():
        tenrun_summary = (
            tenrun_metrics
            .select_dtypes(include=[np.number])
            .join(tenrun_metrics[["method"]])
            .groupby("method")
            .agg(["mean", "std"])
        )
        print("\n10-run Model2 stability summary:")
        print(tenrun_summary.round(4).to_string())

    print("\nModel2 SSA event summary:")
    print(improved_event_df[["mean_events_per_gene", "n_gene_runs_hit_event_cap"]].describe())
    print(f"\nDone. Outputs saved to: {OUTDIR}")

if __name__ == "__main__":
    main()