"""
Model 1: original TR-model style baseline for single-cell GSE192898.

Purpose
-------
This script reproduces the *initial/original* TR-model idea on the ovarian
single-cell dataset for comparison against later model2/model3 improvements.

Main choices
------------
1. Fixed TR parameters from the paper's single-cell section:
   kon = 0.9, koff = 10, theta/psi = 5000
2. lambda and epsilon are gene-level values sampled from the paper-reported
   lognormal distributions for GSE192898:
   lambda ~ LogNormal(mu=0.27, sigma=1.95)
   epsilon ~ LogNormal(mu=-0.45, sigma=1.38)
3. No clustering, no latent states, no Kim-theta adaptation, no gene-aware sigma,
   no post-SSA residual correction.
4. Original-style global multiplicative Gaussian extrinsic noise:
   multiplier ~ Normal(mu=1.3, sigma=0.35), clipped at >= 0.
5. Metric table is raw-count based to match Model2/Model3:
   Noise, Shannon entropy and Fano factor use raw counts; PCC uses log1p(raw counts).
   Scatter/PCA visualization uses normalized log1p-CPM; expression distribution uses normalized log1p-CPM values, matching the normalized plotting scale used for visual comparison. The matrix is already log-transformed, so no extra log1p is applied.

Notes
-----
- For 5000 genes x ~180 PCA cells x 10 runs, exact event-by-event Gillespie SSA
  can be very slow in Colab. Therefore the default simulator is a vectorized
  steady-state stochastic sampler for the same two-state TR model. It preserves
  the original fixed-parameter logic and intrinsic stochasticity while being fast
  enough for 10-run comparison.
- If you want the stricter event-by-event Gillespie version, set SIMULATION_MODE
  to "full_ssa" below, but start with fewer genes/cells first.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ============================================================
# Paths
# ============================================================
ANN_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_cell_annotation.tsv.gz"
MTX_PATH = "/content/drive/MyDrive/GSE192898_Ovarian_Cancer_raw_UMI_matrix.tsv.gz"
OUTDIR = "/content/model1_0503"

# ============================================================
# Reproducibility and dataset controls
# ============================================================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

AUTO_SELECT_TUMOR = True
USE_TUMOR_CELL_ONLY = True
MAX_SELECTED_CELLS = 3000
N_CELLS_AFTER_FILTER = 1500

N_DEMO_GENES = 5000
MIN_GENE_TOTAL_COUNTS = 20
MIN_GENE_CELLS = 10
MIN_DETECTION_RATE = 0.02
MAX_ZERO_FRAC = 0.98

# Match Model2/Model3 real-data preprocessing for self-contained comparison.
# These controls are used only to choose the same real genes/cells/evaluation pairs;
# they do not change the Model1 core TR parameters.
MAX_CLUSTER_FEATURE_GENES = 3000
N_CLUSTERS = 3
CLUSTER_MODE = "unsupervised"
SUPERVISED_LABEL_COL = "Sample"
MERGE_SMALL_CLUSTERS = False
MIN_CLUSTER_SIZE = 120
MIN_CLUSTER_FRAC = 0.08
EVAL_MIN_CELLS_PER_CLUSTER = 8

# ============================================================
# Original single-cell TR parameters from the paper
# ============================================================
KON = 0.9
KOFF = 10.0
THETA = 5000.0   # psi / amplification factor in your wording

LAMBDA_MU = 0.27
LAMBDA_SIGMA = 1.95
EPS_MU = -0.45
EPS_SIGMA = 1.38

GLOBAL_GAUSSIAN_MU = 1.30
GLOBAL_GAUSSIAN_SIGMA = 0.35
GLOBAL_GAUSSIAN_MIN = 0.0

# Preserve the paper's lognormal marginal distributions, but align high expected
# expression genes with high real-expression genes for gene-identity-based plots/PCA.
# Set False for pure random assignment of lambda/epsilon to genes.
RANK_ALIGN_EXPECTED_EXPRESSION_TO_REAL = True

# ============================================================
# 10-run and plotting controls
# ============================================================
N_RUNS = 10
EVAL_N_PAIRS = 30
N_PCA_CELLS = 180
N_SCATTER_POINTS_MAX = 5000
FIG4B_LINE_BINS = 100

# Figure colors aligned with Model2 / Matplotlib default palette
# Shared visual language across Model1/Model2/Model3:
# Real = C0 blue, Synthetic = C1 orange, individual synthetic runs = light orange.
MODEL1_REAL_COLOR = "#1f77b4"      # Matplotlib C0
MODEL1_REAL_LIGHT = "#aec7e8"
MODEL1_SYNTH_COLOR = "#ff7f0e"     # Matplotlib C1
MODEL1_SYNTH_LIGHT = "#ffbb78"
MODEL1_SYNTH_MEAN_COLOR = "#ff7f0e"
MODEL1_NEUTRAL_COLOR = "#4d4d4d"
MODEL1_SYNTH_RUN_ALPHA = 0.45
MODEL1_SYNTH_RUN_LINEWIDTH = 1.25
MODEL1_MEAN_LINEWIDTH = 2.25
MODEL1_REAL_LINEWIDTH = 2.25

# Fig4B/expression-distribution alignment controls
# Use the same 30-pair evaluation-cell idea as Model2/Model3. Do not include extra PCA cells,
# otherwise the Real curve changes.
FIG4B_USE_PAIR_EVAL_CELLS_ONLY = True
# To match the normalized expression-distribution plots, use normalized log1p-CPM
# directly. Important: do NOT apply log1p again to normalized data.
FIG4B_USE_NORMALIZED = True

# Critical for cross-model visual comparison:
# Use REAL data only to define histogram x-axis bins. This keeps the Real curve
# visually stable even if Model1 synthetic counts have a much larger tail.
# Synthetic values beyond the real x-range are dropped from the primary plot and
# reported in model1_expression_distribution_synthetic_overflow.csv.
FIG4B_BIN_SOURCE = "real"  # recommended: "real"; set to "all" to reproduce old full-scale behavior.
FIG4B_SYNTH_OVERFLOW_MODE = "drop"

# This version is self-contained: it does not read Model2 output files.

# Default fast and practical mode. Exact full SSA is available but slow.
SIMULATION_MODE = "steady_state"   # "steady_state" or "full_ssa"

# Full SSA controls, used only if SIMULATION_MODE == "full_ssa"
SSA_T_END = 20.0
SSA_MAX_EVENTS = 25000
SSA_COUNT_CLIP = 50000

# Saving large 5000 x N matrices is optional.
SAVE_SYNTH_MATRICES = False

# ============================================================
# Concise figure titles and output filenames
# ============================================================
TITLE_SCATTER = "Model 1: 10-run pairwise scatter stability"
TITLE_DIST = "Model 1: 10-run expression distribution"
TITLE_PCA_RUN = "Model 1: PCA"
TITLE_PCA10 = "Model 1: PCA (10 runs)"
TITLE_SUMMARY = "Model 1: result summary"

FIG_SCATTER = "model1_pairwise_scatter_stability.png"
FIG_DIST = "model1_expression_distribution.png"
FIG_PCA_RUN1 = "model1_pca_run01.png"
FIG_PCA10 = "model1_pca_10runs.png"
FIG_SUMMARY = "model1_result_summary_table.png"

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


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(pearsonr(x, y)[0])


def shannon_entropy(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0 or np.sum(x) <= 0:
        return 0.0
    p = x / np.sum(x)
    return float(-np.sum(p * np.log(p + 1e-12)))


def similarity_minmax(real_value: float, synth_value: float) -> float:
    """Simple scalar similarity: min(real, synth) / max(real, synth) * 100."""
    if not np.isfinite(real_value) or not np.isfinite(synth_value):
        return float("nan")
    denom = max(abs(real_value), abs(synth_value), 1e-12)
    return float(100.0 * min(abs(real_value), abs(synth_value)) / denom)


# ============================================================
# Data loading / preprocessing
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

    cells = annotation.loc[mask, "Index"].dropna().astype(str).tolist()
    if not cells:
        raise ValueError("No cells matched the current tumor/Tumor_cell selection. Check annotation columns.")

    rng = np.random.default_rng(seed)
    if len(cells) > MAX_SELECTED_CELLS:
        cells = rng.choice(cells, size=MAX_SELECTED_CELLS, replace=False).tolist()
    return cells


def load_selected_counts(path: str, selected_barcodes: List[str]) -> pd.DataFrame:
    print("Reading matrix header...")
    header = pd.read_csv(path, sep="\t", compression="gzip", nrows=0)
    columns = header.columns.tolist()
    first_col = columns[0]
    matched = [c for c in selected_barcodes if c in columns]
    if not matched:
        raise ValueError("None of the selected annotation barcodes were found in the matrix header.")

    print(f"Loading count matrix for {len(matched)} selected cells...")
    usecols = [first_col] + matched
    df = pd.read_csv(path, sep="\t", compression="gzip", usecols=usecols)
    df = df.rename(columns={first_col: "Gene_symbol"}).set_index("Gene_symbol")
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.index = df.index.astype(str)
    return df


def library_size_filter(counts: pd.DataFrame, q_low: float = 0.10, q_high: float = 0.95) -> pd.DataFrame:
    lib = counts.sum(axis=0)
    lo = lib.quantile(q_low)
    hi = lib.quantile(q_high)
    keep = (lib >= lo) & (lib <= hi)
    return counts.loc[:, keep]


def basic_gene_filter(counts: pd.DataFrame) -> pd.DataFrame:
    """Model2/Model3-matched basic gene filter.

    The detection-rate / zero-fraction thresholds are applied later in
    select_demo_genes(), as in Model2/Model3. Keeping this function identical
    prevents Model1 from silently using a different real gene universe.
    """
    detected = (counts > 0).sum(axis=1)
    totals = counts.sum(axis=1)
    keep = (detected >= MIN_GENE_CELLS) & (totals >= MIN_GENE_TOTAL_COUNTS)
    return counts.loc[keep]


def log1p_cpm(counts: pd.DataFrame, scale: float = 1e4) -> pd.DataFrame:
    lib = counts.sum(axis=0).replace(0, 1.0)
    cpm = counts.div(lib, axis=1) * scale
    return np.log1p(cpm)


def gene_stats_from_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    """Gene-level summary statistics copied from the Model2/Model3 real-data path."""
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
    """Model2/Model3-matched 5000-gene selection."""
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


def cluster_cells_for_pair_selection(
    counts: pd.DataFrame,
    annotation_sub: pd.DataFrame,
    n_clusters: int = N_CLUSTERS,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.Series, pd.DataFrame, PCA, Dict[str, Dict[str, int]]]:
    """Run the same Model2/Model3 clustering only for real pair selection.

    The cluster labels are not used in Model1 parameter fitting or simulation.
    """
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


def select_5000_genes_from_normalized(real_norm_all: pd.DataFrame, real_counts_all: pd.DataFrame) -> List[str]:
    detected = (real_counts_all > 0).sum(axis=1)
    zero_frac = 1.0 - detected / real_counts_all.shape[1]
    mean_norm = real_norm_all.mean(axis=1)
    var_norm = real_norm_all.var(axis=1)

    cand = pd.DataFrame({
        "mean_norm": mean_norm,
        "var_norm": var_norm,
        "det_rate": detected / real_counts_all.shape[1],
        "zero_frac": zero_frac,
        "total_counts": real_counts_all.sum(axis=1),
    })
    cand = cand[
        (cand["mean_norm"] > 0)
        & (cand["det_rate"] >= MIN_DETECTION_RATE)
        & (cand["zero_frac"] <= MAX_ZERO_FRAC)
        & (cand["total_counts"] >= MIN_GENE_TOTAL_COUNTS)
    ].copy()
    if cand.empty:
        raise ValueError("No genes remained after filtering.")

    # Balanced score: high normalized variance but not only extreme dropout genes.
    cand["score"] = np.log1p(cand["var_norm"]) * (0.5 + cand["det_rate"]) * (1.0 - 0.4 * np.abs(cand["zero_frac"] - 0.5))
    genes = cand.sort_values("score", ascending=False).head(min(N_DEMO_GENES, len(cand))).index.astype(str).tolist()
    return genes


# ============================================================
# Pair/cell selection
# ============================================================
def pick_eval_pairs(annotation_sub: pd.DataFrame, cluster_labels: pd.Series, n_pairs: int = EVAL_N_PAIRS) -> List[Tuple[str, str]]:
    """Model2/Model3-matched evaluation-pair selection.

    This is why the Real metric values should now match across Model1/2/3 when
    the same raw data file and random seed are used.
    """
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


def pick_pca_cells(cells: List[str], library_sizes: pd.Series, n_cells: int = N_PCA_CELLS) -> List[str]:
    cells = [c for c in cells if c in library_sizes.index]
    if len(cells) <= n_cells:
        return cells
    sorted_cells = library_sizes.loc[cells].sort_values().index.astype(str).tolist()
    idx = np.linspace(0, len(sorted_cells) - 1, num=n_cells, dtype=int)
    return [sorted_cells[i] for i in idx]


def choose_representative_pair(real_norm: pd.DataFrame, pairs: List[Tuple[str, str]]) -> Tuple[str, str]:
    rows = []
    for c1, c2 in pairs:
        pcc = safe_pearson(real_norm[c1].to_numpy(), real_norm[c2].to_numpy())
        rows.append((c1, c2, pcc))
    vals = np.array([r[2] for r in rows if np.isfinite(r[2])])
    target = float(np.nanmedian(vals)) if len(vals) else 0.0
    best = min(rows, key=lambda r: abs((r[2] if np.isfinite(r[2]) else -999) - target))
    return best[0], best[1]


# ============================================================
# Model 1 parameter generation
# ============================================================
@dataclass
class Model1Params:
    genes: List[str]
    lam: np.ndarray
    eps: np.ndarray
    expected_mean: np.ndarray


def build_model1_params(genes: List[str], real_norm: pd.DataFrame, seed: int = RANDOM_STATE) -> Model1Params:
    rng = np.random.default_rng(seed)
    n = len(genes)
    lam = rng.lognormal(mean=LAMBDA_MU, sigma=LAMBDA_SIGMA, size=n)
    eps = rng.lognormal(mean=EPS_MU, sigma=EPS_SIGMA, size=n)
    eps = np.clip(eps, 1e-8, None)

    p_on = KON / (KON + KOFF)
    expected = THETA * lam * p_on / eps

    if RANK_ALIGN_EXPECTED_EXPRESSION_TO_REAL:
        real_mean = real_norm.loc[genes].mean(axis=1).to_numpy(dtype=float)
        order_genes = np.argsort(real_mean)
        order_params = np.argsort(expected)
        lam_aligned = np.empty_like(lam)
        eps_aligned = np.empty_like(eps)
        lam_aligned[order_genes] = lam[order_params]
        eps_aligned[order_genes] = eps[order_params]
        lam, eps = lam_aligned, eps_aligned
        expected = THETA * lam * p_on / eps

    param_df = pd.DataFrame({
        "gene": genes,
        "kon": KON,
        "koff": KOFF,
        "theta": THETA,
        "lambda": lam,
        "epsilon": eps,
        "expected_mean_before_gaussian": expected,
        "p_on": p_on,
    }).set_index("gene")
    param_df.to_csv(os.path.join(OUTDIR, "model1_original_TR_parameters_5000genes.csv"))
    return Model1Params(genes=genes, lam=lam, eps=eps, expected_mean=expected)


# ============================================================
# TR simulation
# ============================================================
def simulate_full_ssa_one_gene(mean_birth_on: float, eps: float, seed: int) -> int:
    """Exact event-by-event SSA for a single gene at one cell endpoint. Slow."""
    rng = np.random.default_rng(seed)
    kon = KON
    koff = KOFF
    p_on = kon / (kon + koff)
    promoter_on = bool(rng.random() < p_on)
    mean_target = mean_birth_on * p_on / max(eps, 1e-12)
    m = int(rng.poisson(max(mean_target, 0.0)))
    t = 0.0
    n_events = 0
    while t < SSA_T_END and n_events < SSA_MAX_EVENTS:
        r_on = kon if not promoter_on else 0.0
        r_off = koff if promoter_on else 0.0
        r_tx = mean_birth_on if promoter_on else 0.0
        r_deg = eps * m if m > 0 else 0.0
        total = r_on + r_off + r_tx + r_deg
        if total <= 0:
            break
        t += float(rng.exponential(1.0 / total))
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
    return int(max(m, 0))


def simulate_model1_run(
    params: Model1Params,
    cells: List[str],
    size_factors: pd.Series,
    run_id: int,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate one synthetic matrix: genes x cells, before normalization."""
    genes = params.genes
    n_genes = len(genes)
    n_cells = len(cells)
    rng = np.random.default_rng(seed + 1000 * run_id)

    sf = size_factors.loc[cells].to_numpy(dtype=float)
    sf = np.clip(sf, 0.25, 4.0)

    if SIMULATION_MODE == "steady_state":
        # Two-state TR steady-state expected mRNA for each gene/cell.
        mean_matrix = np.clip(params.expected_mean[:, None] * sf[None, :], 0.0, 1e7)
        intrinsic = rng.poisson(mean_matrix).astype(float)
    elif SIMULATION_MODE == "full_ssa":
        intrinsic = np.zeros((n_genes, n_cells), dtype=float)
        for j, cell in enumerate(cells):
            sfj = float(sf[j])
            for i in range(n_genes):
                birth_on = THETA * float(params.lam[i]) * sfj
                intrinsic[i, j] = simulate_full_ssa_one_gene(
                    mean_birth_on=birth_on,
                    eps=float(params.eps[i]),
                    seed=seed + run_id * 1_000_000 + j * 10_000 + i,
                )
            print(f"[full_ssa run {run_id}] generated {j+1}/{n_cells} cells")
    else:
        raise ValueError("SIMULATION_MODE must be 'steady_state' or 'full_ssa'.")

    # Original-style global multiplicative Gaussian extrinsic noise.
    multiplier = rng.normal(loc=GLOBAL_GAUSSIAN_MU, scale=GLOBAL_GAUSSIAN_SIGMA, size=intrinsic.shape)
    multiplier = np.clip(multiplier, GLOBAL_GAUSSIAN_MIN, None)
    synth = np.rint(intrinsic * multiplier).astype(float)
    synth = np.clip(synth, 0.0, None)

    return pd.DataFrame(synth, index=genes, columns=cells)


# ============================================================
# Metrics
# ============================================================
def shannon_entropy_from_counts(x: np.ndarray) -> float:
    """Shannon entropy on raw counts, same style as Model2."""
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
    return float(np.mean(var[mask] / (mean[mask] ** 2 + 1e-12)))


def shannon_entropy_from_counts(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    total = float(np.sum(x))
    if total <= 0:
        return 0.0
    p = x[x > 0] / total
    return float(-np.sum(p * np.log(p + 1e-12)))


def pair_fano_factor(x1: np.ndarray, x2: np.ndarray) -> float:
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    mean = (x1 + x2) / 2.0
    var = ((x1 - mean) ** 2 + (x2 - mean) ** 2) / 1.0
    mask = mean > 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(var[mask] / (mean[mask] + 1e-12)))


def safe_similarity_pct(a: float, b: float) -> float:
    a = float(a)
    b = float(b)
    if not np.isfinite(a) or not np.isfinite(b):
        return np.nan
    denom = max(abs(a), abs(b), 1e-12)
    return float(100.0 * (1.0 - abs(a - b) / denom))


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
            "cell1": c1,
            "cell2": c2,
            "real_noise": real_noise,
            "model1_noise": synth_noise,
            "noise_similarity_pct": safe_similarity_pct(real_noise, synth_noise),
            "real_pcc": real_pcc,
            "model1_pcc": synth_pcc,
            "pcc_similarity_pct": safe_similarity_pct(real_pcc, synth_pcc),
            "real_shannon_entropy": real_entropy,
            "model1_shannon_entropy": synth_entropy,
            "entropy_similarity_pct": safe_similarity_pct(real_entropy, synth_entropy),
            "real_fano_factor": real_fano,
            "model1_fano_factor": synth_fano,
            "fano_similarity_pct": safe_similarity_pct(real_fano, synth_fano),
        })
    return pd.DataFrame(rows)


def summarize_pair_quality_metrics(quality_df: pd.DataFrame, synth_prefix: str = "model1") -> pd.DataFrame:
    rows = []
    metric_defs = [
        ("Noise Level", "real_noise", f"{synth_prefix}_noise", "noise_similarity_pct"),
        ("PCC", "real_pcc", f"{synth_prefix}_pcc", "pcc_similarity_pct"),
        ("Shannon entropy", "real_shannon_entropy", f"{synth_prefix}_shannon_entropy", "entropy_similarity_pct"),
        ("Fano factor", "real_fano_factor", f"{synth_prefix}_fano_factor", "fano_similarity_pct"),
    ]
    for metric_name, real_col, synth_col, sim_col in metric_defs:
        rows.append({
            "Metric": metric_name,
            "Real": float(np.nanmean(quality_df[real_col].to_numpy(dtype=float))),
            "Model1": float(np.nanmean(quality_df[synth_col].to_numpy(dtype=float))),
            "Model1 Similarity": float(np.nanmean(quality_df[sim_col].to_numpy(dtype=float))),
        })
    return pd.DataFrame(rows)


def build_metric_summary_raw_count_based(
    real_raw: pd.DataFrame,
    synth_raw_runs: Dict[int, pd.DataFrame],
    pairs: List[Tuple[str, str]],
) -> pd.DataFrame:
    """Build a 10-run Model1 summary while keeping Model2/Model3 Real metrics exact."""
    per_run_rows = []
    for run_id, mat in synth_raw_runs.items():
        q = compute_pair_quality_metrics_raw(pairs, real_raw, mat)
        s = summarize_pair_quality_metrics(q, synth_prefix="model1")
        for _, row in s.iterrows():
            per_run_rows.append({
                "Run": run_id,
                "Metric": row["Metric"],
                "Real": row["Real"],
                "Model1": row["Model1"],
                "Model1 Similarity": row["Model1 Similarity"],
            })

    run_long = pd.DataFrame(per_run_rows)
    run_long.to_csv(os.path.join(OUTDIR, "model1_10run_metrics_by_run_raw_count_based.csv"), index=False)

    rows = []
    for metric in ["Noise Level", "PCC", "Shannon entropy", "Fano factor"]:
        sub = run_long[run_long["Metric"] == metric]
        rows.append({
            "Metric": metric,
            # Same real value for every run; average is used only for robustness.
            "Real": float(np.nanmean(sub["Real"].to_numpy(dtype=float))),
            "Model1_mean_10runs": float(np.nanmean(sub["Model1"].to_numpy(dtype=float))),
            "Model1_sd_10runs": float(np.nanstd(sub["Model1"].to_numpy(dtype=float), ddof=1)) if len(sub) > 1 else 0.0,
            "Model1_similarity_%": float(np.nanmean(sub["Model1 Similarity"].to_numpy(dtype=float))),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUTDIR, "model1_30pair_average_metric_summary.csv"), index=False)
    summary.to_csv(os.path.join(OUTDIR, "model1_30pair_average_metric_summary_raw_count_based.csv"), index=False)
    return summary



# ============================================================
# Plotting
# ============================================================
def plot_scatter_stability(
    real_norm: pd.DataFrame,
    synth_norm_runs: Dict[int, pd.DataFrame],
    rep_pair: Tuple[str, str],
    outpath: str,
) -> None:
    c1, c2 = rep_pair
    x_real = real_norm[c1].to_numpy(dtype=float)
    y_real = real_norm[c2].to_numpy(dtype=float)
    real_pcc = safe_pearson(x_real, y_real)

    # Shared display limit based on real + all synthetic for this pair.
    all_vals = [x_real, y_real]
    for mat in synth_norm_runs.values():
        all_vals += [mat[c1].to_numpy(dtype=float), mat[c2].to_numpy(dtype=float)]
    vals = np.concatenate(all_vals)
    hi = float(np.nanquantile(vals[np.isfinite(vals)], 0.995)) if np.any(np.isfinite(vals)) else 1.0
    hi = max(hi, 1.0)
    lim = (0.0, hi * 1.05)

    fig, axes = plt.subplots(N_RUNS, 3, figsize=(14.5, 3.0 * N_RUNS), squeeze=False)
    fig.suptitle(TITLE_SCATTER, y=1.002, fontsize=12)

    for r, run_id in enumerate(sorted(synth_norm_runs.keys())):
        mat = synth_norm_runs[run_id]
        x_syn = mat[c1].to_numpy(dtype=float)
        y_syn = mat[c2].to_numpy(dtype=float)
        syn_pcc = safe_pearson(x_syn, y_syn)

        ax = axes[r, 0]
        ax.scatter(x_real, y_real, s=6, alpha=0.45, color=MODEL1_REAL_COLOR)
        ax.plot(lim, lim, linestyle="--", linewidth=1, color="black")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"Real\nPCC={real_pcc:.4f}", fontsize=9)
        ax.set_xlabel(c1, fontsize=7); ax.set_ylabel(c2, fontsize=7)

        ax = axes[r, 1]
        ax.scatter(x_syn, y_syn, s=6, alpha=0.45, color=MODEL1_SYNTH_COLOR)
        ax.plot(lim, lim, linestyle="--", linewidth=1, color="black")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"Run {run_id}\nPCC={syn_pcc:.4f}", fontsize=9)
        ax.set_xlabel(c1, fontsize=7); ax.set_ylabel(c2, fontsize=7)

        ax = axes[r, 2]
        ax.scatter(x_real, y_real, s=6, alpha=0.28, label="Real", color=MODEL1_REAL_COLOR)
        ax.scatter(x_syn, y_syn, s=6, alpha=0.38, label=f"Run {run_id}", color=MODEL1_SYNTH_COLOR)
        ax.plot(lim, lim, linestyle="--", linewidth=1, color="black")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"Overlay\nRun {run_id}", fontsize=9)
        ax.set_xlabel(c1, fontsize=7); ax.set_ylabel(c2, fontsize=7)
        if r == 0:
            ax.legend(fontsize=7)

    finalize_figure(fig, outpath, dpi=180)


def _fig4b_values(matrix: pd.DataFrame) -> np.ndarray:
    """Return x-values for the expression-distribution plot.

    If FIG4B_USE_NORMALIZED is True, the input is already normalized log1p-CPM
    and is used directly to avoid double-log transformation. If False, the input
    is raw counts and x is log(expression + 1).
    """
    vals = matrix.to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    vals = np.clip(vals, a_min=0.0, a_max=None)
    if FIG4B_USE_NORMALIZED:
        return vals
    return np.log1p(vals)


def _hist_curve_with_edges(matrix: pd.DataFrame, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals = _fig4b_values(matrix)
    hist, _ = np.histogram(vals, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist.astype(float)


def plot_gene_distribution_10runs(
    real_norm_matrix: pd.DataFrame,
    synth_norm_runs: Dict[int, pd.DataFrame],
    outpath: str,
    title: str = TITLE_DIST,
    run_label: str = "Synthetic runs",
    mean_label: str = "Synthetic mean",
    min_support_frac: float = 0.50,
) -> None:
    """Model2/Model3-aligned 10-run expression-distribution plot.

    Important:
    - This uses normalized log1p-CPM values directly; no extra log1p is applied to expression values.
    - y-axis: Log(Frequency), not Log(Frequency + 1).
    - Synthetic mean is computed from raw histogram frequencies first, then log-transformed.

    Cross-model alignment fix:
    - The primary plot uses REAL data only to define the shared histogram bins when
      FIG4B_BIN_SOURCE == "real". This prevents Model1's potentially very large
      synthetic counts from stretching the x-axis to ~17 and visually changing the
      Real curve. In that case, synthetic values beyond the real x-range are dropped
      from the plotted histogram and reported in the support CSV.
    """
    if len(synth_norm_runs) == 0:
        return

    real_cols = real_norm_matrix.columns.astype(str).tolist()
    synth_matrices: List[pd.DataFrame] = []
    for _, mat in sorted(synth_norm_runs.items()):
        shared_cols = [c for c in real_cols if c in mat.columns]
        if len(shared_cols) == 0:
            continue
        shared_genes = real_norm_matrix.index.intersection(mat.index)
        synth_matrices.append(mat.loc[shared_genes, shared_cols].copy())

    if len(synth_matrices) == 0:
        raise ValueError("No shared genes/cells between real_norm_matrix and synth_norm_runs for expression distribution.")

    common_genes = real_norm_matrix.index
    common_cols = real_cols
    for mat in synth_matrices:
        common_genes = common_genes.intersection(mat.index)
        common_cols = [c for c in common_cols if c in mat.columns]

    real_use = real_norm_matrix.loc[common_genes, common_cols].copy()
    synth_matrices = [m.loc[common_genes, common_cols].copy() for m in synth_matrices]

    real_vals = _fig4b_values(real_use)
    if real_vals.size == 0:
        real_vals = np.array([0.0], dtype=float)

    if FIG4B_BIN_SOURCE == "real":
        # This is the key fix. The Real curve is now binned only by the Real range,
        # so it will not be distorted by Model1 synthetic outliers.
        max_x = max(1.0, float(np.max(real_vals)))
    elif FIG4B_BIN_SOURCE == "all":
        max_x = max(1.0, float(np.max(real_vals)))
        for mat in synth_matrices:
            vals = _fig4b_values(mat)
            if vals.size:
                max_x = max(max_x, float(np.max(vals)))
    else:
        raise ValueError("FIG4B_BIN_SOURCE must be either 'real' or 'all'.")

    edges = np.linspace(0.0, max_x, FIG4B_LINE_BINS + 1)
    centers, real_hist = _hist_curve_with_edges(real_use, edges)

    synth_hists = []
    overflow_rows = []
    for run_idx, mat in zip(sorted(synth_norm_runs.keys()), synth_matrices):
        vals = _fig4b_values(mat)
        overflow_n = int(np.sum(vals > edges[-1])) if vals.size else 0
        overflow_frac = float(overflow_n / max(vals.size, 1))
        max_synth_x = float(np.max(vals)) if vals.size else float("nan")
        overflow_rows.append({
            "run": int(run_idx),
            "xmax_used_for_plot": float(edges[-1]),
            "synth_max_log_expr": max_synth_x,
            "synth_overflow_n": overflow_n,
            "synth_total_values": int(vals.size),
            "synth_overflow_frac": overflow_frac,
            "bin_source": FIG4B_BIN_SOURCE,
        })

        # np.histogram automatically drops values outside [edges[0], edges[-1]].
        # For cross-model comparison, this is preferable to stretching the x-axis.
        _, h = _hist_curve_with_edges(mat, edges)
        synth_hists.append(h)

    synth_hists_arr = np.vstack(synth_hists).astype(float)
    mean_hist = synth_hists_arr.mean(axis=0)
    min_support_n = max(1, int(np.ceil(float(min_support_frac) * len(synth_matrices))))
    support_n = np.sum(synth_hists_arr > 0, axis=0)

    fig, ax = plt.subplots(figsize=(7.8, 5.3))

    first = True
    for h in synth_hists_arr:
        mask = h > 0
        ax.plot(
            centers[mask],
            np.log(h[mask]),
            linewidth=MODEL1_SYNTH_RUN_LINEWIDTH,
            alpha=MODEL1_SYNTH_RUN_ALPHA,
            label=run_label if first else None,
            color=MODEL1_SYNTH_LIGHT,
        )
        first = False

    mask_mean = (mean_hist > 0) & (support_n >= min_support_n)
    ax.plot(
        centers[mask_mean],
        np.log(mean_hist[mask_mean]),
        linewidth=MODEL1_MEAN_LINEWIDTH,
        label=mean_label,
        color=MODEL1_SYNTH_MEAN_COLOR,
    )

    mask_real = real_hist > 0
    ax.plot(
        centers[mask_real],
        np.log(real_hist[mask_real]),
        linewidth=MODEL1_REAL_LINEWIDTH,
        label="Real",
        color=MODEL1_REAL_COLOR,
    )

    ax.set_xlabel("Log(Gene Expression + 1)")
    ax.set_ylabel("Log(Frequency)")
    ax.set_title(title)
    ax.set_xlim(0.0, float(edges[-1]))

    # Match Model2/Model3 legend order: Synthetic runs, Synthetic mean, Real.
    handles, labels = ax.get_legend_handles_labels()
    order = []
    for wanted in [run_label, mean_label, "Real"]:
        if wanted in labels:
            order.append(labels.index(wanted))
    if order:
        ax.legend([handles[i] for i in order], [labels[i] for i in order])
    else:
        ax.legend()

    finalize_figure(fig, outpath, dpi=180)

    # Save the actual histogram support used in the plot for checking/debugging.
    support_df = pd.DataFrame({
        "bin_center_log_expr": centers,
        "real_hist": real_hist,
        "synthetic_mean_hist": mean_hist,
        "synthetic_support_n": support_n,
        "mean_curve_drawn": mask_mean,
        "bin_source": FIG4B_BIN_SOURCE,
        "xmax_used_for_plot": float(edges[-1]),
        "real_max_log_expr": float(np.max(real_vals)) if real_vals.size else float("nan"),
        "note": (
            "FIG4B_BIN_SOURCE='real' means histogram bins are defined from real data only. "
            "Synthetic values beyond xmax_used_for_plot are dropped from the primary comparison plot "
            "and reported in the overflow CSV. This keeps the Real curve visually comparable across models."
        ),
    })
    support_df.to_csv(outpath.replace(".png", "_hist_support.csv"), index=False)

    overflow_df = pd.DataFrame(overflow_rows)
    overflow_df.to_csv(outpath.replace(".png", "_synthetic_overflow.csv"), index=False)

    if len(overflow_rows):
        max_overflow_frac = max(row["synth_overflow_frac"] for row in overflow_rows)
        max_synth_x = max(row["synth_max_log_expr"] for row in overflow_rows if np.isfinite(row["synth_max_log_expr"]))
        print(
            f"Fig4B bins: source={FIG4B_BIN_SOURCE}, xmax={edges[-1]:.4f}, "
            f"real max={float(np.max(real_vals)):.4f}, synthetic max={max_synth_x:.4f}, "
            f"max synthetic overflow fraction={max_overflow_frac:.4%}"
        )


def plot_pca_one_run(real_norm: pd.DataFrame, synth_norm: pd.DataFrame, cells: List[str], run_id: int, outpath: str) -> None:
    real_pcs, synth_pcs, evr = _pca_projection(real_norm, synth_norm, cells)
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    ax.scatter(real_pcs[:, 0], real_pcs[:, 1], s=35, alpha=0.75, label="Real", color=MODEL1_REAL_COLOR)
    ax.scatter(synth_pcs[:, 0], synth_pcs[:, 1], s=35, alpha=0.75, marker="^", label="Synthetic", color=MODEL1_SYNTH_COLOR)
    ax.set_title(f"{TITLE_PCA_RUN} (run {run_id})")
    ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    ax.legend()
    finalize_figure(fig, outpath, dpi=180)


def plot_pca_10run_overlay(real_norm: pd.DataFrame, synth_norm_runs: Dict[int, pd.DataFrame], cells: List[str], outpath: str) -> None:
    # Use run 1 PCA coordinate system for real and each run separately projected through combined PCA.
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    first = True
    for run_id, mat in sorted(synth_norm_runs.items()):
        real_pcs, synth_pcs, evr = _pca_projection(real_norm, mat, cells)
        if first:
            ax.scatter(real_pcs[:, 0], real_pcs[:, 1], s=35, alpha=0.70, label="Real", color=MODEL1_REAL_COLOR)
            first = False
        ax.scatter(synth_pcs[:, 0], synth_pcs[:, 1], s=22, alpha=0.25, marker="^", label="Synthetic runs" if run_id == 1 else None, color=MODEL1_SYNTH_LIGHT)
    ax.set_title(TITLE_PCA10)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    finalize_figure(fig, outpath, dpi=180)


def plot_metric_summary_table(summary: pd.DataFrame, outpath: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.axis("off")
    ax.set_title(TITLE_SUMMARY, fontsize=18, fontweight="bold", loc="left")

    display_df = summary.copy()
    for col in ["Real", "Model1_mean_10runs", "Model1_sd_10runs", "Model1_similarity_%"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}" if np.isfinite(x) else "NA")

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.03, 0.12, 0.94, 0.68],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)
    ax.text(
        0.03,
        0.02,
        "Evaluation: 30 cell pairs; raw-count based metrics; PCC uses log1p(raw counts).\n"
        "Expression-distribution plots use normalized log1p-CPM directly without double-log transformation. Model: fixed kon=0.9, koff=10, theta=5000; global Gaussian.",
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
    )
    finalize_figure(fig, outpath, dpi=180)


# ============================================================
# Main workflow
# ============================================================
def main() -> None:
    ensure_outdir(OUTDIR)

    print("===== Loading annotation =====")
    ann = load_annotation(ANN_PATH)
    print("Annotation shape:", ann.shape)
    print("Annotation columns:", ann.columns.tolist())

    selected = choose_cells(ann)
    counts = load_selected_counts(MTX_PATH, selected)
    print("Raw selected counts shape:", counts.shape)

    print("===== Library-size filter =====")
    before_cells = counts.shape[1]
    counts = library_size_filter(counts)
    print("Cells before:", before_cells)
    print("Cells after :", counts.shape[1])

    rng = np.random.default_rng(RANDOM_STATE)
    if counts.shape[1] > N_CELLS_AFTER_FILTER:
        chosen_cells = rng.choice(counts.columns.to_numpy(), size=N_CELLS_AFTER_FILTER, replace=False).tolist()
        counts = counts.loc[:, chosen_cells]
        print(f"Downsampled to {N_CELLS_AFTER_FILTER} cells.")

    # IMPORTANT for cross-model Real alignment:
    # Model2/Model3 store ann_sub["library_size"] BEFORE gene filtering.
    # The 30 evaluation pairs are sorted by this value, so computing it after
    # basic_gene_filter() changes the selected real cell pairs and makes the
    # Real metrics / Real expression-distribution curve slightly different.
    ann_sub = ann[ann["Index"].isin(counts.columns)].copy()
    library_sizes_for_pair_selection = counts.sum(axis=0)
    ann_sub["library_size"] = library_sizes_for_pair_selection.reindex(ann_sub["Index"]).to_numpy(dtype=float)

    print("===== Gene basic filter =====")
    counts = basic_gene_filter(counts)
    print("Counts after filtering:", counts.shape)

    print("===== Model2/Model3-matched 5000-gene selection =====")
    genes = select_demo_genes(counts, n_genes=min(N_DEMO_GENES, counts.shape[0]))
    counts = counts.loc[genes]
    real_counts = counts.copy()
    real_norm = log1p_cpm(real_counts)
    library_sizes = real_counts.sum(axis=0)
    print("Selected demo genes:", len(genes))

    # Save these files so you can directly compare them with Model2/Model3 outputs.
    real_counts.to_csv(os.path.join(OUTDIR, "real_counts_top5000_raw.csv"))
    real_norm.to_csv(os.path.join(OUTDIR, "real_top5000_normalized.csv"))

    # Size factors are only used to reflect sequencing-depth variation before CPM normalization.
    med_lib = float(np.median(library_sizes[library_sizes > 0])) if np.any(library_sizes > 0) else 1.0
    size_factors = (library_sizes / max(med_lib, 1.0)).clip(0.25, 4.0)

    print("===== Model2/Model3-matched clustering for real evaluation-pair selection only =====")
    cluster_labels, _latent_state, _pca_for_pairs, cluster_info = cluster_cells_for_pair_selection(
        real_counts,
        ann_sub,
        n_clusters=N_CLUSTERS,
        seed=RANDOM_STATE,
    )
    cluster_sizes = cluster_labels.value_counts().sort_index().to_dict()
    print("Cluster sizes:", {str(k): int(v) for k, v in cluster_sizes.items()})
    pd.Series(cluster_labels, name="cluster").to_csv(os.path.join(OUTDIR, "model1_pair_selection_clusters.csv"))
    pd.DataFrame(cluster_info).to_csv(os.path.join(OUTDIR, "model1_pair_selection_cluster_info.csv"))

    print("===== Selecting evaluation pairs and PCA cells =====")
    all_cells = real_norm.columns.astype(str).tolist()
    pairs = pick_eval_pairs(ann_sub, cluster_labels, n_pairs=EVAL_N_PAIRS)
    pca_cells = pick_pca_cells(all_cells, library_sizes, n_cells=N_PCA_CELLS)
    pair_eval_cells = sorted({c for p in pairs for c in p})
    eval_cells = sorted(set(pair_eval_cells + pca_cells))
    print("Evaluation pairs:", len(pairs), "(self-contained Model2/Model3-matched selection)")
    print("Pair-evaluation cells for metrics/Fig4B:", len(pair_eval_cells))
    print("PCA cells:", len(pca_cells))
    print("Unique cells to simulate:", len(eval_cells))

    pd.DataFrame(pairs, columns=["cell1", "cell2"]).to_csv(os.path.join(OUTDIR, "model1_eval_pairs_30.csv"), index=False)
    pd.Series(pair_eval_cells, name="pair_eval_cell").to_csv(os.path.join(OUTDIR, "model1_pair_eval_cells.csv"), index=False)
    pd.Series(pca_cells, name="pca_cell").to_csv(os.path.join(OUTDIR, "model1_pca_cells.csv"), index=False)
    pd.Series(genes, name="gene").to_csv(os.path.join(OUTDIR, "model1_selected_5000_genes.csv"), index=False)

    print("===== Building model-1 fixed TR parameters =====")
    params = build_model1_params(genes, real_norm, seed=RANDOM_STATE)

    print("===== Running 10 synthetic runs =====")
    synth_counts_runs: Dict[int, pd.DataFrame] = {}
    synth_norm_runs: Dict[int, pd.DataFrame] = {}
    for run_id in range(1, N_RUNS + 1):
        print(f"--- Synthetic run {run_id}/{N_RUNS} ---")
        synth_counts = simulate_model1_run(params, eval_cells, size_factors, run_id=run_id, seed=RANDOM_STATE)
        synth_norm = log1p_cpm(synth_counts)
        synth_counts_runs[run_id] = synth_counts
        synth_norm_runs[run_id] = synth_norm

        if SAVE_SYNTH_MATRICES:
            synth_counts.to_csv(os.path.join(OUTDIR, f"model1_synthetic_counts_run{run_id:02d}.csv.gz"), compression="gzip")
            synth_norm.to_csv(os.path.join(OUTDIR, f"model1_synthetic_norm_log1pCPM_run{run_id:02d}.csv.gz"), compression="gzip")

    print("===== Metrics: raw-count based; PCC uses log1p(raw counts) =====")
    real_counts_eval = real_counts.loc[:, pair_eval_cells]
    summary = build_metric_summary_raw_count_based(real_counts_eval, synth_counts_runs, pairs)
    print(summary.to_string(index=False))

    print("===== Plots =====")
    print(f"Expression distribution mode: FIG4B_USE_NORMALIZED={FIG4B_USE_NORMALIZED}, FIG4B_BIN_SOURCE={FIG4B_BIN_SOURCE}")
    rep_pair = choose_representative_pair(real_norm, pairs)
    print("Representative pair:", rep_pair)
    with open(os.path.join(OUTDIR, "model1_representative_pair.txt"), "w") as f:
        f.write(f"{rep_pair[0]}\t{rep_pair[1]}\n")

    plot_scatter_stability(
        real_norm=real_norm,
        synth_norm_runs=synth_norm_runs,
        rep_pair=rep_pair,
        outpath=os.path.join(OUTDIR, FIG_SCATTER),
    )

    fig4b_real = real_norm.loc[:, pair_eval_cells] if FIG4B_USE_NORMALIZED else real_counts_eval
    fig4b_synth_runs = (
        {rid: mat.loc[:, pair_eval_cells] for rid, mat in synth_norm_runs.items()}
        if FIG4B_USE_NORMALIZED
        else {rid: mat.loc[:, pair_eval_cells] for rid, mat in synth_counts_runs.items()}
    )
    plot_gene_distribution_10runs(
        real_norm_matrix=fig4b_real,
        synth_norm_runs=fig4b_synth_runs,
        outpath=os.path.join(OUTDIR, FIG_DIST),
        title=TITLE_DIST,
        run_label="Synthetic runs",
        mean_label="Synthetic mean",
    )

    plot_pca_one_run(
        real_norm=real_norm,
        synth_norm=synth_norm_runs[1],
        cells=pca_cells,
        run_id=1,
        outpath=os.path.join(OUTDIR, FIG_PCA_RUN1),
    )

    plot_pca_10run_overlay(
        real_norm=real_norm,
        synth_norm_runs=synth_norm_runs,
        cells=pca_cells,
        outpath=os.path.join(OUTDIR, FIG_PCA10),
    )

    plot_metric_summary_table(
        summary=summary,
        outpath=os.path.join(OUTDIR, FIG_SUMMARY),
    )

    print("===== Done =====")
    print("Outputs saved to:", OUTDIR)
    print("Key outputs:")
    print(f" - {FIG_SCATTER}")
    print(f" - {FIG_DIST}")
    print(f" - {FIG_PCA_RUN1}")
    print(f" - {FIG_PCA10}")
    print(f" - {FIG_SUMMARY}")
    print(" - model1_30pair_average_metric_summary.csv")
    print(" - model1_10run_metrics_by_run_raw_count_based.csv")


if __name__ == "__main__":
    main()
