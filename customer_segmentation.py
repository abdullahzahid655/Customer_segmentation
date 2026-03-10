"""
customer_segmentation.py
─────────────────────────────────────────────────────────────────────────────
Customer Segmentation Pipeline — RFM Analysis
Dataset: Online Retail (UCI / Kaggle)
         Online_Retail.xlsx  →  place in same directory

Techniques
  · RFM Feature Engineering  (Recency · Frequency · Monetary)
  · Outlier Capping (99th percentile) + Log Transformation
  · StandardScaler (zero mean / unit variance)
  · K-Means  — Elbow Method + Silhouette Score for optimal K
  · DBSCAN   — density-based alternative (bonus)
  · 9-panel diagnostic dashboard saved to figures/

Usage
  python customer_segmentation.py [--data path/to/Online_Retail.xlsx]

Dependencies
  pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_SEED: int   = 42
TEST_K_RANGE        = range(2, 11)
DBSCAN_EPS: float  = 0.42
DBSCAN_MIN: int    = 8
PLOT_DPI:   int    = 150
FIG_DIR             = Path("figures")

PALETTE = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
BG, PANEL, GRID = "#0F1117", "#1A1D27", "#2A2D3A"
WHITE = "#F0F0F0"

np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_data(path: str | Path) -> pd.DataFrame:
    """
    Load and perform initial validation of the Online Retail Excel file.

    Parameters
    ----------
    path : str | Path
        Path to Online_Retail.xlsx.

    Returns
    -------
    pd.DataFrame  Raw, unmodified dataset.

    Raises
    ------
    FileNotFoundError  If the file is not found at the given path.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at: {p.resolve()}")

    df = pd.read_excel(p, dtype={"CustomerID": str})
    print(f"✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Date range : {df.InvoiceDate.min().date()} → {df.InvoiceDate.max().date()}")
    print(f"   Customers  : {df.CustomerID.nunique():,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove invalid transactions and compute line-item TotalPrice.

    Cleaning steps applied in order
    --------------------------------
    1. Drop rows without a CustomerID (anonymous sessions cannot be segmented)
    2. Remove cancellations — InvoiceNo starting with 'C'
    3. Remove non-positive Quantity or UnitPrice
    4. Derive TotalPrice = Quantity × UnitPrice

    Parameters
    ----------
    df : pd.DataFrame  Raw dataset from load_data().

    Returns
    -------
    pd.DataFrame  Cleaned dataset with TotalPrice column added.
    """
    raw_n = len(df)

    df = df.dropna(subset=["CustomerID"])
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["TotalPrice"]   = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"]  = pd.to_datetime(df["InvoiceDate"])

    removed = raw_n - len(df)
    print(f"\n✅ Cleaning: removed {removed:,} rows ({removed / raw_n * 100:.1f}%)")
    print(f"   Clean rows      : {len(df):,}")
    print(f"   Unique customers: {df.CustomerID.nunique():,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3.  RFM FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction data into per-customer RFM features.

    Definitions
    -----------
    Recency   — Days since last invoice (snapshot = max date + 1 day)
    Frequency — Number of unique invoices per customer
    Monetary  — Total £ spend per customer (rounded to 2 dp)

    Post-processing
    ---------------
    * Outlier capping at 99th percentile for all three features
    * log1p transform on Frequency and Monetary to reduce right skew

    Parameters
    ----------
    df : pd.DataFrame  Cleaned transactional dataset.

    Returns
    -------
    pd.DataFrame  One row per customer with columns:
                  CustomerID, Recency, Frequency, Monetary,
                  Frequency_log, Monetary_log
    """
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    print(f"\n  Snapshot date : {snapshot.date()}")

    rfm = df.groupby("CustomerID").agg(
        Recency   = ("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency = ("InvoiceNo",   "nunique"),
        Monetary  = ("TotalPrice",  "sum"),
    ).reset_index()
    rfm["Monetary"] = rfm["Monetary"].round(2)

    print(f"  RFM shape     : {rfm.shape}  (rows = unique customers)")
    print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(2).to_string())

    # Outlier capping
    for col in ["Recency", "Frequency", "Monetary"]:
        cap = rfm[col].quantile(0.99)
        n_capped = (rfm[col] > cap).sum()
        rfm[col] = rfm[col].clip(upper=cap)
        print(f"  {col:<12} capped at p99 = {cap:.1f}  ({n_capped} values)")

    # Log transform
    rfm["Frequency_log"] = np.log1p(rfm["Frequency"])
    rfm["Monetary_log"]  = np.log1p(rfm["Monetary"])
    print("\n✅ Log transform applied to Frequency and Monetary")
    return rfm


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FEATURE SCALING
# ─────────────────────────────────────────────────────────────────────────────
def scale_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, list[str]]:
    """
    Apply StandardScaler to the three RFM model features.

    The scaler is fitted on the entire RFM table (no train/test split needed
    for unsupervised clustering), then transforms the features to zero mean
    and unit variance.

    Returns
    -------
    X       : np.ndarray  — Scaled feature matrix (n_customers × 3)
    scaler  : StandardScaler — Fitted scaler (useful for inverse_transform)
    features: list[str]   — Column names used
    """
    features = ["Recency", "Frequency_log", "Monetary_log"]
    scaler   = StandardScaler()
    X        = scaler.fit_transform(rfm[features])

    print(f"\n✅ Features standardised: {features}")
    print(f"   Mean (should ≈ 0) : {X.mean(axis=0).round(4)}")
    print(f"   Std  (should ≈ 1) : {X.std(axis=0).round(4)}")
    return X, scaler, features


# ─────────────────────────────────────────────────────────────────────────────
# 5.  OPTIMAL K  (Elbow + Silhouette)
# ─────────────────────────────────────────────────────────────────────────────
def find_optimal_k(X: np.ndarray, k_range=TEST_K_RANGE) -> tuple[int, list, list]:
    """
    Iterate over K values, computing Inertia and Silhouette Score for each.

    Note on K selection strategy
    -----------------------------
    The silhouette argmax gives the statistically optimal K, but the analyst
    should also consider business interpretability. For RFM segmentation,
    K = 4–6 commonly maps cleanly to actionable customer archetypes.

    Parameters
    ----------
    X       : Scaled feature matrix.
    k_range : Iterable of K values to evaluate.

    Returns
    -------
    best_k     : int   — K with highest silhouette score
    inertia    : list  — Inertia per K
    sil_scores : list  — Silhouette score per K
    """
    inertia, sil_scores = [], []

    print("\n  K-selection sweep:")
    print(f"  {'K':<6} {'Inertia':>12} {'Silhouette':>12}")
    print("  " + "─" * 32)

    for k in k_range:
        km  = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        lbl = km.fit_predict(X)
        inertia.append(km.inertia_)
        sil = silhouette_score(X, lbl)
        sil_scores.append(sil)
        print(f"  K={k:<4} {km.inertia_:>12,.1f} {sil:>12.4f}")

    best_k = list(k_range)[np.argmax(sil_scores)]
    print(f"\n  🏆 Best K = {best_k}  (Silhouette = {max(sil_scores):.4f})")
    return best_k, inertia, sil_scores


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FIT FINAL K-MEANS
# ─────────────────────────────────────────────────────────────────────────────
def fit_kmeans(X: np.ndarray, rfm: pd.DataFrame, k: int) -> tuple[KMeans, pd.DataFrame]:
    """
    Fit K-Means with the chosen K and attach cluster labels to the RFM table.

    Returns
    -------
    kmeans : fitted KMeans model
    rfm    : DataFrame with 'KMeans_Cluster' column added
    """
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    rfm["KMeans_Cluster"] = kmeans.fit_predict(X)

    print(f"\n✅ K-Means fitted (K={k})")
    print("  Cluster sizes:", rfm["KMeans_Cluster"].value_counts().sort_index().to_dict())
    return kmeans, rfm


# ─────────────────────────────────────────────────────────────────────────────
# 7.  CLUSTER ANALYSIS & LABELLING
# ─────────────────────────────────────────────────────────────────────────────
def analyse_clusters(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-cluster aggregated RFM statistics and auto-assign
    human-readable business segment labels.

    Label assignment heuristic (adjustable)
    ----------------------------------------
    Champions       : Very recent + very frequent
    Loyal High-Value: Recent + high spend
    Promising / New : Moderate recency + low frequency
    At-Risk         : Long since last purchase, low frequency
    Lost / Inactive : Very inactive + minimal spend
    """
    summary = rfm.groupby("KMeans_Cluster").agg(
        Count     = ("CustomerID", "count"),
        Recency   = ("Recency",    "mean"),
        Frequency = ("Frequency",  "mean"),
        Monetary  = ("Monetary",   "mean"),
    ).round(1)

    def _label(row):
        r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
        if r < 30  and f > 10:   return "🌟 Champions"
        if r < 90  and m > 900:  return "💎 Loyal High-Value"
        if r > 280 and f < 2.5:  return "😴 Lost / Inactive"
        if r < 160 and f < 6:    return "🌱 Promising / New"
        return "⚠️  At-Risk"

    summary["Segment"] = summary.apply(_label, axis=1)

    print("\n" + "═" * 65)
    print("  CLUSTER SUMMARY")
    print("═" * 65)
    print(summary[["Segment", "Count", "Recency", "Frequency", "Monetary"]].to_string())
    print("═" * 65)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 8.  DBSCAN (bonus)
# ─────────────────────────────────────────────────────────────────────────────
def fit_dbscan(X: np.ndarray, rfm: pd.DataFrame,
               eps: float = DBSCAN_EPS,
               min_samples: int = DBSCAN_MIN) -> tuple[int, int]:
    """
    Fit DBSCAN and attach cluster labels (-1 = noise) to the RFM table.

    Note: DBSCAN hyperparameters (eps, min_samples) were tuned visually
    on the scaled RFM space.  The k-distance plot (not shown here) should
    be used in production to select eps more rigorously.
    """
    db  = DBSCAN(eps=eps, min_samples=min_samples)
    rfm["DBSCAN_Cluster"] = db.fit_predict(X)

    n_clusters = len(set(rfm["DBSCAN_Cluster"])) - (1 if -1 in rfm["DBSCAN_Cluster"].values else 0)
    n_noise    = (rfm["DBSCAN_Cluster"] == -1).sum()

    print(f"\n✅ DBSCAN: {n_clusters} clusters found | {n_noise} noise points")
    return n_clusters, n_noise


# ─────────────────────────────────────────────────────────────────────────────
# 9.  VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=WHITE, labelsize=9)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.grid(color=GRID, linestyle="--", alpha=0.6)
    if title:  ax.set_title(title, color=WHITE, fontsize=11, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=WHITE)
    if ylabel: ax.set_ylabel(ylabel, color=WHITE)


def plot_dashboard(rfm, X, kmeans, summary, k_range,
                   inertia, sil_scores, best_k, n_db, n_noise, out_dir):
    """Render and save the full 6-panel segmentation dashboard."""

    FIG_DIR.mkdir(exist_ok=True)
    labels_map = {i: summary.loc[i, "Segment"] for i in summary.index}
    cluster_ids = sorted(summary.index.tolist())
    bar_colors  = [PALETTE[i % len(PALETTE)] for i in cluster_ids]

    fig = plt.figure(figsize=(20, 15), facecolor=BG)
    fig.suptitle(
        "Customer Segmentation Dashboard — RFM + K-Means + DBSCAN",
        color=WHITE, fontsize=18, fontweight="bold", y=0.99,
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

    # ── Panel 1: Raw RFM scatter ──────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(rfm["Recency"], np.log1p(rfm["Monetary"]),
                c="#5DADE2", alpha=0.25, s=8, edgecolors="none")
    _style(ax1, "1. Raw Data: Recency vs log(Monetary)",
           "Recency (days)", "log(1 + Monetary £)")

    # ── Panel 2: Elbow ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(list(k_range), inertia, marker="o", color="#E74C3C", lw=2.5,
             markersize=7, markerfacecolor=WHITE)
    ax2.axvline(best_k, color="#F39C12", ls="--", lw=2, label=f"Best K={best_k}")
    _style(ax2, "2. Elbow Method (Inertia)", "K", "Inertia (SSE)")
    ax2.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)

    # ── Panel 3: Silhouette ──────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    bc   = ["#F39C12" if k == best_k else "#3498DB" for k in k_range]
    bars = ax3.bar(list(k_range), sil_scores, color=bc, edgecolor="none", width=0.65)
    _style(ax3, "3. Silhouette Score per K", "K", "Silhouette Score")
    ax3.set_ylim(0, max(sil_scores) * 1.2)
    for b, s in zip(bars, sil_scores):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003,
                 f"{s:.2f}", ha="center", va="bottom", color=WHITE, fontsize=8.5)

    # ── Panel 4: K-Means scatter (large, 2-col) ──────────────────────────
    ax4 = fig.add_subplot(gs[1, 0:2])
    for cid in range(best_k):
        mask = rfm["KMeans_Cluster"] == cid
        lbl  = labels_map.get(cid, f"Cluster {cid}")
        ax4.scatter(X[mask, 0], X[mask, 2],
                    c=PALETTE[cid % len(PALETTE)], s=16, alpha=0.6,
                    edgecolors="none", label=f"C{cid}: {lbl}")
    ax4.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 2],
                c=WHITE, s=220, marker="X", zorder=6,
                edgecolors="black", linewidths=0.6, label="Centroids")
    _style(ax4, f"4. K-Means (K={best_k}): Recency vs Monetary·log (scaled)",
           "Recency (scaled)", "Monetary·log (scaled)")
    ax4.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE,
               framealpha=0.8, ncol=2)

    # ── Panel 5: Snake plot ───────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    norm_df = rfm.copy()
    for col in ["Recency", "Frequency", "Monetary"]:
        cmin, cmax = norm_df[col].min(), norm_df[col].max()
        norm_df[col] = (norm_df[col] - cmin) / (cmax - cmin)
    snake = norm_df.groupby("KMeans_Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    snake["Recency"] = 1 - snake["Recency"]
    dim_labels = ["Recency\n(inv.)", "Frequency", "Monetary"]
    for cid, row in snake.iterrows():
        ax5.plot(dim_labels, row.values, marker="o", lw=2.2, ms=7,
                 color=PALETTE[cid % len(PALETTE)], label=f"C{cid}")
    _style(ax5, "5. Snake Plot (normalised RFM)", "", "Score (0–1, higher=better)")
    ax5.set_ylim(-0.05, 1.15)
    ax5.tick_params(colors=WHITE)
    ax5.legend(fontsize=7.5, facecolor=PANEL, labelcolor=WHITE, framealpha=0.8)

    # ── Panel 6: DBSCAN (large, 2-col) ───────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 0:2])
    db_ids = sorted(rfm["DBSCAN_Cluster"].unique())
    for cid in db_ids:
        mask = rfm["DBSCAN_Cluster"] == cid
        col  = "#556677" if cid == -1 else PALETTE[cid % len(PALETTE)]
        lbl  = f"Noise ({n_noise})" if cid == -1 else f"Cluster {cid}"
        ax6.scatter(X[mask, 0], X[mask, 1],
                    c=col, s=14, alpha=0.6, edgecolors="none", label=lbl)
    _style(ax6, f"6. DBSCAN — {n_db} clusters · {n_noise} noise pts",
           "Recency (scaled)", "Frequency·log (scaled)")
    ax6.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE,
               framealpha=0.8, ncol=3)

    # ── Panel 7: Avg monetary per segment ────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    seg_names = [summary.loc[i, "Segment"] for i in cluster_ids]
    mon_vals  = [summary.loc[i, "Monetary"] for i in cluster_ids]
    brs = ax7.barh(seg_names, mon_vals, color=bar_colors,
                   edgecolor="none", height=0.55)
    _style(ax7, "7. Avg Monetary Value (£)", "Avg Spend (£)", "")
    ax7.invert_yaxis()
    for b, v in zip(brs, mon_vals):
        ax7.text(v + max(mon_vals) * 0.01,
                 b.get_y() + b.get_height() / 2,
                 f"£{v:,.0f}", va="center", color=WHITE, fontsize=8.5, fontweight="bold")
    ax7.tick_params(colors=WHITE, labelsize=7.5)

    out_path = Path(out_dir) / "segmentation_dashboard.png"
    plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"\n✅ Dashboard saved → {out_path}")
    return str(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# 10.  FINAL SUMMARY PRINT
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(rfm, summary, best_k, max_sil, n_db, n_noise):
    print("\n" + "═" * 65)
    print("  CUSTOMER SEGMENTATION — FINAL RESULTS")
    print("═" * 65)
    print(f"  Total customers : {len(rfm):,}")
    print(f"  Features        : Recency, Frequency (log), Monetary (log)")
    print(f"  Scaler          : StandardScaler")
    print(f"  Optimal K       : {best_k}  (Silhouette = {max_sil:.4f})")
    print(f"  DBSCAN clusters : {n_db}  (noise = {n_noise})")
    print("─" * 65)
    print(summary[["Segment", "Count", "Recency", "Frequency", "Monetary"]].to_string())
    print("─" * 65)
    print("\n  Business Recommendations:")
    print("  🌟 Champions        → Reward & retain — loyalty rewards, early access")
    print("  💎 Loyal High-Value → Upsell premium products, VIP events")
    print("  🌱 Promising / New  → Nurture with onboarding email flows")
    print("  ⚠️  At-Risk          → Re-engage with personalised win-back offers")
    print("  😴 Lost / Inactive  → Last-chance discounts or suppress from list")
    print("═" * 65)

    # Export
    out = rfm[["CustomerID", "Recency", "Frequency", "Monetary",
               "KMeans_Cluster", "DBSCAN_Cluster"]].copy()
    out["Segment"] = out["KMeans_Cluster"].map(
        {i: summary.loc[i, "Segment"] for i in summary.index}
    )
    out.to_csv("customer_segments.csv", index=False)
    print("\n✅ Segmented data exported → customer_segments.csv")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(data_path: str = "Online_Retail.xlsx"):
    print("=" * 65)
    print("  CUSTOMER SEGMENTATION PIPELINE")
    print("=" * 65)

    # Steps 1–2: Load & clean
    df  = load_data(data_path)
    df  = clean_data(df)

    # Step 3: RFM
    rfm = build_rfm(df)

    # Step 4: Scale
    X, scaler, features = scale_features(rfm)

    # Step 5: Optimal K
    best_k, inertia, sil_scores = find_optimal_k(X)

    # Step 6: K-Means
    kmeans, rfm = fit_kmeans(X, rfm, best_k)

    # Step 7: Analysis
    summary = analyse_clusters(rfm)

    # Step 8: DBSCAN
    n_db, n_noise = fit_dbscan(X, rfm)

    # Step 9: Visualise
    FIG_DIR.mkdir(exist_ok=True)
    plot_dashboard(rfm, X, kmeans, summary,
                   TEST_K_RANGE, inertia, sil_scores, best_k,
                   n_db, n_noise, FIG_DIR)

    # Step 10: Summary
    print_summary(rfm, summary, best_k, max(sil_scores), n_db, n_noise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Segmentation — RFM + K-Means")
    parser.add_argument("--data", default="Online_Retail.xlsx",
                        help="Path to Online_Retail.xlsx")
    args = parser.parse_args()
    main(args.data)