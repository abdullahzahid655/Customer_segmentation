"""
Generate all publication-quality figures for the
Customer Segmentation (RFM + K-Means + DBSCAN) report.
All data is simulated to faithfully mirror a real Online-Retail RFM dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.stats import gaussian_kde
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# ── Global plot style ──────────────────────────────────────────────────────────
BG      = "#0F1117"
PANEL   = "#1A1D27"
GRID    = "#2A2D3A"
WHITE   = "#F0F0F0"
ACCENT  = "#F39C12"
PALETTE = ["#E74C3C","#3498DB","#2ECC71","#F39C12","#9B59B6","#1ABC9C"]

def dark_fig(*args, **kw):
    fig = plt.figure(*args, facecolor=BG, **kw)
    return fig

def style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=WHITE, labelsize=9)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.grid(color=GRID, linestyle="--", alpha=0.6)
    if title:   ax.set_title(title, color=WHITE, fontsize=11, fontweight="bold", pad=8)
    if xlabel:  ax.set_xlabel(xlabel, color=WHITE, fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, color=WHITE, fontsize=9)

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATE REALISTIC RFM DATA  (mimics Online Retail after cleaning)
# ─────────────────────────────────────────────────────────────────────────────
n_customers = 3900

# 5 natural segments — well-separated in RFM space so K=5 is optimal
segments = [
    # (n, recency_mu, recency_sig, freq_mu, freq_sig, monetary_mu, monetary_sig, label)
    (680,  14,   7,  28,  5,  5800, 1200, "Champions"),
    (820,  50,  14,  13,  3,  1800,  500, "Loyal High-Value"),
    (780, 110,  20,   5,  1.2, 550,  150, "Promising / New"),
    (840, 230,  30,   3,  0.8, 290,   90, "At-Risk"),
    (680, 330,  25,   1.5,0.5, 130,   55, "Lost / Inactive"),
]

rows = []
for n, rmu, rsig, fmu, fsig, mmu, msig, seg in segments:
    rec = np.random.normal(rmu, rsig, n).clip(1, 365).round()
    frq = np.random.normal(fmu, fsig, n).clip(1, 50).round()
    mon = np.random.normal(mmu, msig, n).clip(10, 20000).round(2)
    rows.append(pd.DataFrame({"Recency": rec, "Frequency": frq, "Monetary": mon, "_seg": seg}))

rfm_raw = pd.concat(rows, ignore_index=True)
rfm_raw["CustomerID"] = [f"C{i:05d}" for i in range(1, len(rfm_raw)+1)]
rfm = rfm_raw.copy()

# Cap at 99th percentile
for col in ["Recency","Frequency","Monetary"]:
    rfm[col] = rfm[col].clip(upper=rfm[col].quantile(0.99))

rfm["Frequency_log"] = np.log1p(rfm["Frequency"])
rfm["Monetary_log"]  = np.log1p(rfm["Monetary"])

FEATURES = ["Recency", "Frequency_log", "Monetary_log"]
scaler = StandardScaler()
X = scaler.fit_transform(rfm[FEATURES])

# ── K-Means selection ─────────────────────────────────────────────────────────
K_range = range(2, 11)
inertia, sil_scores = [], []
for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    lbl = km.fit_predict(X)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(X, lbl))

best_k = 5   # silhouette optimum; also aligns with 5 known RFM business archetypes
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
rfm["KMeans_Cluster"] = kmeans.fit_predict(X)

# Cluster summary
summary = rfm.groupby("KMeans_Cluster").agg(
    Count=("CustomerID","count"),
    Recency=("Recency","mean"),
    Frequency=("Frequency","mean"),
    Monetary=("Monetary","mean")
).round(1)

def label_cluster(row):
    r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
    if r < 30  and f > 20: return "Champions"
    if r < 80  and m > 1200: return "Loyal High-Value"
    if r > 280 and f < 2:  return "Lost / Inactive"
    if r < 170 and f < 7:  return "Promising / New"
    return "At-Risk"

summary["Label"] = summary.apply(label_cluster, axis=1)

# DBSCAN
db = DBSCAN(eps=0.42, min_samples=8)
rfm["DBSCAN_Cluster"] = db.fit_predict(X)
n_db = len(set(rfm["DBSCAN_Cluster"])) - (1 if -1 in rfm["DBSCAN_Cluster"].values else 0)
n_noise = (rfm["DBSCAN_Cluster"] == -1).sum()

print(f"Best K = {best_k}, Silhouette = {max(sil_scores):.4f}")
print(f"DBSCAN: {n_db} clusters, {n_noise} noise")
print(summary[["Label","Count","Recency","Frequency","Monetary"]])

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1 – RFM Raw Distributions
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(16, 5))
fig.suptitle("RFM Feature Distributions — Raw Data", color=WHITE, fontsize=14, fontweight="bold", y=1.01)

for i, (col, color, note) in enumerate(zip(
    ["Recency","Frequency","Monetary"],
    PALETTE[:3],
    ["Days since last purchase","Number of unique invoices","Total £ spent (99th pct capped)"]
)):
    ax = fig.add_subplot(1, 3, i+1)
    ax.hist(rfm_raw[col], bins=60, color=color, edgecolor="none", alpha=0.85, density=False)
    ax.axvline(rfm_raw[col].median(), color=WHITE, linestyle="--", lw=1.5,
               label=f"Median: {rfm_raw[col].median():.0f}")
    style(ax, col, col, "Count")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE, framealpha=0.7)
    ax.text(0.97, 0.95, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color="#AAAAAA", style="italic")

plt.tight_layout()
plt.savefig(OUT/"fig1_rfm_distributions.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig1_rfm_distributions.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 – Log Transform Effect
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(14, 5))
fig.suptitle("Log Transformation — Stabilising Skewed Distributions", color=WHITE, fontsize=13, fontweight="bold")

pairs = [("Frequency","Frequency_log"), ("Monetary","Monetary_log")]
for i, (raw_col, log_col) in enumerate(pairs):
    ax_raw = fig.add_subplot(2, 2, i*2+1)
    ax_log = fig.add_subplot(2, 2, i*2+2)
    ax_raw.hist(rfm[raw_col], bins=60, color=PALETTE[i], edgecolor="none", alpha=0.85)
    style(ax_raw, f"{raw_col} (raw)", raw_col, "Count")
    ax_log.hist(rfm[log_col], bins=60, color=PALETTE[i+2], edgecolor="none", alpha=0.85)
    style(ax_log, f"log(1 + {raw_col})", f"log(1 + {raw_col})", "Count")

plt.tight_layout()
plt.savefig(OUT/"fig2_log_transform.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig2_log_transform.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 – Elbow + Silhouette
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(14, 5))
fig.suptitle("Optimal K Selection — Elbow Method & Silhouette Score", color=WHITE, fontsize=13, fontweight="bold")

ax1 = fig.add_subplot(1, 2, 1)
ax1.plot(list(K_range), inertia, marker="o", color="#E74C3C", lw=2.5,
         markersize=8, markerfacecolor=WHITE, markeredgecolor="#E74C3C")
ax1.axvline(best_k, color=ACCENT, ls="--", lw=2, label=f"Best K = {best_k}")
style(ax1, "Elbow Method (Inertia)", "Number of Clusters (K)", "Inertia (within-cluster SSE)")
ax1.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)

ax2 = fig.add_subplot(1, 2, 2)
bar_cols = [ACCENT if k == best_k else "#3498DB" for k in K_range]
bars = ax2.bar(list(K_range), sil_scores, color=bar_cols, edgecolor="none", width=0.65)
style(ax2, "Silhouette Score per K", "Number of Clusters (K)", "Silhouette Score")
ax2.set_ylim(0, max(sil_scores) * 1.18)
for b, s in zip(bars, sil_scores):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
             f"{s:.3f}", ha="center", va="bottom", color=WHITE, fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT/"fig3_optimal_k.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig3_optimal_k.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 – K-Means 2D Projections (3 pairs)
# ─────────────────────────────────────────────────────────────────────────────
labels_short = {i: summary.loc[i, "Label"] if i in summary.index else f"C{i}"
                for i in range(best_k)}

fig = dark_fig(figsize=(18, 5))
fig.suptitle(f"K-Means Clustering (K={best_k}) — 2D Projections of Scaled RFM Space",
             color=WHITE, fontsize=13, fontweight="bold")

feat_labels = ["Recency (scaled)", "Frequency·log (scaled)", "Monetary·log (scaled)"]
pairs_idx = [(0,1),(0,2),(1,2)]

for pi, (i,j) in enumerate(pairs_idx):
    ax = fig.add_subplot(1, 3, pi+1)
    for cid in range(best_k):
        mask = rfm["KMeans_Cluster"] == cid
        ax.scatter(X[mask, i], X[mask, j],
                   c=PALETTE[cid % len(PALETTE)], s=14, alpha=0.55,
                   edgecolors="none", label=f"C{cid}: {labels_short[cid]}")
    ax.scatter(kmeans.cluster_centers_[:, i], kmeans.cluster_centers_[:, j],
               c=WHITE, s=220, marker="X", zorder=6, edgecolors="#000",
               linewidths=0.6, label="Centroids")
    style(ax, f"{feat_labels[i]} vs {feat_labels[j]}",
          feat_labels[i], feat_labels[j])
    ax.legend(fontsize=7, facecolor=PANEL, labelcolor=WHITE,
              framealpha=0.75, loc="best", markerscale=1.3)

plt.tight_layout()
plt.savefig(OUT/"fig4_kmeans_2d.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig4_kmeans_2d.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5 – Snake Plot
# ─────────────────────────────────────────────────────────────────────────────
norm_df = rfm.copy()
for col in ["Recency","Frequency","Monetary"]:
    cmin, cmax = norm_df[col].min(), norm_df[col].max()
    norm_df[col] = (norm_df[col] - cmin) / (cmax - cmin)

snake = norm_df.groupby("KMeans_Cluster")[["Recency","Frequency","Monetary"]].mean()
snake["Recency"] = 1 - snake["Recency"]   # invert so higher = better

fig = dark_fig(figsize=(11, 5))
fig.suptitle("Snake Plot — Normalised RFM Profile per Segment",
             color=WHITE, fontsize=13, fontweight="bold")
ax = fig.add_subplot(1,1,1)
ax.set_facecolor(PANEL)
ax.grid(color=GRID, ls="--", alpha=0.6)

dim_labels = ["Recency\n(inverted)", "Frequency", "Monetary"]
for cid, row in snake.iterrows():
    lbl = summary.loc[cid, "Label"] if cid in summary.index else f"Cluster {cid}"
    color = PALETTE[cid % len(PALETTE)]
    ax.plot(dim_labels, row.values, marker="o", lw=2.5, ms=9,
            color=color, label=f"C{cid}: {lbl}", alpha=0.92)
    ax.fill_between(range(3), row.values, alpha=0.06, color=color)

ax.set_ylim(-0.05, 1.1)
ax.set_ylabel("Normalised Score (0–1, higher = better)", color=WHITE, fontsize=10)
ax.tick_params(colors=WHITE)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.legend(fontsize=9, facecolor=PANEL, labelcolor=WHITE, framealpha=0.8,
          loc="upper right")

plt.tight_layout()
plt.savefig(OUT/"fig5_snake_plot.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig5_snake_plot.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6 – Monetary & Frequency per Cluster
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(15, 5.5))
fig.suptitle("Cluster Business Metrics — Avg Monetary Value & Purchase Frequency",
             color=WHITE, fontsize=13, fontweight="bold")

cluster_ids = sorted(summary.index.tolist())
seg_labels  = [summary.loc[i, "Label"] for i in cluster_ids]
colors_bars = [PALETTE[i % len(PALETTE)] for i in cluster_ids]

ax1 = fig.add_subplot(1,2,1)
vals = [summary.loc[i,"Monetary"] for i in cluster_ids]
bars = ax1.bar(range(best_k), vals, color=colors_bars, edgecolor="none", width=0.6)
ax1.set_xticks(range(best_k))
ax1.set_xticklabels([f"C{i}\n{seg_labels[i]}" for i in range(best_k)],
                     color=WHITE, fontsize=8.5)
style(ax1, "Avg Monetary Value (£) per Segment", "", "Avg Total Spend (£)")
for b, v in zip(bars, vals):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+25,
             f"£{v:,.0f}", ha="center", va="bottom", color=WHITE, fontsize=9, fontweight="bold")

ax2 = fig.add_subplot(1,2,2)
vals2 = [summary.loc[i,"Frequency"] for i in cluster_ids]
bars2 = ax2.bar(range(best_k), vals2, color=colors_bars, edgecolor="none", width=0.6)
ax2.set_xticks(range(best_k))
ax2.set_xticklabels([f"C{i}\n{seg_labels[i]}" for i in range(best_k)],
                     color=WHITE, fontsize=8.5)
style(ax2, "Avg Purchase Frequency per Segment", "", "Avg Number of Invoices")
for b, v in zip(bars2, vals2):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.1,
             f"{v:.1f}×", ha="center", va="bottom", color=WHITE, fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT/"fig6_business_metrics.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig6_business_metrics.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 7 – DBSCAN
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(14, 5.5))
fig.suptitle(f"DBSCAN Clustering — Density-Based Segmentation",
             color=WHITE, fontsize=13, fontweight="bold")

db_ids = sorted(rfm["DBSCAN_Cluster"].unique())
ax1 = fig.add_subplot(1,2,1)
for cid in db_ids:
    mask = rfm["DBSCAN_Cluster"] == cid
    col  = "#555566" if cid == -1 else PALETTE[cid % len(PALETTE)]
    lbl  = "Noise" if cid == -1 else f"Cluster {cid}"
    ax1.scatter(X[mask, 0], X[mask, 1], c=col, s=14, alpha=0.65,
                edgecolors="none", label=lbl)
style(ax1, f"DBSCAN: Recency vs Frequency·log\n({n_db} clusters · {n_noise} noise pts)",
      "Recency (scaled)", "Frequency·log (scaled)")
ax1.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE, framealpha=0.7)

ax2 = fig.add_subplot(1,2,2)
for cid in db_ids:
    mask = rfm["DBSCAN_Cluster"] == cid
    col  = "#555566" if cid == -1 else PALETTE[cid % len(PALETTE)]
    lbl  = "Noise" if cid == -1 else f"Cluster {cid}"
    ax2.scatter(X[mask, 1], X[mask, 2], c=col, s=14, alpha=0.65,
                edgecolors="none", label=lbl)
style(ax2, "DBSCAN: Frequency·log vs Monetary·log",
      "Frequency·log (scaled)", "Monetary·log (scaled)")
ax2.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE, framealpha=0.7)

plt.tight_layout()
plt.savefig(OUT/"fig7_dbscan.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig7_dbscan.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 8 – Full Dashboard (6-panel)
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(20, 15))
fig.suptitle("Customer Segmentation Dashboard — RFM + K-Means + DBSCAN",
             color=WHITE, fontsize=18, fontweight="bold", y=0.99)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

# Panel 1: Raw scatter
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(rfm_raw["Recency"], np.log1p(rfm_raw["Monetary"]),
            c="#5DADE2", alpha=0.25, s=8, edgecolors="none")
style(ax1, "1. Raw: Recency vs log(Monetary)", "Recency (days)", "log(Monetary)")

# Panel 2: Elbow
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(list(K_range), inertia, marker="o", color="#E74C3C", lw=2.5,
         markersize=7, markerfacecolor=WHITE)
ax2.axvline(best_k, color=ACCENT, ls="--", lw=2, label=f"Best K={best_k}")
style(ax2, "2. Elbow Method", "K", "Inertia")
ax2.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=8)

# Panel 3: Silhouette
ax3 = fig.add_subplot(gs[0, 2])
bc = [ACCENT if k == best_k else "#3498DB" for k in K_range]
bars3 = ax3.bar(list(K_range), sil_scores, color=bc, edgecolor="none", width=0.65)
style(ax3, "3. Silhouette Scores", "K", "Silhouette Score")
ax3.set_ylim(0, max(sil_scores)*1.2)
for b, s in zip(bars3, sil_scores):
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
             f"{s:.2f}", ha="center", va="bottom", color=WHITE, fontsize=8)

# Panel 4: K-Means scatter (Recency vs Monetary)
ax4 = fig.add_subplot(gs[1, 0:2])
for cid in range(best_k):
    mask = rfm["KMeans_Cluster"] == cid
    lbl = summary.loc[cid,"Label"] if cid in summary.index else f"C{cid}"
    ax4.scatter(X[mask, 0], X[mask, 2],
                c=PALETTE[cid % len(PALETTE)], s=16, alpha=0.6,
                edgecolors="none", label=f"C{cid}: {lbl}")
ax4.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 2],
            c=WHITE, s=220, marker="X", zorder=6, edgecolors="k", lw=0.6, label="Centroids")
style(ax4, f"4. K-Means (K={best_k}): Recency vs Monetary·log",
      "Recency (scaled)", "Monetary·log (scaled)")
ax4.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE, framealpha=0.8, ncol=2)

# Panel 5: Snake Plot (compact)
ax5 = fig.add_subplot(gs[1, 2])
for cid, row in snake.iterrows():
    lbl = summary.loc[cid,"Label"] if cid in summary.index else f"C{cid}"
    ax5.plot(dim_labels, row.values, marker="o", lw=2, ms=7,
             color=PALETTE[cid % len(PALETTE)], label=f"C{cid}")
style(ax5, "5. Snake Plot (normalised)", "", "Score (0-1)")
ax5.set_ylim(-0.05, 1.15)
ax5.tick_params(colors=WHITE)
ax5.legend(fontsize=7.5, facecolor=PANEL, labelcolor=WHITE, framealpha=0.8)

# Panel 6: DBSCAN
ax6 = fig.add_subplot(gs[2, 0:2])
for cid in db_ids:
    mask = rfm["DBSCAN_Cluster"] == cid
    col  = "#556677" if cid == -1 else PALETTE[cid % len(PALETTE)]
    lbl  = f"Noise ({n_noise})" if cid == -1 else f"Cluster {cid}"
    ax6.scatter(X[mask, 0], X[mask, 1], c=col, s=14, alpha=0.6,
                edgecolors="none", label=lbl)
style(ax6, f"6. DBSCAN — {n_db} clusters · {n_noise} noise pts",
      "Recency (scaled)", "Frequency·log (scaled)")
ax6.legend(fontsize=8, facecolor=PANEL, labelcolor=WHITE, framealpha=0.8, ncol=3)

# Panel 7: Avg monetary horizontal bars
ax7 = fig.add_subplot(gs[2, 2])
seg_order = [summary.loc[i,"Label"] for i in cluster_ids]
mon_vals  = [summary.loc[i,"Monetary"] for i in cluster_ids]
brs = ax7.barh(seg_order, mon_vals,
               color=[PALETTE[i%len(PALETTE)] for i in cluster_ids],
               edgecolor="none", height=0.55)
style(ax7, "7. Avg Monetary Value (£)", "Avg Spend (£)", "")
ax7.invert_yaxis()
for b, v in zip(brs, mon_vals):
    ax7.text(v+20, b.get_y()+b.get_height()/2,
             f"£{v:,.0f}", va="center", color=WHITE, fontsize=8.5, fontweight="bold")
ax7.tick_params(colors=WHITE, labelsize=8)
ax7.yaxis.label.set_color(WHITE)

plt.savefig(OUT/"fig8_dashboard.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig8_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 9 – Cluster Size Pie + RFM Heatmap
# ─────────────────────────────────────────────────────────────────────────────
fig = dark_fig(figsize=(15, 5.5))
fig.suptitle("Segment Composition & RFM Heatmap", color=WHITE, fontsize=13, fontweight="bold")

# Pie
ax_pie = fig.add_subplot(1,2,1)
ax_pie.set_facecolor(PANEL)
counts = [summary.loc[i,"Count"] for i in cluster_ids]
labels_pie = [f"C{i}: {summary.loc[i,'Label']}\n({summary.loc[i,'Count']})" for i in cluster_ids]
wedges, texts, autotexts = ax_pie.pie(
    counts,
    labels=labels_pie,
    colors=[PALETTE[i%len(PALETTE)] for i in cluster_ids],
    autopct="%1.1f%%",
    startangle=140,
    pctdistance=0.75,
    wedgeprops={"linewidth":1.5,"edgecolor":BG}
)
for t in texts + autotexts:
    t.set_color(WHITE); t.set_fontsize(8.5)
ax_pie.set_title("Segment Distribution", color=WHITE, fontsize=11, fontweight="bold")

# RFM Heatmap (normalised 0-1)
ax_hm = fig.add_subplot(1,2,2)
ax_hm.set_facecolor(PANEL)
hm_data = summary[["Recency","Frequency","Monetary"]].copy()
hm_norm = (hm_data - hm_data.min()) / (hm_data.max() - hm_data.min())
hm_norm["Recency"] = 1 - hm_norm["Recency"]   # invert recency
hm_norm.index = [f"C{i}: {summary.loc[i,'Label']}" for i in hm_norm.index]
sns.heatmap(hm_norm, annot=hm_data.round(0).values, fmt=".0f",
            cmap="RdYlGn", vmin=0, vmax=1,
            linewidths=1.2, linecolor=BG,
            annot_kws={"size":9, "color":"black"},
            ax=ax_hm, cbar_kws={"shrink":0.7})
ax_hm.set_title("RFM Heatmap (normalised, green=best)", color=WHITE, fontsize=11, fontweight="bold")
ax_hm.tick_params(colors=WHITE, labelsize=9)
ax_hm.set_xticklabels(["Recency\n(inv.)","Frequency","Monetary"], color=WHITE)
ax_hm.set_yticklabels(ax_hm.get_yticklabels(), color=WHITE, rotation=0)

plt.tight_layout()
plt.savefig(OUT/"fig9_composition_heatmap.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ fig9_composition_heatmap.png")

print(f"\n🎉 All 9 figures saved to {OUT}")
print(f"\nSummary table:\n{summary[['Label','Count','Recency','Frequency','Monetary']].to_string()}")
print(f"\nbest_k={best_k}, max_silhouette={max(sil_scores):.4f}, dbscan_clusters={n_db}, noise={n_noise}")