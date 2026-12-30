"""Generate publication-grade Figure 4: Cluster concentration and review-rate bounds."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "artifacts" / "cluster_counts"
OUT_PDF = REPO / "artifacts" / "figures" / "fig4_cluster_workload.pdf"

# Load verified privacy-safe (n, f) counts CSVs
def load_and_compute(fname, expected):
    n, f = np.loadtxt(DOCS / fname, delimiter=",", skiprows=1, dtype=np.int64, unpack=True)
    K, N, F = len(n), int(n.sum()), int(f.sum())
    assert (K, N, F) == expected, f"Mismatch: {(K, N, F)} vs {expected}"
    p = F / N
    f_desc = np.sort(f)[::-1]
    cum_share = np.cumsum(f_desc) / F * 100.0

    # Exact recompute_cluster_bounds.py seed=2027 bootstrap (10,000 draws)
    rng = np.random.default_rng(2027)
    samples = np.empty(10000, dtype=np.float64)
    for bi in range(10000):
        j = rng.integers(K, size=K)
        samples[bi] = f[j].sum() / n[j].sum()
    cl_lo, cl_med, cl_hi = np.quantile(samples, [0.025, 0.5, 0.975]) * 100.0

    rng_iid = np.random.default_rng(2027)
    iid_lo, iid_hi = np.quantile(rng_iid.binomial(N, p, 10000) / N, [0.025, 0.975]) * 100.0

    ratio = (cl_hi - cl_lo) / (iid_hi - iid_lo)
    return {
        "K": K, "N": N, "F": F,
        "p_pct": p * 100.0,
        "nonzero": int((f > 0).sum()),
        "cum_share": cum_share,
        "cl_lo": cl_lo, "cl_med": cl_med, "cl_hi": cl_hi,
        "iid_lo": iid_lo, "iid_hi": iid_hi,
        "ratio": ratio,
    }

conf = load_and_compute("confirmation_cluster_counts.csv", (8079, 43578, 560))
hist = load_and_compute("holdout_cluster_counts.csv", (9784, 48420, 668))

print("CONF:", {k: round(v, 4) if isinstance(v, float) else v for k, v in conf.items() if k != "cum_share"})
print("HIST:", {k: round(v, 4) if isinstance(v, float) else v for k, v in hist.items() if k != "cum_share"})
print("CONF top1/5/10:", conf["cum_share"][0], conf["cum_share"][4], conf["cum_share"][9])
print("HIST top1/5/10:", hist["cum_share"][0], hist["cum_share"][4], hist["cum_share"][9])

# Match paper TikZ palette & crisp sans-serif style
SLATE_DARK = "#1E293B"
SLATE_MID = "#475569"
SLATE_LIGHT = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEAL_DARK = "#0F766E"
TEAL_SOFT = "#99F6E4"
AMBER_DARK = "#B45309"
AMBER_SOFT = "#FDE68A"
BLUE_DARK = "#1D4ED8"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "axes.edgecolor": SLATE_MID,
    "axes.linewidth": 0.65,
    "axes.labelcolor": SLATE_DARK,
    "xtick.color": SLATE_DARK,
    "ytick.color": SLATE_DARK,
    "text.color": SLATE_DARK,
    "pdf.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(5.2, 2.15), dpi=300,
    gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28}
)

# ============================================================================
# Panel (a): Cumulative share of review flags across Top-k flagged clusters
# ============================================================================
k_max = 50
ks = np.arange(1, k_max + 1)

ax1.plot(ks, conf["cum_share"][:k_max], color=AMBER_DARK, linewidth=1.6,
         linestyle="-", label=r"$\mathcal{D}_{\mathrm{conf}}$ (Confirm.)", zorder=3)
ax1.plot(ks, hist["cum_share"][:k_max], color=TEAL_DARK, linewidth=1.6,
         linestyle="--", label=r"$\mathcal{D}_{\mathrm{hist}}$ (Holdout)", zorder=3)

# Highlight Top-1 and Top-5 points
for idx in (0, 4):
    ax1.scatter([idx + 1], [conf["cum_share"][idx]], color=AMBER_DARK, s=20, zorder=4, edgecolors="white", linewidths=0.5)
    ax1.scatter([idx + 1], [hist["cum_share"][idx]], color=TEAL_DARK, marker="s", s=18, zorder=4, edgecolors="white", linewidths=0.5)

# Subtle vertical guide at k=5
ax1.axvline(5, color=SLATE_LIGHT, linestyle=":", linewidth=0.8, zorder=1)

# Clean non-overlapping direct annotations (exact 2-decimal percentages matching prose)
ax1.annotate(
    f"Top 5: {conf['cum_share'][4]:.2f}%",
    xy=(5, conf["cum_share"][4]), xytext=(2.2, 81.5),
    fontsize=6.3, fontweight="bold", color=AMBER_DARK,
    arrowprops=dict(arrowstyle="-", color=AMBER_DARK, lw=0.65, shrinkA=1, shrinkB=2)
)
ax1.annotate(
    f"Top 5: {hist['cum_share'][4]:.2f}%",
    xy=(5, hist["cum_share"][4]), xytext=(14.5, 48.0),
    fontsize=6.3, fontweight="bold", color=TEAL_DARK,
    arrowprops=dict(arrowstyle="-", color=TEAL_DARK, lw=0.65, shrinkA=1, shrinkB=2)
)
ax1.annotate(
    f"Top 1: {conf['cum_share'][0]:.2f}%",
    xy=(1, conf["cum_share"][0]), xytext=(9.5, 33.0),
    fontsize=6.3, color=AMBER_DARK,
    arrowprops=dict(arrowstyle="-", color=AMBER_DARK, lw=0.6, shrinkA=1, shrinkB=2)
)
ax1.annotate(
    f"Top 1: {hist['cum_share'][0]:.2f}%",
    xy=(1, hist["cum_share"][0]), xytext=(6.5, 7.5),
    fontsize=6.3, color=TEAL_DARK,
    arrowprops=dict(arrowstyle="-", color=TEAL_DARK, lw=0.6, shrinkA=1, shrinkB=2)
)

ax1.set_xlim(0, k_max + 1)
ax1.set_ylim(0, 100)
ax1.set_xticks([1, 10, 20, 30, 40, 50])
ax1.set_yticks([0, 25, 50, 75, 100])
ax1.set_xlabel("Cluster rank $k$ (by flag count $f_i$)", fontsize=7.3, labelpad=3)
ax1.set_ylabel("Cumulative share of flags (%)", fontsize=7.3, labelpad=3)
ax1.grid(axis="y", color=GRID_COLOR, linewidth=0.5, linestyle="-", zorder=0)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), frameon=True, facecolor="white",
           edgecolor=GRID_COLOR, fontsize=6.1, handlelength=1.6, borderpad=0.32, labelspacing=0.25)
ax1.text(0.0, 1.05, "(a) Flag concentration in top clusters", transform=ax1.transAxes,
         fontsize=7.5, fontweight="bold", color=SLATE_DARK, ha="left", va="bottom")

# ============================================================================
# Panel (b): Whole-cluster vs. naive i.i.d. 95% confidence intervals
# ============================================================================
# Y positions: 2 groups (Holdout bottom, Confirmation top)
y_conf_cl, y_conf_iid = 2.30, 1.78
y_hist_cl, y_hist_iid = 0.85, 0.33

def draw_ci_bar(ax, y, lo, hi, point, color, lw_bar, cap_h, marker="o", ms=4.2, label_txt=None, label_color=None):
    ax.plot([lo, hi], [y, y], color=color, linewidth=lw_bar, solid_capstyle="butt", zorder=3)
    ax.plot([lo, lo], [y - cap_h, y + cap_h], color=color, linewidth=1.0, zorder=3)
    ax.plot([hi, hi], [y - cap_h, y + cap_h], color=color, linewidth=1.0, zorder=3)
    if point is not None:
        ax.scatter([point], [y], color=color, marker=marker, s=ms**2, zorder=5,
                   edgecolors="white", linewidths=0.6)
    if label_txt:
        ax.text(hi + 0.06, y, label_txt, fontsize=6.1, color=label_color or color,
                va="center", ha="left")

# Confirmation group
draw_ci_bar(ax2, y_conf_cl, conf["cl_lo"], conf["cl_hi"], conf["p_pct"],
            AMBER_DARK, lw_bar=3.2, cap_h=0.10, marker="o", ms=4.6,
            label_txt=f"{conf['cl_lo']:.2f}–{conf['cl_hi']:.2f}%", label_color=AMBER_DARK)
draw_ci_bar(ax2, y_conf_iid, conf["iid_lo"], conf["iid_hi"], conf["p_pct"],
            SLATE_MID, lw_bar=1.8, cap_h=0.075, marker="o", ms=3.4,
            label_txt=f"{conf['iid_lo']:.2f}–{conf['iid_hi']:.2f}%", label_color=SLATE_MID)

# Holdout group
draw_ci_bar(ax2, y_hist_cl, hist["cl_lo"], hist["cl_hi"], hist["p_pct"],
            TEAL_DARK, lw_bar=3.2, cap_h=0.10, marker="s", ms=4.4,
            label_txt=f"{hist['cl_lo']:.2f}–{hist['cl_hi']:.2f}%", label_color=TEAL_DARK)
draw_ci_bar(ax2, y_hist_iid, hist["iid_lo"], hist["iid_hi"], hist["p_pct"],
            SLATE_MID, lw_bar=1.8, cap_h=0.075, marker="s", ms=3.2,
            label_txt=f"{hist['iid_lo']:.2f}–{hist['iid_hi']:.2f}%", label_color=SLATE_MID)

# Subtle separator between the two splits
ax2.axhline(1.31, color=GRID_COLOR, linewidth=0.7, linestyle="-", zorder=1)

# Direct width-multiplier callout badges
ax2.text(conf["cl_lo"], y_conf_cl + 0.19,
         r"$\mathcal{D}_{\mathrm{conf}}$ (pooled 1.29%)" + f"  ·  {conf['ratio']:.1f}× wider",
         fontsize=6.4, fontweight="bold", color=AMBER_DARK, ha="left", va="bottom")
ax2.text(hist["cl_lo"], y_hist_cl + 0.19,
         r"$\mathcal{D}_{\mathrm{hist}}$ (pooled 1.38%)" + f"  ·  {hist['ratio']:.1f}× wider",
         fontsize=6.4, fontweight="bold", color=TEAL_DARK, ha="left", va="bottom")

ax2.set_yticks([y_conf_cl, y_conf_iid, y_hist_cl, y_hist_iid])
ax2.set_yticklabels(["Cluster", "i.i.d.", "Cluster", "i.i.d."], fontsize=6.7)
ax2.set_xlim(0.45, 3.15)
ax2.set_ylim(-0.05, 2.82)
ax2.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax2.set_xlabel("Offline review rate (%)", fontsize=7.3, labelpad=3)
ax2.grid(axis="x", color=GRID_COLOR, linewidth=0.5, linestyle="-", zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.text(0.0, 1.05, "(b) 95% review-rate intervals", transform=ax2.transAxes,
         fontsize=7.5, fontweight="bold", color=SLATE_DARK, ha="left", va="bottom")

fig.subplots_adjust(left=0.09, right=0.985, top=0.87, bottom=0.19)
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PDF, format="pdf", metadata={"CreationDate": None})
print("Saved", OUT_PDF.relative_to(REPO))
