import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
d = json.load(open("/home/claude/figs/calib.json"))
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})
def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)

# ---- Figure 1: smiles
names = {"1w": "1 week", "3m": "3 months", "1y": "1 year", "5y": "5 years"}
fig, axes = plt.subplots(2, 2, figsize=(9, 6.6))
for ax, t in zip(axes.flat, names):
    i = d["tenors"].index(t)
    c = d["b1.0_curves"][i]
    ax.plot(c["K"], c["vol"], color=BLUE, lw=2, label="SABR fit, β = 1", zorder=2)
    ax.scatter(d["K"][i], d["vol"][i], s=48, color=INK, edgecolor="white", linewidth=1.5, zorder=3, label="Market quotes")
    ax.axvline(d["F"][i], color="#bdbdbd", lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_title(names[t], loc="left")
    ax.text(0.98, 0.95, f"RMSE {d['b1.0_rmse'][i]:.2f} bp", transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=10)
    ax.text(d["F"][i], ax.get_ylim()[1], " forward", color=INK2, fontsize=9, va="top", ha="left")
    ax.set_xlabel("Strike (EUR/USD)"); ax.set_ylabel("Implied vol (%)")
    style(ax)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("/home/claude/out2/assets/sabr_fitted_smiles.png", dpi=200, facecolor="white")

# ---- Figure 2: rho and nu term structures
T = np.array(d["T"]); labs = d["tenors"]
show = ["on", "1w", "1m", "3m", "1y", "5y"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
for key, col, ls, lab in (("b1.0", BLUE, "-", "β = 1"), ("b0.5", ORANGE, (0, (5, 3)), "β = 0.5")):
    rho = [x["rho"] for x in d[key]]; nu = [x["nu"] for x in d[key]]
    a1.plot(T, rho, color=col, lw=2, ls=ls, marker="o", ms=4, label=lab)
    a1.text(T[-1] * 1.18, rho[-1], lab, color=INK, va="center", fontsize=10)
    a2.plot(T, nu, color=col, lw=2, ls=ls, marker="o", ms=4, label=lab)
a1.axhline(0, color="#bdbdbd", lw=1)
a1.set_title("ρ (skew): depends on β", loc="left"); a1.set_ylabel("ρ")
a2.set_title("ν (vol of vol): the same for both β", loc="left"); a2.set_ylabel("ν (log scale)")
a2.set_yscale("log"); a2.set_yticks([0.3, 1, 3, 10]); a2.set_yticklabels(["0.3", "1", "3", "10"]); a2.yaxis.set_minor_locator(NullLocator())
for ax in (a1, a2):
    ax.set_xscale("log"); ax.set_xlim(T[0] * 0.7, T[-1] * 1.9)
    ax.xaxis.set_major_locator(FixedLocator([T[labs.index(s)] for s in show]))
    ax.xaxis.set_major_formatter(FixedFormatter(show)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Expiry (log scale)"); style(ax)
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig("/home/claude/out2/assets/sabr_rho_nu_term_structure.png", dpi=200, facecolor="white")
print("ok")
