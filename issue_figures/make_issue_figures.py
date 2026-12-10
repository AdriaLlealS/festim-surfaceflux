"""Figures of the FESTIM issue (ISSUE.md), as PNG files in issue_figures/.

usage: python issue_figures/make_issue_figures.py   (from the repository root; reads results/)

- fig_1d_decomposition.png: outlet of the 1D slab without and with the volume sink,
  SurfaceFlux = consistent flux + accumulation in the share + sink in the share.
- monoblock_flux.pdf: coolant flux of the simplified monoblock, without and with the
  pipe extrusion, against the published curve. monoblock.tex puts it next to a sketch of
  the geometry; the commands to build monoblock.png are in its header.
"""

from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "issue_figures"
REMI = ROOT / "monoblock" / "reference" / "delaporte-mathurin2024_instant_recomb_derived_quantities.csv"

SF, EXACT, PILING, SINK, INK, GREY = (
    "#257de0", "#f47230", "#00a383", "#d99a00", "#191919", "#8c8c8c")
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "font.family": "serif", "mathtext.fontset": "cm", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})


def rate(t, y):
    """Backward difference from an empty state at t = 0, as the backward Euler solver."""
    return np.diff(np.r_[0.0, y]) / np.diff(np.r_[0.0, t])


# --------------------------------------------------------------- 1D decomposition
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (name, title) in zip(axes, (
        ("case_1d_recomb_nosink_50.csv", "(a) 1D slab, outlet, no sink"),
        ("case_1d_recomb_sink_50.csv", "(b) 1D slab, outlet, with a volume sink"))):
    d = pd.read_csv(RES / name)
    piling = rate(d.t, d.wall_inventory_outlet)
    sink = d.wall_sink_outlet if "wall_sink_outlet" in d else 0.0 * d.t
    ax.plot(d.t, d.exported_outlet, color=SF, lw=2.6, label="SurfaceFlux")
    ax.plot(d.t, d.exact_outlet, color=EXACT, label=r"consistent flux ($K_r c^2$)")
    ax.plot(d.t, piling, color=PILING, lw=1.2, label="accumulation in the share")
    if "wall_sink_outlet" in d:
        ax.plot(d.t, sink, color=SINK, lw=1.2, label="sink in the share")
    ax.plot(d.t, d.exact_outlet + piling + sink, color=INK, lw=1.0, ls=(0, (4, 3)),
            label="consistent + accumulation + sink")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-1)
    ax.set_xlim(1e-2, 200)
    ax.set_xlabel("$t$")
    ax.set_title(title, loc="left")
    closure = np.abs(d.exported_outlet - (d.exact_outlet + piling + sink)).max()
    print(f"{name}: max |SF - (consistent + accumulation + sink)| = {closure:.1e}")
axes[0].set_ylabel("outflow")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center")
fig.tight_layout(w_pad=1.5, rect=(0, 0.13, 1, 1))
fig.savefig(OUT / "fig_1d_decomposition.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------- monoblock coolant flux
fig, ax = plt.subplots(figsize=(4.3, 3.3))
if REMI.exists():
    r = pd.read_csv(REMI)
    ax.plot(r["t(s)"], -4.0 * r["Flux surface 10: solute"], color=GREY, lw=2.6, alpha=0.8)
for case, ls in (("nostub", "-"), ("stub", "--")):
    f = RES / "monoblock" / case / "timeseries.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f)
    ax.plot(d.t, d.sf_coolant, color=SF, ls=ls)
    ax.plot(d.t, d.exact_coolant, color=EXACT, ls=ls)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-1, 1e9)
ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
ax.set_xlim(1e2, 1.2e7)
ax.set_xlabel("$t$ (s)")
ax.set_ylabel("permeation to the coolant (H/s)")
key = [plt.Line2D([], [], color=GREY, lw=2.6, alpha=0.8,
                  label="Delaporte-Mathurin et al. 2024, Fig. 7"),
       plt.Line2D([], [], color=SF, label="SurfaceFlux"),
       plt.Line2D([], [], color=EXACT, label="consistent flux"),
       plt.Line2D([], [], color=INK, lw=1.0, label="slab, no extrusion"),
       plt.Line2D([], [], color=INK, lw=1.0, ls="--", label="slab, with extrusion")]
ax.legend(handles=key, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2),
          ncol=2, fontsize=7.5, columnspacing=1.5)
fig.savefig(OUT / "monoblock_flux.pdf")
plt.close(fig)
print("written to", OUT)
