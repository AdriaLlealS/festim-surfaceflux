"""Figures of the report (report/figures/*.pdf) and the numbers quoted in its text.

usage: python report/make_figures.py [--paper]   (from the repository root; reads results/)
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# --paper: journal wording, written to paper/figures (default: the report)
PAPER = "--paper" in sys.argv
OUT = ROOT / ("paper" if PAPER else "report") / "figures"
L_SF = "gradient flux" if PAPER else "SurfaceFlux"
L_EX = "consistent flux" if PAPER else "exact"
L_REF = "Delaporte-Mathurin et al. 2024" if PAPER else "paper, Fig. 7 (FESTIM 0.10 SurfaceFlux)"
OUT.mkdir(parents=True, exist_ok=True)
REMI = ROOT / "monoblock" / "reference" / "delaporte-mathurin2024_instant_recomb_derived_quantities.csv"

SF, EXACT, PILING, SINK, READING, INK, GREY = (
    "#257de0", "#f47230", "#00a383", "#d99a00", "#6a4ce2", "#191919", "#8c8c8c")
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "font.family": "serif", "mathtext.fontset": "cm", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
T_MIN = 1e-2  # toy cases: before this the front is inside the first cell


def rate(t, y):
    """Backward difference from an empty state at t = 0, as the backward Euler solver."""
    return np.diff(np.r_[0.0, y]) / np.diff(np.r_[0.0, t])


def toy(name):
    return pd.read_csv(RES / name)


def parts(d, w):
    """2D/3D, decompose.py: SurfaceFlux = exact + piling up + reading error + corner."""
    piling = rate(d.t, d[f"share_inventory_{w}"])
    bc = d[f"share_bc_{w}"] if f"share_bc_{w}" in d else 0.0 * d.t
    reading = sum(d[f"reading_{p}_{w}"] for p in ("jump", "side", "split"))
    corner = d[f"share_residual_{w}"] + bc - d[f"exact_{w}"]
    return piling, reading, corner


WALLS = {1: ("plasma", ["outlet"]), 2: ("top", ["right", "bottom", "left"]),
         3: ("top", ["gap_x", "gap_y", "bottom", "sym_x", "sym_y"])}


def toy_residual(d, dim, method):
    plasma, outs = WALLS[dim]
    sink = d["sink"] if "sink" in d else 0.0
    gap = -d[f"{method}_{plasma}"] - sum(d[f"{method}_{w}"] for w in outs) - rate(d.t, d.inventory) - sink
    return gap / -d[f"exact_{plasma}"]


def monoblock(case):
    f = RES / "monoblock" / case / "timeseries.csv"
    return pd.read_csv(f) if f.exists() else None


def monoblock_residual(d, method):
    faces = [c[len(method) + 1:] for c in d.columns if c.startswith(f"{method}_")]
    out = sum(d[f"{method}_{k}"] for k in faces if k != "plasma")
    return (-d[f"{method}_plasma"] - out - rate(d.t, d.inventory)) / -d["exact_plasma"]


def logx(ax, xlabel="$t$"):
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)


def label(ax, letter):
    ax.set_title(f"({letter}) {ax.get_title(loc='left')}", loc="left")


numbers = []


def note(text):
    numbers.append(text)
    print(text)


# ------------------------------------------------------------------ Fig. 1: introduction
nostub, stub = monoblock("nostub"), monoblock("stub")
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6))
ax = axes[0]
if REMI.exists():
    r = pd.read_csv(REMI)
    flux = -4.0 * r["Flux surface 10: solute"]  # quarter model, outflow < 0 in the CSV
    ax.plot(r["t(s)"], flux, color=GREY, lw=2.4, alpha=0.8,
            label=L_REF)
    i = flux.idxmax()
    note(f"Remi CSV coolant peak {flux[i]:.3g} H/s at {r['t(s)'][i]:.3g} s, "
         f"end {flux.iloc[-1]:.3g}")
for d, ls, what in ((nostub, "-", "no extrusion"), (stub, "--", "with extrusion")):
    if d is None:
        continue
    ax.plot(d.t, d.sf_coolant, color=SF, ls=ls, label=f"slab, {what}: {L_SF}")
    ax.plot(d.t, d.exact_coolant, color=EXACT, ls=ls, label=f"slab, {what}: {L_EX}")
    i = d.sf_coolant.idxmax()
    note(f"slab {what}: SF coolant peak {d.sf_coolant[i]:.3g} H/s at {d.t[i]:.3g} s, exact there "
         f"{d.exact_coolant[i]:.3g}; end SF {d.sf_coolant.iloc[-1]:.3g} exact {d.exact_coolant.iloc[-1]:.3g}; "
         f"exact monotone: {bool(np.all(np.diff(d.exact_coolant) >= -1e-9 * d.exact_coolant.abs().max()))}")
ax.set_yscale("log")
ax.set_ylim(1e-1, 1e9)
ax.set_xlim(1e2, 1.2e7)
logx(ax, "$t$ (s)")
ax.set_ylabel("permeation to the coolant (H/s)")
ax.set_title("monoblock: coolant", loc="left")
label(ax, "a")

ax = axes[1]
d = toy("case_1d_recomb_nosink_50.csv")
ax.plot(d.t, d.exported_outlet, color=SF, label=L_SF)
ax.plot(d.t, d.exact_outlet, color=EXACT, label=L_EX + r" ($K_r c^2$)")
ax.set_yscale("log")
ax.set_ylim(1e-7, 1e-1)
ax.set_xlim(1e-2, 200)
logx(ax)
ax.set_ylabel("outflow")
ax.set_title("1D slab: outlet", loc="left")
label(ax, "b")
i = d.exported_outlet.idxmax()
note(f"1D 50 cells recomb nosink: SF peak {d.exported_outlet[i]:.3g} at t={d.t[i]:.3g}, exact there "
     f"{d.exact_outlet[i]:.3g}, steady {d.exact_outlet.iloc[-1]:.4g}; peak/steady {d.exported_outlet[i] / d.exact_outlet.iloc[-1]:.3g}")

ax = axes[2]
if nostub is not None:
    for method, color, name in (("sf", SF, L_SF), ("exact", EXACT, L_EX)):
        res = monoblock_residual(nostub, method)
        ax.plot(nostub.t, np.abs(res), color=color, label=f"{name} on every face")
        note(f"slab nostub balance {name}: max |res| {np.abs(res).max():.2g} (t={nostub.t[np.abs(res).idxmax()]:.3g}), "
             f"end {res.iloc[-1]:.2g}")
    if stub is not None:
        for method in ("sf", "exact"):
            res = monoblock_residual(stub, method)
            note(f"slab stub balance {method}: max |res| {np.abs(res).max():.2g}, end {res.iloc[-1]:.2g}")
ax.set_yscale("log")
ax.set_ylim(1e-12, 1)
ax.set_xlim(1e2, 1.2e7)
logx(ax, "$t$ (s)")
ax.set_ylabel("|balance residual| / absorbed")
ax.set_title("monoblock: particle balance", loc="left")
label(ax, "c")
key = [plt.Line2D([], [], color=GREY, lw=2.4, alpha=0.8, label=L_REF),
       plt.Line2D([], [], color=SF, label=L_SF), plt.Line2D([], [], color=EXACT, label=L_EX),
       plt.Line2D([], [], color=INK, lw=1.0, label="slab, no extrusion"),
       plt.Line2D([], [], color=INK, lw=1.0, ls="--", label="slab, with extrusion")]
fig.legend(handles=key, frameon=False, ncol=5, loc="lower center", fontsize=7)
fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "fig_intro.pdf")
plt.close(fig)

# ------------------------------------------------------------- Fig. 2: 1D decomposition
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4))
for ax, (name, title, letter) in zip(axes[:2], (
        ("case_1d_recomb_nosink_50.csv", "1D outlet, no sink", "a"),
        ("case_1d_recomb_sink_50.csv", "1D outlet, with sink", "b"))):
    d = toy(name)
    piling = rate(d.t, d.wall_inventory_outlet)
    sink = d.wall_sink_outlet if "wall_sink_outlet" in d else 0.0 * d.t
    ax.plot(d.t, d.exported_outlet, color=SF, lw=2.4, label=L_SF)
    ax.plot(d.t, d.exact_outlet, color=EXACT, label=L_EX)
    ax.plot(d.t, piling, color=PILING, lw=1.2, label="H piling up in the share")
    if "wall_sink_outlet" in d:
        ax.plot(d.t, sink, color=SINK, lw=1.2, label="sink in the share")
    ax.plot(d.t, d.exact_outlet + piling + sink, color=INK, lw=1.0, ls=(0, (4, 3)),
            label="sum of the terms")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-1)
    ax.set_xlim(1e-2, 200)
    logx(ax)
    ax.set_title(title, loc="left")
    label(ax, letter)
    closure = np.abs(d.exported_outlet - (d.exact_outlet + piling + sink)).max() / d.exported_outlet.abs().max()
    note(f"{name}: closure SF-(exact+piling+sink) {closure:.1e}; end SF {d.exported_outlet.iloc[-1]:.4g} "
         f"exact {d.exact_outlet.iloc[-1]:.4g} sink share {sink.iloc[-1]:.4g}")
axes[0].set_ylabel("outflow")
handles, labels = axes[1].get_legend_handles_labels()
ax = axes[2]
for name, ls, what in (("case_1d_recomb_nosink_50.csv", "-", "no sink"),
                       ("case_1d_recomb_sink_50.csv", "--", "with sink")):
    d = toy(name)
    for method, color, m in (("exported", SF, L_SF), ("exact", EXACT, L_EX)):
        res = toy_residual(d, 1, method)
        ax.plot(d.t, np.abs(res), color=color, ls=ls, label=f"{m}, {what}")
        late = d.t >= T_MIN
        note(f"1D balance {what} {m}: max |res| (t>=0.01) {np.abs(res[late]).max():.2g}, end {res.iloc[-1]:.2g}")
ax.set_yscale("log")
ax.set_xlim(1e-2, 200)
ax.set_ylim(1e-12, 1)
logx(ax)
ax.set_ylabel("balance residual / absorbed")
ax.set_title("1D particle balance", loc="left")
ax.legend(frameon=False, fontsize=6.3, loc="lower left")
label(ax, "c")
fig.legend(handles, labels, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.36, -0.06))
fig.tight_layout(w_pad=1.0, rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig_1d.pdf")
plt.close(fig)

# ------------------------------------------------------ Fig. 3: 2D/3D decomposition
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True)
for ax, (name, w, title, scale, letter) in zip(axes.flat, (
        ("case_2d_recomb_32.csv", "bottom", r"2D, $32^2$: bottom ($K_r c^2$)", "log", "a"),
        ("case_2d_recomb_32.csv", "left", r"2D, $32^2$: left (zero flux)", "symlog", "b"),
        ("case_3d_recomb_16.csv", "bottom", r"3D, $16^3$: bottom ($K_r c^2$)", "log", "c"),
        ("case_3d_recomb_16.csv", "sym_x", r"3D, $16^3$: $x = 0$ (zero flux)", "symlog", "d"))):
    d = toy(name)
    piling, reading, corner = parts(d, w)
    ax.plot(d.t, d[f"exported_{w}"], color=SF, lw=2.4, label=L_SF)
    ax.plot(d.t, d[f"exact_{w}"], color=EXACT, label=L_EX)
    ax.plot(d.t, piling, color=PILING, lw=1.2, label="H piling up in the share")
    ax.plot(d.t, reading, color=READING, lw=1.2, label="reading error")
    ax.plot(d.t, d[f"exact_{w}"] + piling + reading + corner, color=INK, lw=1.0, ls=(0, (4, 3)),
            label="sum of the terms")
    if scale == "log":
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 1e-1)
    else:
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_ylim(-1, 1)
    ax.set_xlim(1e-2, 200)
    ax.set_xscale("log")
    ax.set_title(title, loc="left")
    label(ax, letter)
    for t in (0.01, 0.1, 4.0, 200.0):
        i = int(np.argmin(np.abs(d.t - t)))
        note(f"{name} {w} t={d.t[i]:.3g}: SF {d[f'exported_{w}'][i]:.3g} exact {d[f'exact_{w}'][i]:.3g} "
             f"piling {piling[i]:.3g} reading {reading[i]:.3g} corner {corner[i]:.1g}")
for ax in axes[1]:
    ax.set_xlabel("$t$")
for ax in axes[:, 0]:
    ax.set_ylabel("outflow")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=5, loc="lower center")
fig.tight_layout(h_pad=1.2, w_pad=1.0, rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "fig_2d3d_parts.pdf")
plt.close(fig)

# ---------------------------------------------------------- Fig. 4: 2D/3D balances
fig, ax = plt.subplots(figsize=(6.2, 2.5))
for name, dim, color, ls, what in (
        ("case_2d_recomb_32.csv", 2, SF, "-", r"2D, $K_r c^2$ outlet"),
        ("case_2d_zero_32.csv", 2, SF, ":", "2D, $c = 0$ outlet"),
        ("case_3d_recomb_16.csv", 3, "#0f4f9c", "-", r"3D, $K_r c^2$ outlet"),
        ("case_3d_zero_16.csv", 3, "#0f4f9c", ":", "3D, $c = 0$ outlet")):
    d = toy(name)
    res = toy_residual(d, dim, "exported")
    late = d.t >= T_MIN
    ax.plot(d.t[late], np.abs(res[late]), color=color, ls=ls, label=f"{L_SF}, {what}")
    ex = toy_residual(d, dim, "exact")
    note(f"{name} balance: SF max {np.abs(res[late]).max():.2g} end {res.iloc[-1]:.2g}; exact max {np.abs(ex[late]).max():.1g}")
d = toy("case_3d_recomb_16.csv")
ex = toy_residual(d, 3, "exact")
ax.plot(d.t[d.t >= T_MIN], np.abs(ex[d.t >= T_MIN]), color=EXACT, label=L_EX + r", 3D, $K_r c^2$ outlet")
ax.set_yscale("log")
ax.set_ylim(1e-16, 1)
ax.set_xlim(1e-2, 200)
logx(ax)
ax.set_ylabel("balance residual / absorbed")
ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig(OUT / "fig_2d3d_balance.pdf")
plt.close(fig)

# --------------------------------------------- Fig. 5: convergence against the analytic 1D
KR = 1e-3


def analytic_1d(outlet, sink):
    """Steady state of case_1d.py: (absorbed, outflow)."""
    if not sink:
        if outlet == "zero":
            return 1.0, 1.0
        J = ((2 * KR + 1) - np.sqrt((2 * KR + 1) ** 2 - 4 * KR**2)) / (2 * KR)
        return J, J
    s, coth = np.sinh(1.0), 1 / np.tanh(1.0)
    if outlet == "zero":
        return coth, 1 / s
    c1 = (-coth + np.sqrt(coth**2 + 4 * KR / s)) / (2 * KR)
    return (np.cosh(1.0) - c1) / s, KR * c1**2


cells = np.array([25, 50, 100, 200])
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6))
rows = []
for outlet, mk in (("recomb", "o"), ("zero", "s")):
    a_in, a_out = analytic_1d(outlet, True)
    err = {k: [] for k in ("sf_out", "ex_out", "sf_in", "ex_in")}
    for n in cells:
        d = toy(f"case_1d_{outlet}_sink_{n}.csv").iloc[-1]
        err["sf_out"].append(abs(d.exported_outlet - a_out) / a_out)
        err["ex_out"].append(abs(d.exact_outlet - a_out) / a_out)
        err["sf_in"].append(abs(-d.exported_plasma - a_in) / a_in)
        err["ex_in"].append(abs(-d.exact_plasma - a_in) / a_in)
    what = r"$K_r c^2$ outlet" if outlet == "recomb" else "$c = 0$ outlet"
    axes[0].loglog(cells, err["sf_out"], color=SF, marker=mk, label=f"{L_SF}, {what}")
    axes[0].loglog(cells, err["ex_out"], color=EXACT, marker=mk, label=f"{L_EX}, {what}")
    axes[1].loglog(cells, err["sf_in"], color=SF, marker=mk, label=f"{L_SF}, {what}")
    axes[1].loglog(cells, err["ex_in"], color=EXACT, marker=mk, label=f"{L_EX}, {what}")
for ax, title, letter in zip(axes, ("outflow at the outlet", "absorbed at the plasma face"), "ab"):
    x = np.array([30, 170])
    y1, y2 = (0.6, 2e-6) if letter == "a" else (0.1, 3e-6)  # reference slopes, clear of the data
    ax.loglog(x, y1 * (x / 30.0) ** -1, color=GREY, lw=0.8)
    ax.loglog(x, y2 * (x / 30.0) ** -2, color=GREY, lw=0.8, ls="--")
    ax.text(28, y1, r"$\propto h$", color=GREY, va="center", ha="right")
    ax.text(28, y2, r"$\propto h^2$", color=GREY, va="center", ha="right")
    ax.set_xlabel("cells")
    ax.set_title(title, loc="left")
    ax.set_xticks(cells, [str(c) for c in cells])
    ax.minorticks_off()
    label(ax, letter)
axes[0].set_ylabel("relative error vs analytic")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center")
fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "fig_convergence.pdf")
plt.close(fig)

(OUT / "numbers.txt").write_text("\n".join(numbers) + "\n")
print(f"wrote {OUT}")
