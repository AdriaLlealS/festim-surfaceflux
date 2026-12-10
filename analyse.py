"""Compares FESTIM's SurfaceFlux with the exact fluxes and checks the particle balance.

usage: python analyse.py RESULTS_DIR   (the folder with the case_*.csv files)

Particle balance at every time step, for each method (exact or SurfaceFlux):
    absorbed = sum of the outflows through the other walls + dI/dt + sink
dI/dt is the backward difference of the inventory (mobile + trapped), as in the
backward Euler scheme the solver uses; it and the sink are volume integrals, the same
for both methods. With the exact fluxes the two sides agree to solver tolerance.

2D and 3D, face by face (decompose.py):
    SurfaceFlux = exact + H piling up in the face's share + reading error + corner

Writes in RESULTS_DIR: fig_1d.png (SurfaceFlux = exact + H piling up + sink),
fig_{2,3}d_parts.png (SurfaceFlux = exact + piling up + reading error, every face),
fig_{1,2,3}d_balance.png (balance components), fig_{2,3}d_walls.png (flux through every
wall), fig_meshes.png (SurfaceFlux and exact flux on every mesh, 1D, 2D, 3D) and
summary.md (tables). Zero-flux faces: homogeneous Neumann, no boundary term.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIR = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
EXPORTED, EXACT = "#257de0", "#f47230"            # blue, orange: the two methods
STORAGE, SINK, INK = "#00b894", "#f2a600", "#191919"  # aqua, yellow, text ink
GREEN, MAGENTA, VIOLET = "#008a17", "#ee7fac", "#6a4ce2"
READING = "#6a4ce2"                                # violet
METHODS = {"exact": "exact", "exported": "SurfaceFlux"}
T_MIN = 1e-2  # maxima of balance residuals from here on (before, the front is inside one cell)

# walls of each case: the plasma face, then the others (label, wall, color, line style).
# In 3D the y faces mirror the x faces and are drawn dotted in the same color.
PLASMA = {1: "plasma", 2: "top", 3: "top"}
OUTFLOWS = {
    1: [("outlet (x = 1)", "outlet", GREEN, "-")],
    2: [("right (c = 0)", "right", GREEN, "-"), ("bottom (outlet)", "bottom", MAGENTA, "-"),
        ("left (zero flux)", "left", VIOLET, "-")],
    3: [("gap x = 1 (c = 0)", "gap_x", GREEN, "-"), ("gap y = 1 (c = 0)", "gap_y", GREEN, ":"),
        ("bottom (outlet)", "bottom", MAGENTA, "-"),
        ("x = 0 (zero flux)", "sym_x", VIOLET, "-"), ("y = 0 (zero flux)", "sym_y", VIOLET, ":")],
}
WALLS = {d: [PLASMA[d]] + [w for _, w, _, _ in OUTFLOWS[d]] for d in OUTFLOWS}
ZERO_FLUX = {1: [], 2: ["left"], 3: ["sym_x", "sym_y"]}
TITLES = {"top": "top (plasma), absorbed", "right": "right (c = 0)", "bottom": "bottom (outlet)",
          "left": "left (zero flux)", "gap_x": "gap x = 1 (c = 0)", "gap_y": "gap y = 1 (c = 0)",
          "sym_x": "x = 0 (zero flux)", "sym_y": "y = 0 (zero flux)"}
OUTLET_LABEL = {"recomb": "outlet K_r c²", "zero": "outlet c = 0"}


def case_files(dim):
    """(label, file) of the cases shown in the figures."""
    if dim == 1:
        return [(f"{OUTLET_LABEL[o]}, {'with' if s == 'sink' else 'no'} sink", f"case_1d_{o}_{s}_50.csv")
                for o in ("recomb", "zero") for s in ("nosink", "sink")]
    n = {2: 32, 3: 16}[dim]
    return [(f"bottom {OUTLET_LABEL[o][7:]}", f"case_{dim}d_{o}_{n}.csv") for o in ("recomb", "zero")]


def dIdt(d):
    return np.diff(np.r_[0.0, d.inventory]) / np.diff(np.r_[0.0, d.t])  # starts empty at t = 0


def balance(d, dim, method):
    """Terms of absorbed = sum(outflows) + dI/dt + sink, with the given method's fluxes."""
    absorbed = -d[f"{method}_{PLASMA[dim]}"]
    out = {label: d[f"{method}_{w}"] for label, w, _, _ in OUTFLOWS[dim]}
    sink = d["sink"] if "sink" in d else 0.0 * d.t
    leaving = sum(out.values()) + dIdt(d) + sink
    residual = (absorbed - leaving) / -d[f"exact_{PLASMA[dim]}"]
    return absorbed, out, sink, leaving, residual


def max_residual(d, dim, method):
    return np.abs(balance(d, dim, method)[4][d.t >= T_MIN]).max()


def setup(ax, title, log="symlog"):
    ax.set_title(title, fontsize=9.5, loc="left")
    ax.set_xscale("log")
    if log == "symlog":
        ax.set_yscale("symlog", linthresh=1e-6)
    else:
        ax.set_yscale(log)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def parts(d, w):
    """2D/3D, decompose.py: SurfaceFlux of wall w = exact + piling up + reading error + corner.
    Every term comes from the solution, none as a leftover: piling up from the H held in the
    face's share, the reading error as the sum of its facet integrals (jump + side + split).
    closure = SurfaceFlux − (exact + piling up + reading error + corner) is the check."""
    piling = np.diff(np.r_[0.0, d[f"share_inventory_{w}"]]) / np.diff(np.r_[0.0, d.t])
    bc = d[f"share_bc_{w}"] if f"share_bc_{w}" in d else 0.0 * d.t
    pieces = {p: d[f"reading_{p}_{w}"] for p in ("jump", "side", "split")}
    reading = sum(pieces.values())
    corner = d[f"share_residual_{w}"] + bc - d[f"exact_{w}"]
    closure = d[f"exported_{w}"] - (d[f"exact_{w}"] + piling + reading + corner)
    return piling, reading, corner, pieces, closure


def wall_terms(d, name):
    """1D: H piling up (backward difference) and sink in the share of a surface node,
    i.e. the integrals weighted by its hat function."""
    storage = np.diff(np.r_[0.0, d[f"wall_inventory_{name}"]]) / np.diff(np.r_[0.0, d.t])
    sink = d[f"wall_sink_{name}"] if f"wall_sink_{name}" in d else 0.0 * d.t
    return storage, sink


lines = ["# FESTIM SurfaceFlux vs exact flux: results", ""]

# ----------------------------------------------------------- 1D: what SurfaceFlux adds
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True)
for j, (label, name) in enumerate(case_files(1)):
    d = pd.read_csv(DIR / name)
    has_sink = "wall_sink_outlet" in d
    storage, sink_w = wall_terms(d, "outlet")
    ax = axes[0, j]
    setup(ax, f"{label}\noutflow at the outlet")
    ax.plot(d.t, d.exported_outlet, color=EXPORTED, lw=2.6, label="SurfaceFlux")
    ax.plot(d.t, d.exact_outlet, color=EXACT, lw=1.8, label="exact")
    ax.plot(d.t, storage, color=STORAGE, lw=1.4, label="H piling up in the node's share")
    if has_sink:
        ax.plot(d.t, sink_w, color=SINK, lw=1.4, label="sink in the node's share")
    ax.plot(d.t, d.exact_outlet + storage + sink_w, color=INK, lw=1.2, ls="--",
            label="exact + piling up + sink")
    storage, sink_w = wall_terms(d, "plasma")
    ax = axes[1, j]
    setup(ax, "absorbed at the plasma face")
    ax.plot(d.t, -d.exported_plasma, color=EXPORTED, lw=2.6, label="SurfaceFlux")
    ax.plot(d.t, -d.exact_plasma, color=EXACT, lw=1.8, label="exact")
    ax.plot(d.t, storage, color=STORAGE, lw=1.4, label="H piling up in the node's share")
    if has_sink:
        ax.plot(d.t, sink_w, color=SINK, lw=1.4, label="sink in the node's share")
    ax.plot(d.t, -d.exact_plasma - storage - sink_w, color=INK, lw=1.2, ls="--",
            label="exact − piling up − sink")
    ax.set_xlabel("t")
handles, labels = axes[0, 1].get_legend_handles_labels()
labels[-1] = "outlet: exact + piling up + sink;  plasma face: exact − piling up − sink"
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("1D, 50 cells: SurfaceFlux = exact flux + H piling up + sink, both in the share of the "
             "surface node (the wall cell weighted by the node's hat function)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(DIR / "fig_1d.png", dpi=130)
plt.close(fig)

# ------------------------------------------------- balance components, 1D, 2D, 3D
for dim in (1, 2, 3):
    cases = [(label, DIR / name) for label, name in case_files(dim) if (DIR / name).exists()]
    if not cases:
        continue
    fig, axes = plt.subplots(len(cases), 3, figsize=(16, 3.3 * len(cases) + 1.0), sharex=True,
                             squeeze=False)
    for i, (label, f) in enumerate(cases):
        d = pd.read_csv(f)
        for j, method in enumerate(METHODS):
            absorbed, out, sink, leaving, residual = balance(d, dim, method)
            ax = axes[i, j]
            worst = np.abs(residual[d.t >= T_MIN]).max()
            setup(ax, f"{label}: {METHODS[method]} fluxes\n"
                      f"|absorbed − (outflows + dI/dt + sink)| / absorbed ≤ {worst:.1g} for t ≥ {T_MIN}")
            ax.plot(d.t, absorbed, color=INK, lw=2.4, label="absorbed (plasma face)")
            for name, _, color, ls in OUTFLOWS[dim]:
                ax.plot(d.t, out[name], color=color, ls=ls, lw=1.5, label=f"outflow: {name}")
            ax.plot(d.t, dIdt(d), color=STORAGE, lw=1.5, label="dI/dt (all H)")
            if "sink" in d and d["sink"].abs().max() > 0:
                ax.plot(d.t, sink, color=SINK, lw=1.5, label="sink (all H)")
            ax.plot(d.t, leaving, color=INK, lw=1.3, ls="--", label="outflows + dI/dt + sink")
        ax = axes[i, 2]
        setup(ax, f"{label}: |absorbed − (outflows + dI/dt + sink)|\n/ exact absorbed", log="log")
        for method, color in ((m, EXACT if m == "exact" else EXPORTED) for m in METHODS):
            ax.plot(d.t, np.abs(balance(d, dim, method)[4]), color=color, lw=1.8,
                    label=f"{METHODS[method]} fluxes")
        for ax in axes[i]:
            if i == len(cases) - 1:
                ax.set_xlabel("t")
    handles, labels = axes[-1, 0].get_legend_handles_labels()
    h2, l2 = axes[-1, 2].get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="lower center", ncol=6 if dim == 3 else 5,
               frameon=False, fontsize=9)
    fig.suptitle(f"{dim}D particle balance: absorbed (solid black) vs everything that leaves or is "
                 "stored (dashed), with exact fluxes (left) and SurfaceFlux (middle); residual (right)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06 if len(cases) > 2 else 0.1, 1, 1))
    fig.savefig(DIR / f"fig_{dim}d_balance.png", dpi=130)
    plt.close(fig)

# ------------------------------------------------------ 2D and 3D: every wall
for dim in (2, 3):
    cases = [(label, DIR / name) for label, name in case_files(dim) if (DIR / name).exists()]
    if not cases:
        continue
    walls = WALLS[dim]
    fig, axes = plt.subplots(len(cases), len(walls), figsize=(4 * len(walls), 3.4 * len(cases) + 0.6),
                             sharex=True, squeeze=False)
    for i, (label, f) in enumerate(cases):
        d = pd.read_csv(f)
        for j, w in enumerate(walls):
            sign = -1.0 if w == "top" else 1.0
            ax = axes[i, j]
            setup(ax, f"{label}: {TITLES[w]}",
                  log="log" if w in ("top", "right", "gap_x", "gap_y") else "symlog")
            ax.plot(d.t, sign * d[f"exported_{w}"], color=EXPORTED, lw=2.0, label="SurfaceFlux")
            ax.plot(d.t, sign * d[f"exact_{w}"], color=EXACT, lw=2.0, label="exact")
            if i == len(cases) - 1:
                ax.set_xlabel("t")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dim}D: flux through every wall, SurfaceFlux vs exact (outflow > 0; the plasma "
                 "face as absorbed > 0)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(DIR / f"fig_{dim}d_walls.png", dpi=130)
    plt.close(fig)

# ------------------------------------- 2D and 3D: what SurfaceFlux adds, every wall
for dim in (2, 3):
    cases = [(label, DIR / name) for label, name in case_files(dim) if (DIR / name).exists()]
    cases = [(label, f) for label, f in cases if "share_gradient_top" in pd.read_csv(f, nrows=1)]
    if not cases:
        continue
    walls = WALLS[dim]
    fig, axes = plt.subplots(len(cases), len(walls), figsize=(4 * len(walls), 3.5 * len(cases) + 1.0),
                             sharex=True, squeeze=False)
    for i, (label, f) in enumerate(cases):
        d = pd.read_csv(f)
        for j, w in enumerate(walls):
            piling, reading, corner, _, _ = parts(d, w)
            sign = -1.0 if w == "top" else 1.0  # plasma face as absorbed: the parts are subtracted
            ax = axes[i, j]
            setup(ax, f"{label}: {TITLES[w]}")
            ax.plot(d.t, sign * d[f"exported_{w}"], color=EXPORTED, lw=2.6, label="SurfaceFlux")
            ax.plot(d.t, sign * d[f"exact_{w}"], color=EXACT, lw=1.8, label="exact")
            ax.plot(d.t, piling, color=STORAGE, lw=1.4, label="H piling up in the face's share")
            ax.plot(d.t, reading, color=READING, lw=1.4, label="reading error")
            ax.plot(d.t, sign * (d[f"exact_{w}"] + piling + reading + corner), color=INK,
                    lw=1.2, ls="--", label="exact + piling up + reading error")
            if i == len(cases) - 1:
                ax.set_xlabel("t")
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes.flat), key=lambda hl: len(hl[0]))
    labels[-1] = "outflow faces: exact + piling up + reading error;  plasma face: exact − piling up − reading error"
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"{dim}D: SurfaceFlux = exact flux + H piling up in the face's share + reading error, "
                 "on every face (outflow > 0; the plasma face as absorbed > 0)\n"
                 "share: the cells touching the face, weighted by the hat functions of its nodes. "
                 "Reading error: jump + side + split, facet integrals of the solution's gradient. "
                 "All four terms are computed from the solution; the dashed sum is a check",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(DIR / f"fig_{dim}d_parts.png", dpi=130)
    plt.close(fig)

# ------------------------------- exact vs SurfaceFlux on every mesh, 1D, 2D, 3D
MESHES = {1: (25, 50, 100, 200), 2: (16, 32, 64), 3: (8, 16, 24)}
BLUES = ("#a9cdf5", "#64a3ec", "#257de0", "#0f4f9c")    # SurfaceFlux, coarse → fine
ORANGES = ("#f9c6a3", "#f69b62", "#f47230", "#a9450f")  # exact, coarse → fine
MESH_NAME = {1: "{} cells", 2: "{}²", 3: "{}³"}
# (title, file with {n}, wall, sign, y scale); sign −1: the plasma face as absorbed.
# Columns: plasma face, K_r c² outlet, a c = 0 face, a zero-flux face (1D: the sink case).
MESH_PANELS = {
    1: [("plasma face, absorbed (outlet K_r c², no sink)", "case_1d_recomb_nosink_{}.csv", "plasma", -1, "log"),
        ("outlet K_r c², no sink", "case_1d_recomb_nosink_{}.csv", "outlet", 1, "log"),
        ("outlet c = 0, no sink", "case_1d_zero_nosink_{}.csv", "outlet", 1, "log"),
        ("outlet K_r c², with sink", "case_1d_recomb_sink_{}.csv", "outlet", 1, "log")],
    2: [("top (plasma), absorbed", "case_2d_recomb_{}.csv", "top", -1, "log"),
        ("bottom, K_r c²", "case_2d_recomb_{}.csv", "bottom", 1, "log"),
        ("right (c = 0)", "case_2d_recomb_{}.csv", "right", 1, "log"),
        ("left (zero flux)", "case_2d_recomb_{}.csv", "left", 1, "symlog")],
    3: [("top (plasma), absorbed", "case_3d_recomb_{}.csv", "top", -1, "log"),
        ("bottom, K_r c²", "case_3d_recomb_{}.csv", "bottom", 1, "log"),
        ("gap x = 1 (c = 0); y = 1 is identical", "case_3d_recomb_{}.csv", "gap_x", 1, "log"),
        ("x = 0 (zero flux); y = 0 is identical", "case_3d_recomb_{}.csv", "sym_x", 1, "symlog")],
}
fig, axes = plt.subplots(3, 4, figsize=(19, 11.5), sharex=True)
for i, dim in enumerate((1, 2, 3)):
    ns = [n for n in MESHES[dim] if (DIR / MESH_PANELS[dim][0][1].format(n)).exists()]
    blues, oranges = BLUES[-len(ns):], ORANGES[-len(ns):]
    for j, (title, pattern, w, sign, scale) in enumerate(MESH_PANELS[dim]):
        ax = axes[i, j]
        setup(ax, f"{dim}D: {title}", log=scale)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-4)
        top = 0.0
        for n, b, o in zip(ns, blues, oranges):
            d = pd.read_csv(DIR / pattern.format(n))
            top = max(top, (sign * d[f"exported_{w}"]).max(), (sign * d[f"exact_{w}"]).max())
            name = MESH_NAME[dim].format(n)
            ax.plot(d.t, sign * d[f"exported_{w}"], color=b, lw=2.2, label=f"SurfaceFlux, {name}")
            ax.plot(d.t, sign * d[f"exact_{w}"], color=o, lw=1.6, ls="--", label=f"exact, {name}")
        if scale == "log":  # values ≤ 0 are not drawn
            ax.set_ylim(1e-8 if w in ("outlet", "bottom") else 1e-4 if sign < 0 else 1e-3, 3 * top)
        if i == 2:
            ax.set_xlabel("t")
    handles, labels = axes[i, 0].get_legend_handles_labels()
    order = list(range(0, len(handles), 2)) + list(range(1, len(handles), 2))  # SurfaceFlux first
    axes[i, -1].legend([handles[k] for k in order], [labels[k] for k in order], frameon=False,
                       fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5), title=f"{dim}D")
fig.suptitle("SurfaceFlux (solid, blue) and exact flux (dashed, orange) on every mesh, darker = finer "
             "(outflow > 0; the plasma face as absorbed > 0)\n"
             "Exact fluxes: the same on every mesh, except on the top and c = 0 faces, next to the "
             "c = 1 / c = 0 edge (a singularity of these toy cases)\n"
             "K_r c² outlet: SurfaceFlux is too high by O(h) while H piles up, and at steady state too "
             "(sink in 1D, reading error in 2D/3D); only 1D without a sink reaches the exact flux\n"
             "Log axes: a break in a line is where it is ≤ 0 (3D, 8³, bottom: SurfaceFlux < 0 for "
             "5e-4 < t < 3e-2)", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 1))
fig.savefig(DIR / "fig_meshes.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------------ tables
lines += ["## 1D (slab, one trap, transient)", "",
          f"Balance residuals: largest |value| for t ≥ {T_MIN}, and the value at t_end (steady state).", "",
          "| outlet | sink | cells | outlet, SurfaceFlux peak (t) | outlet, exact at that t | outlet, exact at t_end "
          "| outlet at t_end, SurfaceFlux / exact | residual, SurfaceFlux: max / t_end | residual, exact: max |",
          "|---|---|---|---|---|---|---|---|---|"]
for outlet in ("recomb", "zero"):
    for sink in ("nosink", "sink"):
        for cells in (25, 50, 100, 200):
            f = DIR / f"case_1d_{outlet}_{sink}_{cells}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            i = d.exported_outlet.idxmax()
            lines.append(
                f"| {outlet} | {sink} | {cells} | {d.exported_outlet[i]:.3g} ({d.t[i]:.3g}) | "
                f"{d.exact_outlet[i]:.3g} | {d.exact_outlet.iloc[-1]:.3g} | "
                f"{d.exported_outlet.iloc[-1] / d.exact_outlet.iloc[-1]:.3g} | "
                f"{max_residual(d, 1, 'exported'):.2g} / {balance(d, 1, 'exported')[4].iloc[-1]:.2g} | "
                f"{max_residual(d, 1, 'exact'):.1e} |")
lines.append("")


def analytic_1d(outlet, sink, KR=1e-3):
    """Steady state of case_1d.py (the traps no longer matter): (absorbed, outflow).
    No sink: c linear. Sink k_s = 1: c'' = c, c = cosh x + B sinh x."""
    if not sink:
        if outlet == "zero":
            return 1.0, 1.0
        J = ((2 * KR + 1) - np.sqrt((2 * KR + 1) ** 2 - 4 * KR**2)) / (2 * KR)  # J = KR (1 - J)^2
        return J, J
    s, coth = np.sinh(1.0), 1 / np.tanh(1.0)
    if outlet == "zero":
        return coth, 1 / s
    c1 = (-coth + np.sqrt(coth**2 + 4 * KR / s)) / (2 * KR)  # KR c1^2 = 1/sinh 1 - c1 coth 1
    return (np.cosh(1.0) - c1) / s, KR * c1**2


lines += ["### 1D steady state vs the analytic solution", "",
          "| outlet | sink | cells | absorbed: analytic / exact / SurfaceFlux "
          "| outflow: analytic / exact / SurfaceFlux |", "|---|---|---|---|---|"]
for outlet in ("recomb", "zero"):
    for sink in ("nosink", "sink"):
        a_in, a_out = analytic_1d(outlet, sink == "sink")
        for cells in (25, 50, 100, 200):
            f = DIR / f"case_1d_{outlet}_{sink}_{cells}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f).iloc[-1]
            lines.append(f"| {outlet} | {sink} | {cells} | {a_in:.6g} / {-d.exact_plasma:.6g} / "
                         f"{-d.exported_plasma:.6g} | {a_out:.6g} / {d.exact_outlet:.6g} / "
                         f"{d.exported_outlet:.6g} |")
lines.append("")

lines += ["### 1D: SurfaceFlux = exact + H piling up + sink, in the surface node's share", "",
          "max over the run of |SurfaceFlux − (exact + piling up + sink)| / max |SurfaceFlux|", "",
          "| outlet | sink | cells | at the outlet | at the plasma face |", "|---|---|---|---|---|"]
for outlet in ("recomb", "zero"):
    for sink in ("nosink", "sink"):
        for cells in (25, 50, 100, 200):
            f = DIR / f"case_1d_{outlet}_{sink}_{cells}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            err = []
            for name in ("outlet", "plasma"):
                storage, sink_w = wall_terms(d, name)
                gap = d[f"exported_{name}"] - (d[f"exact_{name}"] + storage + sink_w)
                err.append(np.abs(gap).max() / np.abs(d[f"exported_{name}"]).max())
            lines.append(f"| {outlet} | {sink} | {cells} | {err[0]:.1e} | {err[1]:.1e} |")
lines.append("")

lines += ["## Particle balance term by term", "",
          "absorbed = outflows + dI/dt + sink, at a few times (nearest step). dI/dt and the sink "
          "are volume integrals, the same for both methods. Residual = absorbed − (outflows + "
          "dI/dt + sink), divided by the exact absorbed flux.", ""]
for dim in (1, 2, 3):
    for label, name in case_files(dim):
        if not (DIR / name).exists():
            continue
        d = pd.read_csv(DIR / name)
        groups = [g for g, _, _, _ in OUTFLOWS[dim]]
        lines += [f"### {dim}D, {label} (`{name}`)", "",
                  "| t | fluxes | absorbed | " + " | ".join(f"out: {g}" for g in groups) +
                  " | dI/dt | sink | residual |", "|---|---|---|" + "---|" * len(groups) + "---|---|---|"]
        rate = dIdt(d)
        for t in (0.01, 0.1, 1.0, 4.0, 20.0, d.t.iloc[-1]):
            i = int(np.argmin(np.abs(d.t - t)))
            for method in METHODS:
                absorbed, out, sink, leaving, residual = balance(d, dim, method)
                lines.append(f"| {d.t[i]:.3g} | {METHODS[method]} | {absorbed[i]:.4g} | " +
                             " | ".join(f"{out[g][i]:.4g}" for g in groups) +
                             f" | {rate[i]:.4g} | {sink[i]:.4g} | {residual[i]:+.2e} |")
        lines.append("")

for dim, ns in ((2, (16, 32, 64)), (3, (8, 16, 24))):
    lines += [f"## {dim}D: every wall at t_end (steady state), mesh series", "",
              f"SurfaceFlux vs exact. Balance residuals: largest |value| for t ≥ {T_MIN}, and at t_end.", ""]
    for outlet in ("recomb", "zero"):
        rows = []
        for n in ns:
            f = DIR / f"case_{dim}d_{outlet}_{n}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            last = d.iloc[-1]
            cells = []
            for w in WALLS[dim]:
                ex, xp = last[f"exact_{w}"], last[f"exported_{w}"]
                cells.append(f"{xp:.3g} vs {ex:.3g}" if w in ZERO_FLUX[dim] else
                             f"{xp:.3g} vs {ex:.3g} ({xp / ex:.3g}×)")
            rows.append(f"| {n} | " + " | ".join(cells) +
                        f" | {max_residual(d, dim, 'exported'):.2g} / "
                        f"{balance(d, dim, 'exported')[4].iloc[-1]:.2g} | "
                        f"{max_residual(d, dim, 'exact'):.1e} |")
        if rows:
            lines += [f"### bottom: {'recombination K_r c²' if outlet == 'recomb' else 'c = 0'}", "",
                      "| n | " + " | ".join(WALLS[dim]) + " | residual, SurfaceFlux: max / t_end "
                      "| residual, exact: max |", "|---|" + "---|" * (len(WALLS[dim]) + 2), *rows, ""]

lines += ["## 2D and 3D: SurfaceFlux = exact + H piling up + reading error + corner, face by face", "",
          "Outflow sign on every face (the plasma face's absorbed flux is minus its outflow). "
          "Piling up: d/dt of the H (mobile + trapped) in the face's share of the surface layer. "
          "Reading error = jump + side + split, facet integrals of the solution's gradient "
          "(decompose.py). Corner: outflow at nodes the face shares with a face of another kind "
          "(sums to 0 over the faces). Every term is computed from the solution at each step; "
          "closure = max over the run of |SurfaceFlux − (exact + piling up + reading error + corner)|, "
          "relative to max |SurfaceFlux|.", ""]
for dim in (2, 3):
    for label, name in case_files(dim):
        f = DIR / name
        if not f.exists() or "share_gradient_top" not in pd.read_csv(f, nrows=1):
            continue
        d = pd.read_csv(f)
        lines += [f"### {dim}D, {label} (`{name}`)", "",
                  "| t | face | SurfaceFlux | exact | piling up | reading error | jump | side | split "
                  "| corner | closure, max over the run |", "|---" * 11 + "|"]
        for t in (0.01, 0.1, 1.0, 4.0, d.t.iloc[-1]):
            i = int(np.argmin(np.abs(d.t - t)))
            for w in WALLS[dim]:
                piling, reading, corner, pieces, closure = parts(d, w)
                scale = np.abs(d[f"exported_{w}"]).max()
                check = f"{np.abs(closure).max() / scale:.0e}"
                lines.append(f"| {d.t[i]:.3g} | {w} | {d[f'exported_{w}'][i]:.4g} | {d[f'exact_{w}'][i]:.4g} | "
                             f"{piling[i]:.3g} | {reading[i]:.3g} | " +
                             " | ".join(f"{pieces[p][i]:.3g}" for p in ("jump", "side", "split")) +
                             f" | {corner[i]:.2g} | {check if t == d.t.iloc[-1] else ''} |")
        lines.append("")
        # summed over all faces, side + split cancel (sum of w over the faces = 1 on the boundary),
        # so the balance gap with SurfaceFlux is the piling up + jumps of the whole boundary layer
        terms = {w: parts(d, w) for w in WALLS[dim]}
        gap = -sum(d[f"exported_{w}"] for w in WALLS[dim]) - dIdt(d)  # absorbed − (outflows + dI/dt)
        piling_all = sum(p[0] for p in terms.values())
        jump_all = sum(p[3]["jump"] for p in terms.values())
        moved = sum(p[3]["side"] + p[3]["split"] for p in terms.values())
        corner_all = sum(p[2] for p in terms.values())
        lines += ["Balance with SurfaceFlux, absorbed − (outflows + dI/dt) = −(piling up + jump + corner, "
                  "summed over all faces); side + split summed over all faces = 0.", "",
                  "| t | absorbed − (outflows + dI/dt) | −Σ piling up | −Σ jump | −Σ corner | Σ (side + split) |",
                  "|---|---|---|---|---|---|"]
        for t in (0.01, 0.1, 1.0, 4.0, d.t.iloc[-1]):
            i = int(np.argmin(np.abs(d.t - t)))
            lines.append(f"| {d.t[i]:.3g} | {gap[i]:.4g} | {-piling_all[i]:.4g} | {-jump_all[i]:.4g} | "
                         f"{-corner_all[i]:.1g} | {moved[i]:.1g} |")
        err = np.abs(gap + piling_all + jump_all + corner_all).max() / np.abs(gap).max()
        lines += ["", f"max over the run of |gap + Σ (piling up + jump + corner)| / max |gap| = {err:.1e}", ""]
    for outlet in ("recomb", "zero"):
        rows = []
        for n in {2: (16, 32, 64), 3: (8, 16, 24)}[dim]:
            f = DIR / f"case_{dim}d_{outlet}_{n}.csv"
            if not f.exists() or "share_gradient_top" not in pd.read_csv(f, nrows=1):
                continue
            d = pd.read_csv(f)
            cells = []
            for w in WALLS[dim]:
                _, reading, _, pieces, _ = parts(d, w)
                cells.append(f"{reading.iloc[-1]:.3g} ({', '.join(f'{pieces[p].iloc[-1]:.2g}' for p in ('jump', 'side', 'split'))})")
            rows.append(f"| {n} | " + " | ".join(cells) + " |")
        if rows:
            lines += [f"### {dim}D, bottom {'K_r c²' if outlet == 'recomb' else 'c = 0'}: reading error at "
                      "t_end (jump, side, split), mesh series", "",
                      "| n | " + " | ".join(WALLS[dim]) + " |", "|---" * (len(WALLS[dim]) + 1) + "|", *rows, ""]

(DIR / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
