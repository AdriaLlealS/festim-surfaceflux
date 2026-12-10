# FESTIM `SurfaceFlux` vs the exact surface flux

FESTIM's `SurfaceFlux` integrates −D∇c·n using the gradient of the cell behind each facet. With P1 elements, this is not the flux that the solver balances at the surface nodes. On top of the true outflow, it counts:

- the hydrogen piling up next to the surface (during transients);
- the hydrogen removed by volume sinks next to it (permanently);
- in 2D and 3D, a reading error from the jumps of the discrete gradient between cells (permanently).

As a result, small fluxes are wrong by orders of magnitude, transient outflows show spurious peaks, and the particle balance does not close. This repository shows this on 1D, 2D and 3D test cases and on a simplified 3D monoblock, and computes the exact flux (the residual of the discrete equations) with a few lines of code.

- **Report:** [`report/surfaceflux_report.pdf`](report/surfaceflux_report.pdf). It covers the coolant-permeation peak of the 3D monoblock study of Delaporte-Mathurin et al. (Nucl. Fusion 64 (2024) 026003), why `SurfaceFlux` is wrong, the decomposition of the error, and the fix checked against analytic solutions.
- **Issue draft** for festim-dev/FESTIM: [`ISSUE.md`](ISSUE.md).

## Contents

| path | what |
|---|---|
| `exact_flux.py` | **The fix:** exact outflow through the fixed-concentration surfaces of a `HydrogenTransportProblem`, −F(u; w) with w the sum of the surface's hat functions. About 20 lines. |
| `decompose.py` | Splits `SurfaceFlux` on each face into the exact flux, the H piling up in the face's share, the reading error (jump, side and split) and a corner term. Each term is computed from the solution. |
| `case_1d.py` | 1D slab, one trap, recombination (`K_r c²`) or `c = 0` outlet, optional volume sink (`--sink`), mesh size `--cells`. |
| `case_2d.py`, `case_3d.py` | Unit square / unit cube (a cross-section / a quarter of a monoblock without a pipe), same physics, mesh `--n`. |
| `run_all.sh` | Runs every test case of one dimension (Slurm or plain bash). |
| `analyse.py` | Figures `results/fig_*.png` and tables `results/summary.md` from the test-case CSV files. |
| `monoblock/monoblock_3d.py` | Simplified 3D monoblock: W / Cu / CuCrZr layers as a slab with a flat cooling channel, with the parameters of the paper's code. `--stub` adds the paper's 0.5 mm pipe extrusion into the gap. Every surface flux is recorded both from `SurfaceFlux` and exactly. |
| `monoblock/exact_flux_multimaterial.py` | `exact_flux.py` for `HydrogenTransportProblemDiscontinuous` (one residual per material). |
| `monoblock/run_monoblock.sh` | Slurm job script for `monoblock_3d.py` (MPI). |
| `monoblock/temperature_axis_e4.csv` | Temperature on the axis of the paper's monoblock cross-section (steady heat transfer, 10 MW/m², 4 mm thick monoblock), imposed as T(depth). |
| `monoblock/reference/` | The paper's coolant-flux data (MIT licence; see its README). |
| `results/` | Test-case CSV files, figures and `summary.md`. `results/monoblock/{nostub,stub}/`: monoblock time series (whole monoblock, H/s) and run info. |
| `report/` | The report (LaTeX source and PDF), `make_figures.py` and its figures. |

## Requirements

FESTIM 2.2 from conda-forge (dolfinx 0.10, PETSc, MPICH), plus `scifem` (for the monoblock), `pandas` and `matplotlib`. Building the report needs a LaTeX distribution with TikZ.

## Reproduce

Run everything from the repository root. `FESTIM_PREFIX` is the conda environment with FESTIM.

```bash
# test cases -> results/case_*.csv  (one process each; or: sbatch --partition=... --time=00:50:00 --export=ALL,FESTIM_PREFIX=... run_all.sh 1d)
FESTIM_PREFIX=/path/to/env bash run_all.sh 1d
FESTIM_PREFIX=/path/to/env bash run_all.sh 2d
FESTIM_PREFIX=/path/to/env bash run_all.sh 3d

# figures and tables of the test cases -> results/fig_*.png, results/summary.md
python analyse.py results

# 3D monoblock, 24 MPI processes each (about 30 min on a 36-core node)
sbatch --partition=P --time=02:00:00 --ntasks=24 --export=ALL,FESTIM_PREFIX=/path/to/env \
    monoblock/run_monoblock.sh --out results/monoblock/nostub
sbatch --partition=P --time=02:00:00 --ntasks=24 --export=ALL,FESTIM_PREFIX=/path/to/env \
    monoblock/run_monoblock.sh --out results/monoblock/stub --stub

# report
python report/make_figures.py
cd report && latexmk -pdf surfaceflux_report.tex
```

The FFCx JIT cache (`$XDG_CACHE_HOME/fenics`, default `~/.cache/fenics`) holds compiled code. If jobs run on nodes with different CPUs, give each node type its own `XDG_CACHE_HOME`, or a job may stop with "Illegal instruction".

## Using the exact flux in your own model

```python
from exact_flux import ExactFlux

model.initialise()
exact = ExactFlux(model, H, [left, right])  # fixed-concentration surfaces
model.run()
exact.data[right.id]  # outflow at every step, same units and sign as SurfaceFlux
```

On a flux boundary condition, the exact outflow is the boundary condition itself, for example a `CustomQuantity` of `K_r c²`. On a zero-flux surface it is zero.
