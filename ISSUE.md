<!-- Draft of the issue for festim-dev/FESTIM. Full analysis: https://github.com/AdriaLlealS/festim-surfaceflux (report/surfaceflux_report.pdf). -->

# `SurfaceFlux` does not return the flux through a surface, and breaks the particle balance

**FESTIM 2.2** (conda-forge; dolfinx 0.10.0, PETSc 3.25.6, Python 3.11), P1 elements, default settings.

## Summary

`SurfaceFlux` integrates −D∇c·n over a surface, using the gradient of the cell behind each facet. With P1 elements, that gradient is constant across the cell, and the solve never constrains it to match what crosses the surface. The solver instead balances H node by node. The flux through a surface is the outflow term of the balances of the surface's nodes:
- the boundary condition itself on a flux surface (`K_r c²`);
- zero on a zero-flux surface (homogeneous Neumann, no boundary term);
- the residual of the solver's own equations at the nodes of a fixed-concentration surface.

The two differ by:

1. **H piling up next to the surface** (transient). `SurfaceFlux` counts it as having crossed the surface.
2. **Volume sinks or sources next to the surface** (permanent).
3. **A reading error in 2D/3D** (permanent, even at steady state with no traps and constant D). Neighbouring cells disagree about what crosses their shared faces. Where much more H flows along or around a surface than through it, the facet readings are dominated by that disagreement.

The errors are O(h). They are not relative to the flux being measured, but to the storage, sink or flow next to the surface. Small fluxes are therefore wrong by orders of magnitude at practical mesh sizes.

**Consequences:**
- spurious peaks in transient outflows;
- wrong steady-state outflows;
- nonzero flux through zero-flux faces;
- a particle balance that does not close.

With the exact fluxes, the balance (absorbed = Σ outflows + sinks + dI/dt) closes to 1e-8 or better at every time step, in every case below.

We came across this in a 3D monoblock model, where the `SurfaceFlux` coolant permeation shows a large peak that the true outflow does not have.

## Minimal cases

The cases have D = 1, one trap (density 10, trapping 10, detrapping 1), c = 1 on the plasma surface, and are transient from an empty domain to steady state (t = 200). The meshes are dolfinx's structured `create_unit_square` / `create_unit_cube`. The outlet is either recombination, outflow `K_r c²` with K_r = 1e-3 (`--outlet recomb`), or `c = 0` (`--outlet zero`).

| script | geometry | boundary conditions | shows |
|---|---|---|---|
| `case_1d.py` | slab [0, 1] | x = 0: c = 1; x = 1: outlet; `--sink`: volume sink 1·c | storage and sink terms |
| `case_2d.py` | unit square | top c = 1; right c = 0; bottom outlet; left none | the 2D reading error |
| `case_3d.py` | unit cube (quarter monoblock, no pipe) | top c = 1; x = 1 and y = 1: c = 0; bottom outlet; x = 0 and y = 0 none | the 3D reading error |

**Exact flux on each kind of surface:**
- **Recombination:** FESTIM's own `CustomQuantity` of `K_r c²`, i.e. the outflow the solver imposes.
- **No boundary condition:** 0.
- **Fixed concentration:** `exact_flux.py` (about 20 lines), which evaluates `−model.formulation` with the test function replaced by w, the sum of the hat functions of the surface's nodes.

The flux through a fixed-concentration surface is the "consistent boundary flux" of the Galerkin method ([Gresho et al. 1987](https://doi.org/10.1002/fld.1650070406); [Hughes et al. 2000](https://doi.org/10.1006/jcph.2000.6577)). [ASPECT](https://aspect-documentation.readthedocs.io/en/stable/parameters/Postprocess.html) computes boundary heat fluxes this way, and [the FEniCSx numerical tours](https://bleyerj.github.io/comet-fenicsx/tips/computing_reactions/computing_reactions.html) compute reaction forces this way, rather than by integrating the stress over the boundary.

Nodes shared by two fixed-concentration surfaces, at the top/gap corner, are split equally between them. The total over all surfaces doesn't depend on that split. With this split, the exact gap outflow is negative in the first few steps, because the corner nodes (c = 1) take in a lot of H then.

## Results

From `results/summary.md` and `results/fig_*.png`.

**1D, 50 cells: outflow at the outlet.**

| outlet | sink | `SurfaceFlux`, peak (t) | exact at that t | exact, steady | `SurfaceFlux` / exact, steady | balance residual with `SurfaceFlux`, max for t ≥ 0.01 / steady |
|---|---|---|---|---|---|---|
| K_r c² | no | 3.3e-2 (3.85) | 2.9e-5 | 1.0e-3 | 1.00 | 8.3 % / 0 |
| K_r c² | yes | 2.9e-2 (4.04) | 2.0e-5 | 4.2e-4 | 16.4 | 8.4 % / 2.2 % |
| c = 0 | no | no peak | | 1.0 | 1.00 | 8.3 % / 0 |
| c = 0 | yes | no peak | | 0.85 | 1.00 | 8.4 % / 0.8 % |

- **Recombination outlet:** `SurfaceFlux` peaks at 33× the steady outflow, while the true outflow rises monotonically. The peak halves with each halving of h (0.067, 0.033, 0.017, 0.0084 for 25 to 200 cells).
- **Sink:** a sink keeps the recombination outflow 32× / 16× / 8.7× / 4.9× too high at steady state, for 25 / 50 / 100 / 200 cells.
- **c = 0 outlet:** the 1D outlet reading is right, but the absorbed flux is low during the transient, from storage next to the plasma face. With a sink it stays low at steady state.

**Check against the analytic steady state (1D with sink).** With the sink, the steady state is c'' = c. With 50 cells:

| quantity | analytic | exact | `SurfaceFlux` |
|---|---|---|---|
| recombination outflow | 4.1956e-4 | 4.1955e-4 | 6.90e-3 |
| absorbed, recombination outlet | 0.76187 | 0.76189 | 0.7519 |
| absorbed, c = 0 outlet | 1.31304 | 1.31305 | 1.3031 |

The exact flux converges as h², while `SurfaceFlux` converges as h. Full table in `results/summary.md`.

**2D, 32 × 32 × 2 triangles: steady state.** Per face, `SurfaceFlux` vs exact.

| bottom | top (plasma) | right (c = 0) | bottom | left (zero flux) | balance residual with `SurfaceFlux`, max for t ≥ 0.01 / steady |
|---|---|---|---|---|---|
| K_r c² | 0.91× | 0.91× | 1.29e-2 vs 1.29e-4 (100×) | −1.28e-2 vs 0 | 11 % / 3e-6 |
| c = 0 | 0.92× | 0.895× | 0.98× | −5.4e-3 vs 0 | 11 % / −1.3 % |

- **Recombination bottom:** reads 195× / 100× / 51× too high on 16², 32², 64² meshes.
- **Left face (zero flux):** reads 100× the true recombination outflow.
- **The steady balance:** in the recombination case it closes, because the errors of the bottom and left faces cancel. A global balance therefore does not reveal wrong face fluxes.

**3D, 16 × 16 × 16 × 6 tetrahedra: steady state.** Per face, `SurfaceFlux` vs exact. The two gap faces read the same, and so do the two zero-flux faces.

| bottom | top (plasma) | gaps x = 1, y = 1 (c = 0) | bottom | x = 0, y = 0 (zero flux), each | balance residual with `SurfaceFlux`, max for t ≥ 0.01 / steady |
|---|---|---|---|---|---|
| K_r c² | 0.90× | 0.90× | 2.16e-2 vs 3.02e-5 (717×) | −1.08e-2 vs 0 | 19 % / 2e-6 |
| c = 0 | 0.91× | 0.88× | 0.91× | −5.9e-3 vs 0 | 19 % / 2.4 % |

- **Recombination bottom:** reads 1320× / 717× / 491× too high on 8³, 16³, 24³ meshes. The reading times h stays about constant, so the error is O(h), while the true outflow is 3.0e-5 on every mesh.
- **The steady balance:** in the recombination case it closes again by cancellation. The bottom reads +2.2e-2 and the two zero-flux faces read −1.1e-2 each.
- **c = 0 bottom:** every face reads 9–12 % low, and the balance stays 2.4 % open at steady state.

**Particle balance term by term** (3D, recombination bottom, 16³; outflows > 0):

| t | fluxes | absorbed | gaps | bottom | x = 0, y = 0 | dI/dt | residual / absorbed |
|---|---|---|---|---|---|---|---|
| 0.1 | exact | 7.90 | 1.74 | 5.0e-12 | 0 | 6.16 | 1e-12 |
| 0.1 | `SurfaceFlux` | 6.82 | 1.41 | 2.1e-4 | 1.3e-2 | 6.16 | −9.7 % |
| 1 | exact | 4.14 | 2.57 | 2.3e-9 | 0 | 1.56 | 3e-15 |
| 1 | `SurfaceFlux` | 3.84 | 2.19 | 3.1e-3 | −2.3e-3 | 1.56 | +2.1 % |
| 200 | exact | 3.53 | 3.53 | 3.0e-5 | 0 | 0 | 6e-12 |
| 200 | `SurfaceFlux` | 3.18 | 3.18 | 2.2e-2 | −2.2e-2 | 0 | 2e-6 |

dI/dt (backward difference of the total inventory, as in the backward-Euler step) is the same for both methods. Every case and more times are in `results/summary.md`.

**Top and gap faces.** c jumps from 1 to 0 at the edge where the top meets a gap. The flux through both faces therefore has a log singularity there and grows with refinement (2D exact: 2.27, 2.72, 3.16 on 16², 32², 64²). The ~0.9 ratio there is a property of these toy cases. The point is that `SurfaceFlux` does not converge to the flux of the discrete solution, which is what the solver balances.

**What `SurfaceFlux` adds on each face, 2D and 3D** (`decompose.py`, `results/fig_2d_parts.png`, `results/fig_3d_parts.png`). As in 1D, sum the equations of a face's nodes with w = the sum of their hat functions. On every face, this gives:

```
SurfaceFlux = exact + (H piling up in the face's share) + reading error
```

- **The face's share:** the cells touching the face, weighted by w. The H piling up there is d/dt ∫ w (c + c_t) dx.
- **The reading error** is `SurfaceFlux` minus the gradient flux the solver balances at the face's nodes, −∫ D∇c·∇w dx. In 1D the two are the same. Integrating by parts cell by cell, with q = −D∇c_h constant in each P1 cell, it has four parts:
  - **jump:** −Σ over interior facets of ∫ w [[q·n]]. Neighbouring cells disagree about what crosses their shared facet. This is the main term.
  - **side** and **split:** readings that move between two faces where they meet. They sum to zero over all faces.
  - −∫ w ∇D·∇c dx, which is zero here.
- **Corner:** a fourth term, the recombination at nodes that a face shares with a c = 0 face. It is below 1e-7 here.

Every term is computed from the solution at each step, none as a leftover: SurfaceFlux by FESTIM, the exact flux by `exact_flux.py` or `CustomQuantity`, the piling up from ∫ w (c + c_t) dx, and the reading error from its facet integrals. On every face, mesh and step, SurfaceFlux − (exact + piling up + reading error + corner) is below 1e-10 of SurfaceFlux.

2D, 32², recombination bottom. Outflow sign; on the plasma face, the absorbed flux, from which piling up and reading error are subtracted.

| face | t | `SurfaceFlux` | exact | piling up | reading error |
|---|---|---|---|---|---|
| bottom (K_r c²) | 0.1 | 1.54e-4 | 1e-11 | 1.53e-4 | 1.7e-6 |
| bottom | 4 | 2.95e-2 | 7.9e-6 | 2.79e-2 | 1.6e-3 |
| bottom | 200 | 1.29e-2 | 1.29e-4 | 0 | 1.28e-2 |
| left (zero flux) | 0.01 | 5.2e-3 | 0 | 0.146 | −0.141 |
| left | 200 | −1.28e-2 | 0 | 0 | −1.28e-2 |
| top, absorbed | 0.01 | 9.49 | 10.88 | 1.28 | 0.11 |
| top, absorbed | 200 | 2.48 | 2.72 | 0 | 0.24 |
| right (c = 0) | 0.01 / 200 | 0.98 / 2.48 | 1.20 / 2.72 | 0.03 / 0 | −0.25 / −0.24 |

- **Recombination bottom:** in the transient, `SurfaceFlux` reads the H piling up, as in 1D. At steady state it reads the reading error, which halves with h (0.025, 0.0128, 0.0065 on 16², 32², 64²).
- **Zero-flux face:** H piles up next to it, but arrives along the face. `SurfaceFlux` does not see this, and the jump term cancels most of the piling up (0.146 − 0.141). At steady state only the reading error is left. With the recombination bottom, it is equal and opposite to the bottom's.
- **Top and right:** the reading error is about ∓0.25 at every time and on every mesh. It comes from the cells at the corner, where a c = 1 node and a c = 0 node are one cell apart.
- **Particle balance:** over all faces, side and split cancel. With `SurfaceFlux`, absorbed − (outflows + dI/dt) is therefore exactly −Σ (piling up + jump) over all faces, here to 1e-13. At t = 0.01: −1.17 = −1.46 + 0.28. At steady state: 7e-6 with the recombination bottom, where the jumps of the bottom and left faces cancel, and 0.037 with the c = 0 bottom.

3D, 16³, recombination bottom, on all six faces. The two gaps read the same, and so do the two zero-flux faces, so each pair has one row.

| face | t | `SurfaceFlux` | exact | piling up | reading error |
|---|---|---|---|---|---|
| bottom (K_r c²) | 0.1 | 2.14e-4 | 5e-12 | 2.17e-4 | −2.9e-6 |
| bottom | 4 | 3.27e-2 | 2.2e-6 | 3.12e-2 | 1.5e-3 |
| bottom | 200 | 2.16e-2 | 3.0e-5 | 0 | 2.16e-2 |
| x = 0, y = 0 (zero flux), each | 0.01 | 1.36e-2 | 0 | 0.243 | −0.230 |
| x = 0, y = 0, each | 200 | −1.08e-2 | 0 | 0 | −1.08e-2 |
| top, absorbed | 0.01 | 8.35 | 10.65 | 2.32 | −0.02 |
| top, absorbed | 200 | 3.18 | 3.53 | 0 | 0.35 |
| gaps x = 1, y = 1 (c = 0), each | 0.01 / 200 | 0.557 / 1.59 | 0.695 / 1.77 | 0.088 / 0 | −0.225 / −0.173 |

- **The 3D picture is the same as in 2D.** The recombination bottom reads the piling up during the transient and the reading error at steady state. That reading error is O(h): 0.040, 0.022 and 0.015 on 8³, 16³ and 24³.
- **Zero-flux faces:** the jump term cancels most of the piling up next to them.
- **Top and gaps:** the reading error does not shrink with refinement. On the top it is 0.25, 0.35 and 0.39 on 8³, 16³ and 24³. It comes from the cells along the edges where c = 1 meets c = 0.
- **Particle balance:** with `SurfaceFlux`, absorbed − (outflows + dI/dt) = −Σ (piling up + jump), to 1e-13. At t = 0.01: −2.05 = −2.98 + 0.93. At steady state: 7e-6 with the recombination bottom and 0.086 (2.4 %) with the c = 0 bottom.

**Figures** (in `results/`):
- `fig_1d.png`: the outlet and the plasma face in the four 1D cases. `SurfaceFlux`, the exact flux, the H piling up in the surface node's share and the sink in it, and their sum, which lies on top of `SurfaceFlux`. In every 1D case and mesh, `SurfaceFlux` − (exact + piling up + sink) is below 5e-12 of the largest `SurfaceFlux`.
- `fig_1d_balance.png`, `fig_2d_balance.png`, `fig_3d_balance.png`: every term of the balance against time, with exact fluxes (left) and with `SurfaceFlux` (middle), and the residual of both (right).
- `fig_2d_parts.png`, `fig_3d_parts.png`: the same as `fig_1d.png` on every face: `SurfaceFlux`, the exact flux, the H piling up in the face's share, the reading error, and their sum.
- `fig_2d_walls.png`, `fig_3d_walls.png`: `SurfaceFlux` vs exact through every wall.
- `fig_meshes.png`: `SurfaceFlux` and the exact flux on every mesh: 1D (25, 50, 100, 200 cells), 2D (16², 32², 64²) and 3D (8³, 16³, 24³), recombination outlet, plus the 1D c = 0 outlet and sink cases. The exact flux is the same on every mesh, except on the top and c = 0 faces next to the c = 1 / c = 0 edge (a singularity of these toy cases). On the K_r c² outlet, `SurfaceFlux` is too high by O(h) while H piles up (the transient peak halves when h halves). It stays too high by O(h) at steady state with the 1D sink and in 2D and 3D (the reading error). Only in 1D without a sink does it reach the exact flux at steady state.

## Why

**1D.** The equation of the outlet node, with test function φ_N, is:

```
−⟨D⟩ c_h'  =  J_exact  +  ∫ φ_N ∂(c + c_t)/∂t dx  +  ∫ φ_N k_s c dx
```

Its left side is what `SurfaceFlux` reads, up to the ratio of D at the wall to the average of D over the cell. So:

```
SurfaceFlux = exact + (H piling up in the outlet node's share) + (sink in it)
```

That share is the last cell weighted by φ_N, about half a cell. On a fixed-concentration surface, the same holds with opposite signs.

**2D/3D.** The surface nodes' balance takes the flow from every cell around them, with each cell's whole gradient. `SurfaceFlux` takes only the cells with a facet on the surface, and only the normal component at that facet. Integrating the node balance by parts cell by cell, their difference is:
- the jumps of the normal flux across the interior faces of the surface layer;
- the flux through neighbouring faces within that layer;
- ∫ φ ∇D·∇c (zero here).

None of these vanish at steady state. They are O(h) relative to the flow passing through the surface cells, not to the flux through the surface. This explains the 100× on the recombination face, along which H flows towards the c = 0 corner, and the nonzero readings on zero-flux faces. Where the solution is singular (the c = 1 / c = 0 corner), they do not shrink with h. `decompose.py` computes each term per face, and the results above show where each one dominates.

## Suggestions

- **A conservative flux export.** For fixed-concentration surfaces, the residual of `model.formulation` with w = sum of the surface's hat functions, as in `exact_flux.py`. It costs one assembly per export and no extra solve. For flux boundary conditions, export the boundary-condition expression. The solver evaluates this residual at every Newton iteration, but `set_bc` overwrites the rows of fixed-concentration nodes, so the value is currently discarded.
- **Document the limitation.** `SurfaceFlux` is −D∇c·n of the cell behind the facet. It is not conservative, and should not be used for small fluxes, transient outflows, or particle balances.
