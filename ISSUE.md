<!-- Text of the issue for festim-dev/FESTIM (template: Bug report). Title:
[BUG] `SurfaceFlux` is not the flux the solver balances: wrong small outflows, spurious peaks, open particle balances
-->

**Describe the bug**

`SurfaceFlux` integrates `-D grad(c) . n` with the gradient of the cell behind each facet. With P1 elements, that is the average flux over the layer of cells along the surface, not the flux through the surface. It differs from the outflow that the discrete equations balance at the surface nodes (the *consistent* boundary flux) by:

1. the hydrogen accumulating in that layer (transients, e.g. traps filling);
2. the hydrogen added or removed there by volume sources and sinks;
3. in 2D and 3D, a reading error from the jumps of the discrete gradient between cells, which does not vanish at steady state.

These terms are O(h), but relative to the storage, sources and tangential flow next to the surface, not to the flux being measured. As a result:
- small outflows, such as permeation to a coolant, can be wrong by orders of magnitude;
- transient outflows show spurious peaks;
- particle balances built from `SurfaceFlux` do not close.

The solution itself is correct; only this post-processing is affected. Inventories are not affected.

Seen with FESTIM 2.2 (conda-forge, dolfinx 0.10), P1 elements, default settings.

**To Reproduce**

1. Get [`mwe_source_1d.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/mwe_source_1d.py) and [`exact_flux.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/exact_flux.py) (about 20 lines, computes the consistent flux) from https://github.com/AdriaLlealS/festim-surfaceflux.
2. Run `python mwe_source_1d.py`. It solves a steady state, `-c'' = 1` on [0, 1] with `c = 0` at both ends. The outflow at each end is 0.5 on any mesh, and the P1 solution is exact at the nodes.
3. See the outflows:

| cells | `SurfaceFlux`, each end | consistent flux, each end | sum of `SurfaceFlux` (source = 1) |
|---|---|---|---|
| 10 | 0.450 | 0.500 | 0.900 |
| 100 | 0.495 | 0.500 | 0.990 |

`SurfaceFlux` misses the source in the last half cell, S h / 2.

With trapping, what accumulates next to a surface can be much larger than what crosses it. The repository has the scripts for these larger cases:
- **1D slab, one trap, recombination outlet** (`K_r c²`): while the traps next to the outlet fill, `SurfaceFlux` there peaks at about 1200× the true outflow. The true outflow rises monotonically (figure 1a).
- **Same slab with a volume sink** (a 1D model of lateral losses): the steady outflow reads 16× too high. It is also *higher* than without the sink, although the sink only removes hydrogen (figure 1b).
- **2D and 3D** (unit square and unit cube, recombination bottom):
  - the steady outflow reads 100× (2D) and 717× (3D) too high;
  - zero-flux faces report a nonzero flux;
  - the particle balance is off by up to 19 % during the transient.
- **Simplified ITER-like monoblock** (3D, 24 MPI ranks): the coolant `SurfaceFlux` peaks at about 15 000× the true outflow (figure 2). The particle balance written with `SurfaceFlux` misses 26 % of the absorbed flux. With consistent fluxes it closes to 4e-10 at every step.

A [5-page note](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/report/surfaceflux_report.pdf) gives the evidence and the analysis of each term. A [paper draft](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/paper/paper.pdf) has the full study.

**Expected behavior**

A surface flux export should return the outflow that the discrete equations balance, so that `absorbed = Σ outflows + d(inventory)/dt + sinks` closes to solver tolerance at every step. That is the consistent Galerkin boundary flux ([Gresho et al. 1987](https://doi.org/10.1002/fld.1650070406); [Hughes et al. 2000](https://doi.org/10.1006/jcph.2000.6577)). COMSOL's default boundary fluxes and the reaction forces of solid mechanics are computed the same way. Per surface it is:

- **Fixed-concentration surface** (strongly imposed): `-F(u; w_S)`. This is the residual of `model.formulation` with the test function replaced by `w_S`, the sum of the hat functions of the surface's dofs. It is the hydrogen the boundary condition supplies or removes to hold those nodes at their value. The Newton solver already assembles this residual, but `set_bc` overwrites those rows.
- **Flux boundary condition** (`ParticleFluxBC`, `SurfaceReactionBC`, weakly imposed Dirichlet): the boundary-condition term itself. For Nitsche, this is the existing `numerical_flux`.
- **Surface with no boundary condition, or with a zero-flux one:** 0.

It costs one scalar assembly per export, compiled once, and no extra solve. It converges as h², against h for the gradient flux.

A PR to follow adds it as an opt-in method; the default does not change:

```python
F.SurfaceFlux(field=H, surface=s, method="consistent")  # default stays "gradient"
```

The PR covers both `HydrogenTransportProblem` and `HydrogenTransportProblemDiscontinuous`, for exterior surfaces in Cartesian coordinates. In the discontinuous problem each subdomain has its own residual, and a surface's flux comes from the residual of the subdomain it bounds.

Two questions for the developers:
- Should `"consistent"` become the default? It would change the results of existing scripts.
- Naming: a `method` argument, or a separate class?

**Screenshots**

![1D slab: SurfaceFlux at the outlet decomposed into the consistent flux, the accumulation in the share and the sink in the share](https://raw.githubusercontent.com/AdriaLlealS/festim-surfaceflux/main/issue_figures/fig_1d_decomposition.png)

*Figure 1.* 1D slab with one trap and a recombination outlet, 50 cells, constant loading from an empty state. The *share* of the outlet node is the cell next to the outlet, weighted by that node's hat function. `SurfaceFlux` (blue) equals the consistent flux (orange, here exactly `K_r c²`) plus the hydrogen accumulating in the share (green), plus, in (b), the hydrogen the sink removes there (yellow). The dashed sum matches `SurfaceFlux` to 1e-13.
- (a) The peak of `SurfaceFlux` is the traps next to the outlet filling. The outflow itself rises monotonically.
- (b) At steady state, the sink in the share makes `SurfaceFlux` 16× the outflow.

![Simplified 3D monoblock: sketch, and coolant flux from SurfaceFlux and from the consistent flux, with and without the pipe extrusion, against the published curve](https://raw.githubusercontent.com/AdriaLlealS/festim-surfaceflux/main/issue_figures/monoblock.png)

*Figure 2.* Simplified 3D monoblock: a W / Cu / CuCrZr slab with the parameters of [Delaporte-Mathurin et al., Nucl. Fusion 64 (2024) 026003](https://doi.org/10.1088/1741-4326/ad1019), without (solid) and with (dashed) the 0.5 mm pipe extrusion into the gap. Grey: the coolant flux of that paper's Fig. 7 (its quarter-monoblock data × 4), where the peak was attributed to the pipe extrusion. `SurfaceFlux` gives a similar peak with or without the extrusion. The consistent flux rises monotonically to steady state, as the comparison principle requires under constant loading from an empty state. It is about 15 000× below `SurfaceFlux` at the peak, and 36× (73× with the extrusion) below it at the end. ([`monoblock/monoblock_3d.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/monoblock/monoblock_3d.py), [`monoblock/exact_flux_multimaterial.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/monoblock/exact_flux_multimaterial.py))
