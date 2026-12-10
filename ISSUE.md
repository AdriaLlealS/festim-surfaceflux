<!-- Text of the issue for festim-dev/FESTIM. Title:
`SurfaceFlux` is not the flux the solver balances: wrong small outflows, spurious peaks, open particle balances
-->

**FESTIM 2.2** (conda-forge, dolfinx 0.10), P1 elements, default settings.

## Summary

`SurfaceFlux` integrates `-D grad(c) . n` with the gradient of the cell behind each facet. With P1 elements, that is the average flux over the cell, not the flux through the surface. It differs from the outflow that the discrete equations balance at the surface nodes (the *consistent* boundary flux) by:

1. the hydrogen accumulating in the layer of cells along the surface (transients, e.g. traps filling);
2. the hydrogen added or removed there by volume sources and sinks;
3. in 2D and 3D, a reading error from the jumps of the discrete gradient between cells, which does not vanish at steady state.

These terms are O(h), but relative to the storage, sources and tangential flow next to the surface, not to the flux being measured. As a result:
- small outflows, such as permeation to a coolant, can be wrong by orders of magnitude;
- transient outflows show spurious peaks;
- particle balances built from `SurfaceFlux` do not close.

Inventories are not affected.

## Minimal example

[`mwe_source_1d.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/mwe_source_1d.py) solves a steady state, `-c'' = 1` on [0, 1] with `c = 0` at both ends. The outflow at each end is 0.5 on any mesh, and the P1 solution is exact at the nodes.

| cells | `SurfaceFlux`, each end | consistent flux, each end | sum of `SurfaceFlux` (source = 1) |
|---|---|---|---|
| 10 | 0.450 | 0.500 | 0.900 |
| 100 | 0.495 | 0.500 | 0.990 |

`SurfaceFlux` misses the source in the last half cell, S h / 2. The discrete solution is right; only the post-processing is wrong.

## Why it matters

With trapping, what accumulates next to a surface can be much larger than what crosses it.

- **1D slab, one trap, recombination outlet** (`K_r c²`): while the traps next to the outlet fill, `SurfaceFlux` there peaks at about 1200× the true outflow. The true outflow rises monotonically.
- **Same slab with a volume sink** (a 1D model of lateral losses): the steady outflow reads 16× too high. It is also *higher* than without the sink, although the sink only removes hydrogen.
- **2D and 3D** (unit square and unit cube, recombination bottom):
  - the steady outflow reads 100× (2D) and 717× (3D) too high;
  - zero-flux faces report a nonzero flux;
  - the particle balance is off by up to 19 % during the transient.
- **Simplified ITER-like monoblock** (3D, 24 MPI ranks): the coolant `SurfaceFlux` peaks at about 15 000× the true outflow. The particle balance written with `SurfaceFlux` misses 26 % of the absorbed flux. With consistent fluxes it closes to 4e-10 at every step.

## Proposed fix (PR to follow)

An opt-in method for `SurfaceFlux`:

```python
F.SurfaceFlux(field=H, surface=s, method="consistent")  # default stays "gradient"
```

- **Fixed-concentration surface** (strongly imposed): `-F(u; w_S)`. This is the residual of `model.formulation` with the test function replaced by `w_S`, the sum of the hat functions of the surface's dofs. It is the hydrogen the boundary condition supplies or removes to hold those nodes at their value. The Newton solver already assembles this residual, but `set_bc` overwrites those rows.
- **Flux boundary condition** (`ParticleFluxBC`, `SurfaceReactionBC`, weakly imposed Dirichlet): the boundary-condition term itself. For Nitsche, this is the existing `numerical_flux`.
- **Surface with no boundary condition, or with a zero-flux one:** 0.

It costs one scalar assembly per export, compiled once, and no extra solve. It closes `absorbed = Σ outflows + d(inventory)/dt + sinks` to solver tolerance, and converges as h², against h for the gradient flux. This is the consistent Galerkin boundary flux ([Gresho et al. 1987](https://doi.org/10.1002/fld.1650070406); [Hughes et al. 2000](https://doi.org/10.1006/jcph.2000.6577)). COMSOL's default boundary fluxes and the reaction forces of solid mechanics are computed the same way.

The PR covers both `HydrogenTransportProblem` and `HydrogenTransportProblemDiscontinuous`, for exterior surfaces in Cartesian coordinates. In the discontinuous problem each subdomain has its own residual, and a surface's flux comes from the residual of the subdomain it bounds. That is how the monoblock fluxes above were computed ([`monoblock/exact_flux_multimaterial.py`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/monoblock/exact_flux_multimaterial.py)).

## Questions

- Should `"consistent"` become the default? It would change the results of existing scripts.
- Naming: a `method` argument, or a separate class?

## More

All scripts, results, the analysis of each term and a paper draft are in https://github.com/AdriaLlealS/festim-surfaceflux (paper: [`paper/paper.pdf`](https://github.com/AdriaLlealS/festim-surfaceflux/blob/main/paper/paper.pdf)).
