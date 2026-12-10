"""Minimal example: SurfaceFlux misses the source in the last half cell.

Steady state, -D c'' = S on 0 < x < 1, c = 0 at both ends, D = 1, S = 1.
The outflow at each end is S L / 2 = 0.5, and the P1 solution is exact at the nodes on
any mesh. SurfaceFlux reads -D c_h' of the cell next to the surface, which is the
average flux over that cell, S (L - h) / 2. The consistent flux (exact_flux.py), the
outflow the discrete equations balance at the surface node, is S L / 2 on any mesh.
"""

import numpy as np

import festim as F
from exact_flux import ExactFlux

for n_cells in (10, 100):
    model = F.HydrogenTransportProblem()
    model.show_progress_bar = False
    model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, n_cells + 1))
    volume = F.VolumeSubdomain1D(id=1, borders=[0.0, 1.0], material=F.Material(D_0=1.0, E_D=0.0))
    left = F.SurfaceSubdomain1D(id=1, x=0.0)
    right = F.SurfaceSubdomain1D(id=2, x=1.0)
    model.subdomains = [volume, left, right]
    H = F.Species("H")
    model.species = [H]
    model.temperature = 500.0
    model.sources = [F.ParticleSource(value=1.0, volume=volume, species=H)]
    model.boundary_conditions = [
        F.FixedConcentrationBC(subdomain=s, value=0.0, species=H) for s in (left, right)
    ]
    flux = {s.id: F.SurfaceFlux(field=H, surface=s) for s in (left, right)}
    model.exports = list(flux.values())
    model.settings = F.Settings(atol=1e-12, rtol=1e-12, transient=False)

    model.initialise()
    consistent = ExactFlux(model, H, [left, right])
    model.run()

    print(f"{n_cells} cells (exact outflow 0.5 at each end, total source 1):")
    for s, name in ((left, "x = 0"), (right, "x = 1")):
        print(f"  {name}: SurfaceFlux {flux[s.id].data[-1]:.6f}, "
              f"consistent {consistent.data[s.id][-1]:.6f}")
    print(f"  sum of outflows: SurfaceFlux {sum(f.data[-1] for f in flux.values()):.6f}, "
          f"consistent {sum(d[-1] for d in consistent.data.values()):.6f}")
