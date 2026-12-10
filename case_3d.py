"""3D: as case_2d.py, on a quarter monoblock without pipe.

Unit cube, D = 1, one trap (as case_1d.py), transient from an empty cube to steady
state, structured tetrahedral mesh n x n x n.
top    (z = 1): c = 1 (plasma)
gap_x  (x = 1), gap_y (y = 1): c = 0 (gaps)
bottom (z = 0): recombination, outflow K_r c^2 (--outlet recomb), or c = 0 (--outlet zero)
sym_x  (x = 0), sym_y (y = 0): no boundary condition (zero flux, symmetry planes)

Writes case_3d_<outlet>_<n>.csv, as case_2d.py (with the terms of decompose.py).
"""

import argparse

import numpy as np
import pandas as pd
from dolfinx.mesh import create_unit_cube
from mpi4py import MPI

import festim as F
from decompose import Decomposition
from exact_flux import ExactFlux

KR = 1e-3
N_TRAP, K, P = 10.0, 10.0, 1.0

parser = argparse.ArgumentParser()
parser.add_argument("--outlet", choices=["recomb", "zero"], default="recomb")
parser.add_argument("--n", type=int, default=16)
args = parser.parse_args()

model = F.HydrogenTransportProblem()
model.show_progress_bar = False
model.mesh = F.Mesh(create_unit_cube(MPI.COMM_WORLD, args.n, args.n, args.n))
volume = F.VolumeSubdomain(id=1, material=F.Material(D_0=1.0, E_D=0.0))
faces = {
    "top": F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[2], 1.0)),
    "gap_x": F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[0], 1.0)),
    "gap_y": F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[1], 1.0)),
    "bottom": F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[2], 0.0)),
    "sym_x": F.SurfaceSubdomain(id=5, locator=lambda x: np.isclose(x[0], 0.0)),
    "sym_y": F.SurfaceSubdomain(id=6, locator=lambda x: np.isclose(x[1], 0.0)),
}
model.subdomains = [volume, *faces.values()]

H = F.Species("H")
trapped = F.Species("trapped", mobile=False)
empty = F.ImplicitSpecies(n=N_TRAP, others=[trapped])
model.species = [H, trapped]
model.reactions = [F.ArrheniusReaction(reactant=[H, empty], product=[trapped], k_0=K, E_k=0.0,
                                       p_0=P, E_p=0.0, volume=volume)]
model.temperature = 500.0

bcs = [F.FixedConcentrationBC(subdomain=faces[k], value=0.0, species=H) for k in ("gap_x", "gap_y")]
if args.outlet == "recomb":
    bcs.append(F.ParticleFluxBC(subdomain=faces["bottom"], value=lambda c: -KR * c**2,
                                species=H, species_dependent_value={"c": H}))
else:
    bcs.append(F.FixedConcentrationBC(subdomain=faces["bottom"], value=0.0, species=H))
bcs.append(F.FixedConcentrationBC(subdomain=faces["top"], value=1.0, species=H))  # last: c = 1 on shared edges
model.boundary_conditions = bcs

exported = {k: F.SurfaceFlux(field=H, surface=s) for k, s in faces.items()}
mobile = F.TotalVolume(field=H, volume=volume)
trap = F.TotalVolume(field=trapped, volume=volume)
model.exports = [*exported.values(), mobile, trap]
if args.outlet == "recomb":
    recombination = F.CustomQuantity(expr=lambda **kw: KR * kw["H"] ** 2,
                                     subdomain=faces["bottom"], title="K_r c^2")
    model.exports.append(recombination)

model.settings = F.Settings(
    atol=1e-12, rtol=1e-10, final_time=200.0,
    stepsize=F.Stepsize(1e-4, growth_factor=1.05, cutback_factor=0.8, target_nb_iterations=4))

model.initialise()
fixed = ["top", "gap_x", "gap_y"] + (["bottom"] if args.outlet == "zero" else [])
exact = ExactFlux(model, H, [faces[k] for k in fixed])
kinds = {k: "fixed" if k in fixed else "flux" if k == "bottom" else "none" for k in faces}
parts = Decomposition(model, H, [trapped], faces, kinds, D=1.0,
                      outflows={"bottom": lambda c: KR * c**2} if args.outlet == "recomb" else None)
model.run()

table = {"t": exact.t}
for k, s in faces.items():
    table[f"exported_{k}"] = exported[k].data
    if k in fixed:
        table[f"exact_{k}"] = exact.data[s.id]
    elif k == "bottom":
        table[f"exact_{k}"] = recombination.data
    else:
        table[f"exact_{k}"] = 0.0
table["inventory"] = np.add(mobile.data, trap.data)
for k in faces:  # parts of SurfaceFlux, see decompose.py
    for name, values in parts.data[k].items():
        table[f"{name}_{k}"] = values
pd.DataFrame(table).to_csv(f"case_3d_{args.outlet}_{args.n}.csv", index=False)
