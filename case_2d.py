"""2D: SurfaceFlux also misreads the flow along and around a surface.

Unit square, D = 1, one trap (as case_1d.py), transient from an empty square to
steady state, structured triangle mesh n x n.
top    (y = 1): c = 1 (plasma)
right  (x = 1): c = 0 (gap)
bottom (y = 0): recombination, outflow K_r c^2 (--outlet recomb), or c = 0 (--outlet zero)
left   (x = 0): no boundary condition (zero flux)

Writes case_2d_<outlet>_<n>.csv: per time step and face, the outflow from FESTIM's
SurfaceFlux ("exported") and the exact one (K_r c^2 from FESTIM's own CustomQuantity
on the recombination face, the solver's residual on c = const faces, 0 on the face
without boundary condition), and the inventory (mobile + trapped). Also, per face, the
terms of decompose.py, which split SurfaceFlux into the exact flux, the H piling up in
the face's share of the surface layer, and the reading error.
"""

import argparse

import numpy as np
import pandas as pd
from dolfinx.mesh import create_unit_square
from mpi4py import MPI

import festim as F
from decompose import Decomposition
from exact_flux import ExactFlux

KR = 1e-3
N_TRAP, K, P = 10.0, 10.0, 1.0

parser = argparse.ArgumentParser()
parser.add_argument("--outlet", choices=["recomb", "zero"], default="recomb")
parser.add_argument("--n", type=int, default=32)
args = parser.parse_args()

model = F.HydrogenTransportProblem()
model.show_progress_bar = False
model.mesh = F.Mesh(create_unit_square(MPI.COMM_WORLD, args.n, args.n))
volume = F.VolumeSubdomain(id=1, material=F.Material(D_0=1.0, E_D=0.0))
faces = {
    "top": F.SurfaceSubdomain(id=1, locator=lambda x: np.isclose(x[1], 1.0)),
    "right": F.SurfaceSubdomain(id=2, locator=lambda x: np.isclose(x[0], 1.0)),
    "bottom": F.SurfaceSubdomain(id=3, locator=lambda x: np.isclose(x[1], 0.0)),
    "left": F.SurfaceSubdomain(id=4, locator=lambda x: np.isclose(x[0], 0.0)),
}
model.subdomains = [volume, *faces.values()]

H = F.Species("H")
trapped = F.Species("trapped", mobile=False)
empty = F.ImplicitSpecies(n=N_TRAP, others=[trapped])
model.species = [H, trapped]
model.reactions = [F.ArrheniusReaction(reactant=[H, empty], product=[trapped], k_0=K, E_k=0.0,
                                       p_0=P, E_p=0.0, volume=volume)]
model.temperature = 500.0

bcs = [F.FixedConcentrationBC(subdomain=faces["right"], value=0.0, species=H)]
if args.outlet == "recomb":
    bcs.append(F.ParticleFluxBC(subdomain=faces["bottom"], value=lambda c: -KR * c**2,
                                species=H, species_dependent_value={"c": H}))
else:
    bcs.append(F.FixedConcentrationBC(subdomain=faces["bottom"], value=0.0, species=H))
bcs.append(F.FixedConcentrationBC(subdomain=faces["top"], value=1.0, species=H))  # last: c = 1 at the corner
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
fixed = ["top", "right"] + (["bottom"] if args.outlet == "zero" else [])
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
pd.DataFrame(table).to_csv(f"case_2d_{args.outlet}_{args.n}.csv", index=False)
