"""1D: SurfaceFlux counts what happens next to a surface as flux through it.

Slab 0 < x < 1, D = 1, one trap, transient from an empty slab to steady state.
x = 0 (plasma): c = 1.
x = 1 (outlet): recombination, outflow K_r c^2 (--outlet recomb), or c = 0 (--outlet zero).
--sink: adds a volume sink k_s c (H -> nothing), e.g. losses to the side of a 3D part.

Writes case_1d_<outlet>_<sink>_<cells>.csv: per time step, the outflow through each
surface from FESTIM's SurfaceFlux ("exported") and the exact one, the inventory
(mobile + trapped) and the sink. Exact = FESTIM's own CustomQuantity K_r c^2 on the
recombination outlet (the outflow the solver imposes), and the solver's residual
(exact_flux.py) on c = const surfaces.

Also, for each surface node, the H held and the H removed by the sink in its share of
the wall cell: integrals weighted by the node's hat function phi (1 at the surface, 0
one cell in). In 1D with constant D, on both surfaces (outflow positive, so inflow < 0):
    SurfaceFlux = exact + d/dt int phi (c + c_t) dx + int phi k_s c dx
"""

import argparse

import numpy as np
import pandas as pd
import ufl

import festim as F
from exact_flux import ExactFlux

KR = 1e-3                       # recombination coefficient at the outlet
N_TRAP, K, P = 10.0, 10.0, 1.0  # trap density, trapping and detrapping rates
K_SINK = 1.0                    # volume sink rate with --sink

parser = argparse.ArgumentParser()
parser.add_argument("--outlet", choices=["recomb", "zero"], default="recomb")
parser.add_argument("--sink", action="store_true")
parser.add_argument("--cells", type=int, default=50)
args = parser.parse_args()

model = F.HydrogenTransportProblem()
model.show_progress_bar = False
model.mesh = F.Mesh1D(np.linspace(0.0, 1.0, args.cells + 1))
volume = F.VolumeSubdomain1D(id=1, borders=[0.0, 1.0], material=F.Material(D_0=1.0, E_D=0.0))
plasma = F.SurfaceSubdomain1D(id=1, x=0.0)
outlet = F.SurfaceSubdomain1D(id=2, x=1.0)
model.subdomains = [volume, plasma, outlet]

H = F.Species("H")
trapped = F.Species("trapped", mobile=False)
empty = F.ImplicitSpecies(n=N_TRAP, others=[trapped])
model.species = [H, trapped]
model.reactions = [F.ArrheniusReaction(reactant=[H, empty], product=[trapped], k_0=K, E_k=0.0,
                                       p_0=P, E_p=0.0, volume=volume)]
if args.sink:
    model.reactions.append(F.ArrheniusReaction(reactant=[H], k_0=K_SINK, E_k=0.0, volume=volume))
model.temperature = 500.0

model.boundary_conditions = [F.FixedConcentrationBC(subdomain=plasma, value=1.0, species=H)]
if args.outlet == "recomb":
    model.boundary_conditions.append(F.ParticleFluxBC(
        subdomain=outlet, value=lambda c: -KR * c**2, species=H, species_dependent_value={"c": H}))
else:
    model.boundary_conditions.append(F.FixedConcentrationBC(subdomain=outlet, value=0.0, species=H))

exported = {"plasma": F.SurfaceFlux(field=H, surface=plasma),
            "outlet": F.SurfaceFlux(field=H, surface=outlet)}
mobile = F.TotalVolume(field=H, volume=volume)
trap = F.TotalVolume(field=trapped, volume=volume)
model.exports = [*exported.values(), mobile, trap]
if args.outlet == "recomb":
    recombination = F.CustomQuantity(expr=lambda **kw: KR * kw["H"] ** 2, subdomain=outlet,
                                     title="K_r c^2")
    model.exports.append(recombination)


def hat(x0):
    """Hat function of the mesh node at x0: 1 there, 0 one cell away."""
    return lambda x: ufl.max_value(0.0, 1.0 - abs(x[0] - x0) * args.cells)


wall = {}  # H held and H removed by the sink in each surface node's share
for name, x0 in (("plasma", 0.0), ("outlet", 1.0)):
    wall[f"wall_inventory_{name}"] = F.CustomQuantity(
        expr=lambda phi=hat(x0), **kw: phi(kw["x"]) * (kw["H"] + kw["trapped"]),
        subdomain=volume, title=f"H in the {name} node's share")
    if args.sink:
        wall[f"wall_sink_{name}"] = F.CustomQuantity(
            expr=lambda phi=hat(x0), **kw: phi(kw["x"]) * K_SINK * kw["H"],
            subdomain=volume, title=f"sink in the {name} node's share")
model.exports += list(wall.values())

model.settings = F.Settings(
    atol=1e-12, rtol=1e-10, final_time=200.0,
    stepsize=F.Stepsize(1e-4, growth_factor=1.05, cutback_factor=0.8, target_nb_iterations=4))

model.initialise()
exact = ExactFlux(model, H, [plasma] if args.outlet == "recomb" else [plasma, outlet])
model.run()

pd.DataFrame({
    "t": exact.t,
    "exported_plasma": exported["plasma"].data,
    "exported_outlet": exported["outlet"].data,
    "exact_plasma": exact.data[plasma.id],
    "exact_outlet": recombination.data if args.outlet == "recomb" else exact.data[outlet.id],
    "inventory": np.add(mobile.data, trap.data),
    "sink": K_SINK * np.array(mobile.data) if args.sink else 0.0,
    **{key: export.data for key, export in wall.items()},
}).to_csv(f"case_1d_{args.outlet}_{'sink' if args.sink else 'nosink'}_{args.cells}.csv", index=False)
