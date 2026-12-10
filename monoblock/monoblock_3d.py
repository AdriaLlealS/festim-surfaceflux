"""Simplified 3D monoblock: does the coolant-flux peak need the pipe extrusion?

Delaporte-Mathurin et al., Nucl. Fusion 64 (2024) 026003, report that the permeation
flux to the coolant "reaches a maximum close to 1e5 s, and next decreases due to the
desorption from the top surface of extrusion of the CuCrZr pipe between monoblocks".
This case removes that surface: a layered slab with a flat cooling channel and no
extrusion. The paper's parameters and boundary conditions are kept otherwise.

Quarter of a monoblock of thickness e = 4 mm (along the pipe) and width w = 23 mm:

    x: depth from the plasma surface, W 0-5 mm | Cu 5-6 mm | CuCrZr 6-7.5 mm
    y: along the pipe, 0 <= y <= e/2       (y = 0: symmetry plane)
    z: toroidal,       0 <= z <= w/2       (z = 0: symmetry plane)

    x = 0       plasma surface: c = phi R_p / D_W(T)
    x = 7.5 mm  coolant: outflow K_r(T) c^2 (CuCrZr, Anderl 1999)
    y = e/2     poloidal gap: c = 0 on W and Cu (instantaneous recombination);
                the end of the CuCrZr layer is insulated (no extrusion)
    z = w/2     toroidal gap: c = 0 on W; Cu and CuCrZr insulated
    --stub      the paper's geometry at the gap instead: the CuCrZr layer continues
                0.5 mm into the gap; its top surface (x = 6 mm, the paper's
                Gamma_top_pipe) has c = 0 and its mid-gap end is insulated

Temperature: T(x) on the axis of the paper's cross-section (temperature_axis_e4.csv,
steady heat transfer, 10 MW/m2, h = 7e4 W/m2/K, 323 K coolant), uniform in y and z.
Materials (D, Sieverts solubility), traps, phi, R_p and K_r: the values of the paper's
code. Interfaces: continuity of c/S (Nitsche). Transient from an empty monoblock to 1e7 s.

Every surface flux is computed twice per step: FESTIM's SurfaceFlux (-D grad c . n of
the P1 solution, "sf_") and the exact outflow ("exact_", exact_flux_multimaterial.py).
Writes OUT/timeseries.csv (whole monoblock = 4 quarters, H/s) and OUT/case.json.

    mpiexec -n 24 python monoblock_3d.py --out DIR [--stub] [--final-time 1e7]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from mpi4py import MPI

import festim as F
from exact_flux_multimaterial import flux_recorder

COMM = MPI.COMM_WORLD
HERE = Path(__file__).resolve().parent
TOL = 1e-10  # m

# parameters of the paper's code (SI units, energies in eV)
ATOM_DENSITY = {"W": 6.3222e28, "Cu": 8.4912e28, "CuCrZr": 2.6096e28}
TRANSPORT = {  # D = D_0 exp(-E_D/kT), S = S_0 exp(-E_S/kT)
    "W": dict(D_0=4.1e-7, E_D=0.39, S_0=1.87e24, E_S=1.04),
    "Cu": dict(D_0=6.6e-7, E_D=0.387, S_0=3.14e24, E_S=0.572),
    "CuCrZr": dict(D_0=3.92e-7, E_D=0.418, S_0=4.28e23, E_S=0.387),
}
TRAPS = (  # name, material, k_0 (m3/s), p_0 (1/s), E_p (eV), density (at. fr.); E_k = E_D
    ("trap1_W", "W", 8.96e-17, 1e13, 0.87, 1.3e-3),
    ("trap2_W", "W", 8.96e-17, 1e13, 1.00, 4e-4),
    ("trap_Cu", "Cu", 6e-17, 8e13, 0.50, 5e-5),
    ("trap_CuCrZr", "CuCrZr", 1.2e-16, 8e13, 0.85, 5e-5),
)
PHI_IMP, R_P = 1.61e22, 9.52e-10  # implanted flux (H/m2/s), implantation depth (m)
KR_CUCRZR = (2.9e-14, 1.92)  # m4/s, eV

# geometry (m)
X_CU, X_CUCRZR, L = 5e-3, 6e-3, 7.5e-3
LAYERS = (("W", 0.0, X_CU), ("Cu", X_CU, X_CUCRZR), ("CuCrZr", X_CUCRZR, L))
E, HALF_W = 4e-3, 11.5e-3
STUB = 0.5e-3  # extrusion into the 1 mm gap, up to the mid-gap symmetry plane
DELTA = 1e-4  # refined strip below the plasma surface

# mesh: cells per segment (the coarse mesh of our 2D/3D monoblock studies)
N_DEPTH = (10, 59, 10, 12)  # W top 0.1 mm, rest of W, Cu, CuCrZr
N_Y, N_STUB, N_Z = 20, 8, 30

MILESTONES = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]


def say(*a):
    if COMM.rank == 0:
        print(*a, flush=True)


def vertices(stub):
    x = np.unique(np.concatenate([
        np.linspace(0, DELTA, N_DEPTH[0] + 1), np.linspace(DELTA, X_CU, N_DEPTH[1] + 1),
        np.linspace(X_CU, X_CUCRZR, N_DEPTH[2] + 1), np.linspace(X_CUCRZR, L, N_DEPTH[3] + 1)]))
    y = 0.5 * E * np.sin(0.5 * np.pi * np.linspace(0, 1, N_Y + 1))  # refined towards the gap
    if stub:
        r = np.linspace(0, 1, N_STUB + 1)[1:]
        y = np.concatenate([y, 0.5 * E + STUB * (1 - np.cos(0.5 * np.pi * r))])
    z = HALF_W * np.sin(0.5 * np.pi * np.linspace(0, 1, N_Z + 1))
    return x, y, z


def build_mesh(stub):
    verts = vertices(stub)
    n = [len(v) - 1 for v in verts]
    box = dmesh.create_box(COMM, [np.zeros(3), np.ones(3)], n, dmesh.CellType.tetrahedron)
    g = box.geometry.x
    for i, v in enumerate(verts):
        g[:, i] = np.interp(g[:, i], np.linspace(0, 1, n[i] + 1), v)
    if not stub:
        return box
    tdim = box.topology.dim
    box.topology.create_connectivity(tdim, 0)
    cells = np.arange(box.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = dmesh.compute_midpoints(box, tdim, cells)
    keep = np.flatnonzero((mid[:, 1] < 0.5 * E) | (mid[:, 0] > X_CUCRZR))  # W, Cu end at the gap
    return dmesh.create_submesh(box, tdim, keep.astype(np.int32))[0]


def surfaces(stub):
    """{name: (locator, boundary condition, material of the volume it bounds)}.

    Planes that cross the layers are split per material: in the multi-material problem
    every surface bounds one volume."""
    def face(axis, value):
        return lambda x: np.abs(x[axis] - value) < TOL

    def depth(a, b):
        return lambda x: (x[0] >= a - TOL) & (x[0] <= b + TOL)

    def on(plane, m):
        a, b = {k: (a, b) for k, a, b in LAYERS}[m]
        return lambda x: plane(x) & depth(a, b)(x)

    gap = face(1, 0.5 * E)
    s = {
        "plasma": (face(0, 0.0), "dirichlet", "W"),
        "coolant": (face(0, L), "recomb", "CuCrZr"),
        "gap_W": (on(gap, "W"), "dirichlet", "W"),
        "gap_Cu": (on(gap, "Cu"), "dirichlet", "Cu"),
    }
    if stub:
        s["top_pipe"] = (lambda x: face(0, X_CUCRZR)(x) & (x[1] >= 0.5 * E - TOL), "dirichlet",
                         "CuCrZr")
        s["stub_end"] = (face(1, 0.5 * E + STUB), "insulated", "CuCrZr")
    else:
        s["pipe_end"] = (on(gap, "CuCrZr"), "insulated", "CuCrZr")
    for m, _, _ in LAYERS:
        s[f"toroidal_{m}"] = (on(face(2, HALF_W), m), "dirichlet" if m == "W" else "insulated", m)
    for m, _, _ in LAYERS:
        s[f"symmetry_y_{m}"] = (on(face(1, 0.0), m), "insulated", m)
        s[f"symmetry_z_{m}"] = (on(face(2, 0.0), m), "insulated", m)
    return s


def temperature(msh):
    depth, T_axis = np.loadtxt(HERE / "temperature_axis_e4.csv", delimiter=",", skiprows=1).T
    T = fem.Function(fem.functionspace(msh, ("Lagrange", 1)))
    T.interpolate(lambda x: np.interp(x[0], depth, T_axis))
    return T, float(T_axis[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", help="the paper's pipe extrusion")
    parser.add_argument("--final-time", type=float, default=MILESTONES[-1])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if COMM.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()

    msh = build_mesh(args.stub)
    T, T_plasma = temperature(msh)
    mats = {m: F.Material(D_0=p["D_0"], E_D=p["E_D"], K_S_0=p["S_0"], E_K_S=p["E_S"],
                          name=m, solubility_law="sievert") for m, p in TRANSPORT.items()}
    vols = {m: F.VolumeSubdomain(id=i + 1, material=mats[m],
                                 locator=lambda x, a=a, b=b: (x[0] >= a - TOL) & (x[0] <= b + TOL))
            for i, (m, a, b) in enumerate(LAYERS)}
    spec = surfaces(args.stub)
    surfs = {k: F.SurfaceSubdomain(id=101 + i, locator=loc)
             for i, (k, (loc, _, _)) in enumerate(spec.items())}
    kinds = {k: kind for k, (_, kind, _) in spec.items()}

    H = F.Species("H", subdomains=list(vols.values()))
    species, reactions = [H], []
    for name, m, k_0, p_0, E_p, frac in TRAPS:
        trapped = F.Species(name, mobile=False, subdomains=[vols[m]])
        empty = F.ImplicitSpecies(n=frac * ATOM_DENSITY[m], others=[trapped], name=f"empty_{name}")
        reactions.append(F.ArrheniusReaction(reactant=[H, empty], product=[trapped], k_0=k_0,
                                             E_k=TRANSPORT[m]["E_D"], p_0=p_0, E_p=E_p,
                                             volume=vols[m]))
        species.append(trapped)

    D_W = TRANSPORT["W"]["D_0"] * np.exp(-TRANSPORT["W"]["E_D"] / (F.k_B * T_plasma))
    c0 = PHI_IMP * R_P / D_W
    Kr_0, E_Kr = KR_CUCRZR
    bcs = [F.ParticleFluxBC(subdomain=surfs["coolant"], species=H, species_dependent_value={"c": H},
                            value=lambda T, c: -Kr_0 * ufl.exp(-E_Kr / (F.k_B * T)) * c**2)]
    for k, kind in kinds.items():
        if kind == "dirichlet":
            bcs.append(F.FixedConcentrationBC(subdomain=surfs[k], species=H,
                                              value=c0 if k == "plasma" else 0.0))

    exports = {f"sf_{k}": F.SurfaceFlux(field=H, surface=s) for k, s in surfs.items()}
    inventory = [F.TotalVolume(field=s, volume=v) for s in species for v in s.subdomains]

    # Newton tolerance: residual entries scale with the cell area across the plasma surface
    atol = 1e10 * (0.5 * E / N_Y) * (HALF_W / N_Z)
    milestones = [m for m in MILESTONES if m < args.final_time] + [args.final_time]
    settings = F.Settings(atol=atol, rtol=1e-10, max_iterations=30, transient=True,
                          final_time=args.final_time,
                          stepsize=F.Stepsize(initial_value=1.0, growth_factor=1.1,
                                              cutback_factor=0.8, target_nb_iterations=4,
                                              milestones=milestones))
    model = F.HydrogenTransportProblemDiscontinuous(
        mesh=F.Mesh(mesh=msh), subdomains=list(vols.values()) + list(surfs.values()),
        species=species, reactions=reactions, temperature=T, boundary_conditions=bcs,
        settings=settings, exports=list(exports.values()) + inventory,
        interfaces=[F.Interface(21, (vols["W"], vols["Cu"]), penalty_term=10.0, method="nitsche"),
                    F.Interface(22, (vols["Cu"], vols["CuCrZr"]), penalty_term=10.0,
                                method="nitsche")])
    model.show_progress_bar = False
    model.initialise()
    volume_of = {k: vols[m] for k, (_, _, m) in spec.items()}
    exact = flux_recorder(model, H, surfs, kinds, volume_of, KR_CUCRZR)
    info = dict(stub=args.stub, e=E, w=2 * HALF_W, T_plasma=T_plasma, c0=c0, atol=atol,
                surface_bc=kinds, mpi_ranks=COMM.size,
                n_cells=COMM.allreduce(msh.topology.index_map(3).size_local))
    say(json.dumps(info))

    def dump(done=False):
        """Write the time series so far (whole monoblock = 4 quarters, H/s)."""
        if COMM.rank != 0:
            return
        quarters = 4.0
        n = len(exact["t"])
        cols = {"t": np.array(exact["t"]),
                "inventory": quarters * np.sum([np.array(q.data[:n]) for q in inventory], axis=0)}
        for k in kinds:
            cols[f"sf_{k}"] = quarters * np.array(exports[f"sf_{k}"].data[:n])
            cols[f"exact_{k}"] = quarters * np.array(exact[k][:n])
        np.savetxt(out / "timeseries.csv", np.column_stack(list(cols.values())), delimiter=",",
                   header=",".join(cols), comments="")
        info.update(n_steps=n_steps, n_fail=n_fail, done=done,
                    wall_time_s=round(time.perf_counter() - tic, 1))
        (out / "case.json").write_text(json.dumps(info, indent=2))

    n_steps = n_fail = 0
    while model.t.value < args.final_time * (1 - 1e-9):
        t_old, dt_old = float(model.t.value), float(model.dt.value)
        try:
            model.iterate()
        except Exception as err:  # Newton failure: restore the step and halve dt
            n_fail += 1
            if n_fail > 100:
                raise
            model.t.value = t_old
            for vol in model.volume_subdomains:
                vol.u.x.array[:] = vol.u_n.x.array[:]
            model.dt.value = 0.5 * dt_old
            say(f"retry at t = {t_old:.3e} s, dt -> {model.dt.value:.3e} ({type(err).__name__})")
            continue
        n_steps += 1
        if n_steps % 20 == 0:
            say(f"step {n_steps}  t = {float(model.t.value):.3e} s  "
                f"wall {time.perf_counter() - tic:.0f} s")
            dump()

    dump(done=True)
    if COMM.rank == 0:
        print("DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
