"""Exact surface outflows of a FESTIM 2.2 HydrogenTransportProblemDiscontinuous.

The multi-material version of ../exact_flux.py. Each volume has its own residual F_vol
(vol.F); a surface's outflow is computed from the residual of the volume it bounds:

  fixed concentration: -F_vol(u; w), w = 1 on the H dofs of `vol` lying on the surface
      (dofs shared by several such surfaces of one volume are split equally). This is
      the outflow the boundary condition supplies, and it closes the particle balance
      absorbed = outflows + d(inventory)/dt to solver tolerance;
  K_r c^2 surfaces: int K_r(T) c^2 ds, the outflow the boundary condition imposes;
  insulated: 0.
"""

import numpy as np
import scifem
import ufl
from dolfinx import fem

import festim as F


def _indicator(H, vol, surface):
    """1 on the H dofs of `vol` lying on `surface` (found with its locator), 0 elsewhere."""
    V_H = H.subdomain_to_function_space[vol]
    V_c, _ = V_H.collapse()
    ind = np.zeros(vol.u.x.array.size)
    ind[fem.locate_dofs_geometrical((V_H, V_c), surface.locator)[0]] = 1.0
    return ind


def flux_recorder(model, H, surfaces, kinds, volume_of, Kr):
    """Hook on model.post_processing recording the outflow through every surface.

    surfaces: {key: SurfaceSubdomain}; kinds: {key: "dirichlet" | "recomb" | "insulated"};
    volume_of: {key: VolumeSubdomain the surface bounds}; Kr: (K_r0 in m4/s, E_Kr in eV)
    of the "recomb" surfaces. Call after model.initialise(). FESTIM calls post_processing
    after each solve and before u_n is updated, so the time derivative in F is the one
    the solver has just balanced.

    Returns {"t": [...], key: [...]}: outflow per step (H/s in 3D); inflow < 0.
    """
    entity_maps = [sd.cell_map for sd in model.volume_subdomains]
    comm = model.mesh.mesh.comm
    forms, weights, dirichlet = {}, [], {}
    for key, kind in kinds.items():
        if kind == "dirichlet":
            dirichlet.setdefault(volume_of[key], []).append(key)
    for vol, keys in dirichlet.items():
        ind = {k: _indicator(H, vol, surfaces[k]) for k in keys}
        count = np.maximum(sum(ind.values()), 1.0)
        (v,) = vol.F.arguments()
        for k, i in ind.items():
            assert comm.allreduce(int(np.count_nonzero(i))), f"no dofs on surface {k}"
            w = fem.Function(vol.u.function_space)
            w.x.array[:] = i / count
            weights.append(w)
            forms[k] = (-1.0, fem.form(ufl.replace(vol.F, {v: w}), entity_maps=entity_maps))
    Kr_0, E_Kr = Kr
    T = model.temperature_fenics
    for key, kind in kinds.items():
        if kind == "recomb":
            c = H.subdomain_to_post_processing_solution[volume_of[key]]
            forms[key] = (1.0, fem.form(
                Kr_0 * ufl.exp(-E_Kr / (F.k_B * T)) * c**2 * model.ds(surfaces[key].id),
                entity_maps=entity_maps))

    rec = {"t": [], **{k: [] for k in kinds}}
    post_processing = model.post_processing

    def recording_post_processing():
        post_processing()
        rec["t"].append(float(model.t.value))
        for k in kinds:
            sign, form = forms.get(k, (0.0, None))
            rec[k].append(sign * float(scifem.assemble_scalar(form)) if form else 0.0)

    model.post_processing = recording_post_processing
    model._flux_recorder_weights = weights  # keep the coefficients of the forms alive
    return rec
