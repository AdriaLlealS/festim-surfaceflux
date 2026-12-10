"""Exact outflow through the fixed-concentration surfaces of a FESTIM 2 problem.

FESTIM solves F(u; v) = 0 (model.formulation) for every test function v that is
zero on the fixed-concentration surfaces; on those nodes the equation is replaced
by c = value. So F(u; phi_i) is NOT zero at a fixed-concentration node: it is the
amount of H the boundary condition has to supply to hold c_i at its value, i.e.
the flux through the boundary at that node. With w = sum of the hat functions of
a surface's nodes, -F(u; w) is the outflow through that surface.

It contains everything the solver balances at those nodes (diffusion, d/dt,
trapping, sources, flux BCs on neighbouring faces), so the outflows of all
surfaces add up to -d(inventory)/dt to solver tolerance. In the finite element
literature this is the "consistent" boundary flux, or the reaction force in
structural mechanics.

Usage, after model.initialise() and before model.run():

    exact = ExactFlux(model, H, [left, right])
    model.run()
    exact.data[right.id]   # outflow at every step, same units and sign as SurfaceFlux

Nodes shared by two listed surfaces (a corner between two fixed-concentration
faces) are split equally between them.
"""

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI


class ExactFlux:
    def __init__(self, model, species, surfaces):
        W_sub = species.sub_function_space
        V, _ = W_sub.collapse()
        dofs = {s.id: fem.locate_dofs_geometrical((W_sub, V), s.locator)[0] for s in surfaces}
        n_surfaces = np.zeros(model.u.x.array.size)
        for d in dofs.values():
            n_surfaces[d] += 1

        (v,) = model.formulation.arguments()  # the test function of the mixed space
        self._w, self.forms = [], {}
        for key, d in dofs.items():
            w = fem.Function(model.function_space)  # sum of the hat functions of the surface
            w.x.array[d] = 1.0 / n_surfaces[d]
            self._w.append(w)
            self.forms[key] = fem.form(-ufl.replace(model.formulation, {v: w}))

        self.t, self.data = [], {key: [] for key in dofs}
        comm = model.mesh.mesh.comm
        post_processing = model.post_processing

        def post_processing_and_record():  # called after each solve, before u_n is updated
            post_processing()
            self.t.append(float(model.t.value))
            for key, form in self.forms.items():
                self.data[key].append(comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM))

        model.post_processing = post_processing_and_record
