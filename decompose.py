"""What FESTIM's SurfaceFlux adds up on each face (2D and 3D; also valid in 1D).

Each boundary node is booked to the faces it lies on: fixed-concentration faces first,
then flux faces, then faces without boundary condition; a node shared by two faces of
the same kind is split equally between them (as in exact_flux.py). w_S is the sum of
the hat functions of the nodes booked to face S, weighted by their share. The w_S of
all faces add up to 1 on the boundary. w_S is nonzero only in the cells touching S:
the face's share of the surface layer.

The equations of S's nodes, as the solver solves them, summed with these weights:

    -int D grad c . grad w_S dx  =  -F(u; w_S)  +  d/dt int w_S (c + c_t) dx  +  int_flux faces g_out w_S ds
          (share_gradient)          (share_residual)   (share_inventory, d/dt)     (share_bc)

-F(u; w_S) is the outflow the fixed-concentration condition supplies at the booked
nodes (= exact_flux.py), zero at nodes whose equation is solved. share_bc is the
outflow of flux boundary conditions (K_r c^2) through the facets around the booked
nodes. The time term is the trapping equation tested with w_S (no Dirichlet condition
on traps), so it is the H held in the share, mobile + trapped.

In 1D the left side is SurfaceFlux. In 2D/3D it is not:

    reading error = SurfaceFlux_S - share_gradient

and integrating share_gradient by parts cell by cell, with q = -D grad c_h
(constant in each P1 cell),

    reading error = - sum over interior facets of int w_S [[q.n]] dS    (reading_jump)
                    - int over the other faces of w_S q.n ds            (reading_side)
                    + int_S (1 - w_S) q.n ds                            (reading_split)
                    - int w_S grad D . grad c dx                        (0 for constant D)

reading_jump: neighbouring cells disagree about the normal flux across their shared
facet, inside the surface layer. reading_side: the cells' gradients read a flux
through the neighbouring faces within the share (nonzero even where that face has no
flux). reading_split: facets of S whose nodes are booked partly to another face.

So, per face:

    SurfaceFlux = exact + H piling up in the share + reading error + corner

with corner = share_residual + share_bc - exact: the outflow at nodes S shares with a
face of another kind (e.g. the recombination at a node on the bottom/gap edge, booked
to the gap). The corner terms of all faces add up to zero.

Usage, after model.initialise() and before model.run():

    parts = Decomposition(model, H, [trapped], faces, kinds, D=1.0,
                          outflows={"bottom": lambda c: KR * c**2})
    model.run()
    parts.data["bottom"]["reading_jump"]   # one value per step
"""

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

PRIORITY = {"fixed": 0, "flux": 1, "none": 2}


class Decomposition:
    def __init__(self, model, mobile, immobile, faces, kinds, D, outflows=None):
        """faces: {name: SurfaceSubdomain}; kinds: {name: "fixed" | "flux" | "none"};
        outflows: {name of a flux face: function of c giving the outflow it imposes}."""
        W_sub = mobile.sub_function_space
        V, _ = W_sub.collapse()
        dofs = {k: fem.locate_dofs_geometrical((W_sub, V), s.locator)[0] for k, s in faces.items()}
        rank = np.full(model.u.x.array.size, len(PRIORITY))
        for k, d in dofs.items():
            rank[d] = np.minimum(rank[d], PRIORITY[kinds[k]])
        booked = {k: d[rank[d] == PRIORITY[kinds[k]]] for k, d in dofs.items()}
        count = np.zeros(model.u.x.array.size)
        for d in booked.values():
            count[d] += 1

        mesh = model.mesh.mesh
        n = ufl.FacetNormal(mesh)
        c = mobile.solution
        held = c + sum(s.solution for s in immobile)
        q = -D * ufl.grad(c)
        dx, ds, dS = ufl.dx(domain=mesh), model.ds, ufl.dS(domain=mesh)
        (v,) = model.formulation.arguments()
        i = model.species.index(mobile)

        self._w, self.forms = [], {}
        for k, s in faces.items():
            w = fem.Function(model.function_space)
            w.x.array[booked[k]] = 1.0 / count[booked[k]]
            self._w.append(w)
            wc = ufl.split(w)[i]
            forms = {
                "share_gradient": -D * ufl.inner(ufl.grad(c), ufl.grad(wc)) * dx,
                "share_residual": -ufl.replace(model.formulation, {v: w}),
                "share_inventory": wc * held * dx,
                "reading_jump": -wc("+") * ufl.jump(q, n) * dS,
                "reading_side": -wc * ufl.dot(q, n) * ds + wc * ufl.dot(q, n) * ds(s.id),
                "reading_split": (1 - wc) * ufl.dot(q, n) * ds(s.id),
            }
            if outflows:
                forms["share_bc"] = sum(g(c) * wc * ds(faces[f].id) for f, g in outflows.items())
            self.forms[k] = {name: fem.form(form) for name, form in forms.items()}

        self.t = []
        self.data = {k: {name: [] for name in f} for k, f in self.forms.items()}
        comm = mesh.comm
        post_processing = model.post_processing

        def post_processing_and_record():  # called after each solve, before u_n is updated
            post_processing()
            self.t.append(float(model.t.value))
            for k, forms in self.forms.items():
                for name, form in forms.items():
                    value = comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)
                    self.data[k][name].append(value)

        model.post_processing = post_processing_and_record
