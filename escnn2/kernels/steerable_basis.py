"""
Batched fast-path for sampling learnable-equivariance kernel bases.

The generic :class:`escnn.kernels.SteerableKernelBasis` samples each
(irrep-in, irrep-out) pair independently.  For the learnable Wigner-Eckart
bases this amounts to dozens of tiny, launch-bound einsums per forward pass
which, moreover, autograd replays during every backward pass.

This override computes the whole sampled basis for a learnable
``IrrepsMapFourierBLact`` basis through a small number of batched
operations:

1. all Wigner-Eckart coefficients ``einsum("nmsi,koi->ksnmo", cleb, c)``
   whose operands share the same tensor shapes are computed with a *single*
   batched einsum per shape class (instead of one einsum per irrep pair), and
2. the harmonic contraction for each ``(cell, j)`` is the usual
   concatenated-coefficient single einsum.

The numerical result is identical to the reference implementation and the
autograd graph is preserved (gradients flow to ``fts_in``).
"""

from collections import defaultdict

import torch

from escnn.kernels.steerable_basis import SteerableKernelBasis

from .irreps_mapping import IrrepsMapFourierBLact


__all__ = ["BatchedLearnableSteerableKernelBasis"]


class BatchedLearnableSteerableKernelBasis(SteerableKernelBasis):

    def __init__(self, basis, in_repr, out_repr, irreps_basis, **kwargs):
        super(BatchedLearnableSteerableKernelBasis, self).__init__(
            basis, in_repr, out_repr, irreps_basis, **kwargs
        )

        irb0 = next(iter(self.irreps_bases.values())) if self.irreps_bases else None
        self._learnable = (
            irb0 is not None
            and isinstance(getattr(irb0, "_irrepmap", None), IrrepsMapFourierBLact)
        )

        # Static layout metadata.
        self._coeff_batches = None   # list[dict]: batched coefficient groups
        self._contract_tasks = None  # list[dict]: per (cell, j) contraction tasks

        if self._learnable:
            self._compile()

    # ------------------------------------------------------------------ #
    #  Static compilation                                                   #
    # ------------------------------------------------------------------ #

    def _compile(self):
        """Collect all coefficient pairs and contraction tasks once.

        - ``_coeff_batches``: list of ``{'clebs': Tensor(B,N,M,S,I),
          'members': [(irb, b_basis, b_cg, jb, (k,m,n,o)), ...]}``.
        - ``_contract_tasks``: list of ``{'irb': irb, 'jb': jb,
          'slices': (o_s,o_e,i_s,i_e,b_s,b_e), 'L': total rows,
          'rows': [(b_cg, k, m, n, o), ...], 'view_shape': (L,M,N,O)}``.
        """
        coeff_groups = defaultdict(list)     # (cleb.shape, c.shape) -> members
        contract_tasks = defaultdict(list)   # (id(irb), jb) -> task dicts
        out_shape_by_irb = {}
        for ii, _ins in enumerate(self.in_sizes):
            for oo, _outs in enumerate(self.out_sizes):
                irb = self.bases[ii][oo]
                if irb is None:
                    continue
                out_shape_by_irb[id(irb)] = (irb.out_irrep.size, irb.in_irrep.size)
                for b_basis, jb in enumerate(irb.js):
                    if jb not in self._slices[(ii, oo)]:
                        continue
                    slices = self._slices[(ii, oo)][jb]
                    rows = []
                    L = 0
                    view_shape = None
                    for b_cg, (j_cg, _) in enumerate(irb._js_cg):
                        if (jb, j_cg) in irb._empty_c:
                            continue
                        cleb = getattr(irb, "clebsch_gordan_{}".format(b_cg))
                        n, m, s, i = cleb.shape
                        k = irb._irrepmap.dim(jb, j_cg)
                        o = irb._irrepmap(jb, j_cg).shape[1]
                        coeff_groups[(cleb.shape, (k, o, i))].append(
                            (irb, b_basis, b_cg, jb, (k, m, n, o))
                        )
                        rows.append((b_cg, k, m, n, o))
                        L += k
                        if view_shape is None:
                            view_shape = (k * s, m, n, o)
                    if not rows:
                        continue
                    contract_tasks[(id(irb), jb)].append(
                        {
                            "irb": irb,
                            "b_basis": b_basis,
                            "jb": jb,
                            "slices": slices,
                            "L": L,
                            "rows": rows,
                            "view_shape": view_shape,
                        }
                    )

        self._coeff_batches = []
        for (cleb_shape, c_shape), members in coeff_groups.items():
            self._coeff_batches.append(
                {"members": members, "c_shape": c_shape}
            )

        self._contract_tasks = [
            task
            for tasks in contract_tasks.values()
            for task in tasks
        ]

    # ------------------------------------------------------------------ #
    #  The batched sampler                                                 #
    # ------------------------------------------------------------------ #

    def _sample_direct_sum(self, points, out=None):
        if not self._learnable:
            return super(BatchedLearnableSteerableKernelBasis, self)._sample_direct_sum(
                points, out=out
            )

        if out is None:
            out = {
                j: torch.zeros(
                    (
                        points[j].shape[0],
                        self.dim_harmonic(j),
                        self.shape[0],
                        self.shape[1],
                    ),
                    device=points[j].device,
                    dtype=points[j].dtype,
                )
                for j in self.js
            }

        for j in self.js:
            if j in out:
                out[j].zero_()

        # ---- 1) compute all coefficients (batched per shape class) ----
        # key (id(irb), b_basis, b_cg, jb) -> coeff_view (L, M, N, O)
        coeff_views = {}
        for batch in self._coeff_batches:
            members = batch["members"]
            cs = []
            for (irb, b_basis, b_cg, jb, (k, m, n, o)) in members:
                j_cg = irb._js_cg[b_cg][0]
                c = irb._irrepmap(jb, j_cg)
                cs.append(c)
            clebs = torch.stack(
                [
                    getattr(irb, "clebsch_gordan_{}".format(b_cg))
                    for (irb, _b_basis, b_cg, _jb, _shape) in members
                ],
                dim=0,
            ).to(cs[0].device)
            c_stack = torch.stack(cs, dim=0)
            out_c = torch.einsum("bnmsi,bkoi->bksnmo", clebs, c_stack)
            for t, (irb, b_basis, b_cg, jb, (k, m, n, o)) in enumerate(members):
                k_s = out_c[t].shape[0] * out_c[t].shape[1]
                coeff_views[(id(irb), b_basis, b_cg, jb)] = out_c[t].reshape(
                    k_s, m, n, o
                )

        # ---- 2) per (cell, j) contractions ----
        for task in self._contract_tasks:
            irb = task["irb"]
            jb = task["jb"]
            if jb not in points:
                continue
            Ys = points[jb]
            Y = Ys.shape[1]
            # assemble from task metadata (b_basis is constant per task)
            parts = []
            for (b_cg, k, m, n, o) in task["rows"]:
                parts.append(coeff_views[(id(irb), task["b_basis"], b_cg, jb)])
            coeff_all = torch.cat(parts, dim=0)
            blocks = torch.einsum("lmno,qio->qlimn", coeff_all, Ys)
            o_s, o_e, i_s, i_e, b_s, b_e = task["slices"]
            Li = coeff_all.shape[0]
            Mm = coeff_all.shape[1]
            Rn = coeff_all.shape[2]
            On = coeff_all.shape[3]
            block = blocks.reshape(Ys.shape[0], Li * Y, Mm, Rn)[:, :, :Rn, :On]
            out[jb][:, b_s:b_e, o_s:o_e, i_s:i_e] += block[
                :, :, : (o_e - o_s), : (i_e - i_s)
            ]

        return out
