r"""Steerable local attention on point clouds with an optionally learnable degree of
equivariance (SE(3)-Transformer style).

For every edge :math:`e = (j \to i)` with offset :math:`\delta_e`:

.. math::
    q_i = \operatorname{mean}_{e \to i} K_Q(\delta_e) x_j, \quad
    k_e = K_K(\delta_e) x_j, \quad v_e = K_V(\delta_e) x_j, \\
    \alpha_e^{(h)} = \operatorname{softmax}_{e \to i}\big(\langle q_i^{(h)}, k_e^{(h)} \rangle / \sqrt{d_h}\big), \quad
    y_i^{(h)} = \sum_{e \to i} \alpha_e^{(h)} v_e^{(h)} + b

with steerable kernels :math:`K_Q, K_K, K_V` (the filters of :class:`R3PointConv`). Each head
:math:`h` owns whole fields of the key and output types, so the dot product of a query and a
key is invariant whenever both transform equivariantly, and the attention weights are then
invariant: the layer is exactly equivariant for a uniform likelihood. With
``learnable_eq=True`` the three kernels share one learnt likelihood (one ``layer_id``): one
degree of equivariance per attention layer, relaxing the kernels and, through them, the
invariance of the attention weights.

Keys and values are computed per edge without per-edge filters (``factorised.edge_messages``:
one sparse matrix of the edge harmonics times ``x @ D``), the query by the factorised
aggregation of a convolution. Memory is ``O(E·(H' + O + O_k))``.
"""

from typing import List, Optional, Tuple

import torch
from escnn.nn import EquivariantModule, FieldType, GeometricTensor
from escnn.nn.init import generalized_he_init
from torch_geometric.utils import softmax as edge_softmax

from .factorised import _csr, edge_messages
from .r2_point_convolution import R2PointConv
from .r3_point_convolution import R3PointConv
from .rd_point_convolution import _RdPointConv
from ..tied_breaking import GramSpec, tied

__all__ = ["PointAttention", "R2PointAttention", "R3PointAttention", "DepthwisePointKernel", "point_type"]


def point_type(t: FieldType) -> FieldType:
    """``t``'s representations over the group acting on a point (escnn's 0-dimensional gspace, which
    :class:`escnn2.linear.Linear` expects), for pointwise steerable linear maps."""
    from escnn.gspaces import no_base_space
    key = id(t.gspace)
    # the entry keeps its gspace alive and is checked against it: an id alone can be reused by a
    # later gspace (of another group) once the first one is garbage-collected
    if key not in _POINT_GSPACES or _POINT_GSPACES[key][0] is not t.gspace:
        _POINT_GSPACES[key] = (t.gspace, no_base_space(t.gspace.fibergroup))
    return FieldType(_POINT_GSPACES[key][1], t.representations)


_POINT_GSPACES = {}


class DepthwisePointKernel(torch.nn.Module):
    """Depthwise steerable kernels (Equiformer's depthwise tensor products): output field ``c`` is
    ``K_c(δ)`` applied to input field ``c`` only. One field-to-field point convolution
    (``template``) provides the basis -- and, with ``learnable_eq``, the likelihood, through its
    ``layer_id`` -- and every field has its own weight vector over it, so the weights shrink by the
    number of fields against a full kernel. Needs a type whose fields are all the same."""

    def __init__(self, conv_cls, in_type: FieldType, **conv_kwargs):
        super().__init__()
        rep = in_type.representations[0]
        assert all(r == rep for r in in_type.representations), "depthwise kernels need identical fields"
        self.template = conv_cls(FieldType(in_type.gspace, [rep]), FieldType(in_type.gspace, [rep]),
                                 bias=False, initialize=False, **conv_kwargs)
        self.template.weights.requires_grad_(False)
        self.fields, self.d = len(in_type), rep.size
        w = torch.zeros(self.fields, self.template.weights.numel())
        for c in range(self.fields):
            generalized_he_init(w[c], self.template.basissampler)
        self.weights = torch.nn.Parameter(w)
        self.layer_id = self.template.layer_id

    def filters(self) -> torch.Tensor:
        """``(fields, H', d, d)`` filters on the harmonic probe (tied when
        ``escnn2.tied_breaking.TIED_BREAKING`` is set: one tie over all fields' kernels)."""
        return tied(self, self._filters_raw, GramSpec(self.template.basissampler, lambda b: b.sample_probe(), self.weights))

    def _filters_raw(self) -> torch.Tensor:
        """The template's single block basis on the probe (``(H', d, d, K)``), sampled once and
        contracted with every field's weights."""
        bs = self.template.basissampler
        io_pair = bs._representations_pairs[0]
        basis = getattr(bs, f"block_sampler_{io_pair}").sample_probe()                     # (H', d, d, K)
        lo, hi = bs._weights_ranges[io_pair]
        D = torch.einsum("ck,hoik->choi", self.weights[:, lo:hi].to(basis.dtype), basis)
        return D.reshape(self.fields, -1, self.d, self.d)

    @torch.compiler.disable  # sparse CSR product: runs eagerly under torch.compile
    def edge_messages(self, x: torch.Tensor, edge_delta: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        """Per-edge messages ``(E, fields·d)`` (no per-edge filters: one sparse matrix of harmonics)."""
        Y = self.template.basissampler.compute_harmonics(edge_delta)
        D = self.filters()
        C, Hp, d, _ = D.shape
        E, N = Y.shape[0], x.shape[0]
        if E == 0:
            return x.new_zeros(0, C * d)
        Z = torch.einsum("nci,choi->nhco", x.view(N, C, d), D.to(x.dtype)).reshape(N * Hp, C * d)
        crow = torch.arange(0, (E + 1) * Hp, Hp, dtype=torch.int64, device=x.device)
        col = (src[:, None] * Hp + torch.arange(Hp, device=x.device)).reshape(-1)
        S = _csr(crow, col, Y.reshape(-1).to(Z.dtype), (E, N * Hp))
        return torch.sparse.mm(S, Z)


def _uniform_width(head_of: torch.Tensor, heads: int) -> int:
    """Channels per head if every head has the same number (heads are consecutive), else 0."""
    counts = torch.bincount(head_of, minlength=heads)
    return int(counts[0]) if bool((counts == counts[0]).all()) else 0


def _head_channels(t: FieldType, heads: int) -> List[torch.Tensor]:
    """Channel indices of each head: consecutive groups of whole fields of ``t``."""
    n = len(t)
    assert n % heads == 0, f"{n} fields cannot be split into {heads} heads"
    per = n // heads
    starts, ends = t.fields_start, t.fields_end
    return [torch.arange(int(starts[h * per]), int(ends[(h + 1) * per - 1])) for h in range(heads)]


class PointAttention(EquivariantModule):
    def __init__(self, conv_cls, in_type: FieldType, out_type: FieldType,
                 key_type: Optional[FieldType] = None, heads: int = 1, attention: str = "dot",
                 attn_dim: int = 8, depthwise: bool = False, **conv_kwargs):
        """
        Args:
            conv_cls: :class:`R2PointConv` or :class:`R3PointConv`
            in_type, out_type: input and output field types
            key_type: field type of queries and keys (default ``out_type``); every head takes
                    ``len(key_type) / heads`` of its fields and ``len(out_type) / heads`` of the output's
            heads: number of attention heads
            attention: "dot" (logits ⟨q_i, k_e⟩) or "mlp" (Equiformer's MLP attention: logits
                    w_hᵀ LeakyReLU(k_e + q_i) from invariant fields, ``attn_dim`` scalars per head;
                    ``key_type`` is then ``heads * attn_dim`` trivial fields)
            depthwise: query, key and value from depthwise steerable kernels
                    (:class:`DepthwisePointKernel`, one per field of ``in_type``) followed by pointwise
                    steerable linear maps to the key / output types (Equiformer); needs identical
                    fields in ``in_type``. The linear maps share the likelihood
            conv_kwargs: passed to the three convolutions (``learnable_eq``, ``layer_id``, ``L``,
                    ``L_out``, ``rings``, ``sigma``, ``frequencies_cutoff``, ...); they share the
                    ``layer_id`` and so one learnt likelihood
        """
        super().__init__()
        assert attention in ("dot", "mlp"), attention
        self.in_type, self.out_type = in_type, out_type
        self.attention_kind = attention
        if attention == "mlp":
            key_type = FieldType(in_type.gspace, [in_type.gspace.trivial_repr] * (heads * attn_dim))
            self.attn_weight = torch.nn.Parameter(torch.randn(heads, attn_dim) / attn_dim ** 0.5)
        self.key_type = key_type if key_type is not None else out_type
        self.heads = heads
        self.depthwise = depthwise
        if depthwise:
            from escnn2.linear import Linear
            self.dw_value = DepthwisePointKernel(conv_cls, in_type, **conv_kwargs)
            kw = dict(conv_kwargs, layer_id=self.dw_value.layer_id)
            self.dw_key = DepthwisePointKernel(conv_cls, in_type, **kw)
            self.dw_query = DepthwisePointKernel(conv_cls, in_type, **kw)
            lin = dict(learnable_eq=conv_kwargs.get("learnable_eq", False), layer_id=self.dw_value.layer_id,
                       **{k: conv_kwargs[k] for k in ("L", "L_out") if k in conv_kwargs})
            p_in, p_k, p_out = point_type(in_type), point_type(self.key_type), point_type(out_type)
            self.mix_value = Linear(p_in, p_out, **lin)
            self.mix_key = Linear(p_in, p_k, bias=False, **lin)
            self.mix_query = Linear(p_in, p_k, bias=False, **lin)
            self.layer_id = self.dw_value.layer_id
        else:
            self.value = conv_cls(in_type, out_type, **conv_kwargs)
            kw = dict(conv_kwargs, layer_id=self.value.layer_id)
            self.key = conv_cls(in_type, self.key_type, bias=False, **kw)
            self.query = conv_cls(in_type, self.key_type, bias=False, **kw)
            self.layer_id = self.value.layer_id
        k_heads = _head_channels(self.key_type, heads)
        v_heads = _head_channels(out_type, heads)
        head_of_k = torch.empty(self.key_type.size, dtype=torch.long)
        head_of_v = torch.empty(out_type.size, dtype=torch.long)
        for h, (kc, vc) in enumerate(zip(k_heads, v_heads)):
            head_of_k[kc] = h
            head_of_v[vc] = h
        self.register_buffer("head_of_k", head_of_k, persistent=False)
        self.register_buffer("head_of_v", head_of_v, persistent=False)
        self.register_buffer("k_dims", torch.bincount(head_of_k, minlength=heads).float(), persistent=False)
        # channels per head when equal for all heads (heads are consecutive): per-head sums and the
        # weighting of the values are then views and broadcasts instead of a scatter and a gather
        self.dk = _uniform_width(head_of_k, heads)
        self.dv = _uniform_width(head_of_v, heads)
        self.last_attention: Optional[torch.Tensor] = None

    def attention(self, x: GeometricTensor, edge_index: torch.Tensor, edge_delta: torch.Tensor,
                  n_out: int, pos_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention weights ``(E, heads)`` and per-edge values ``(E, O)``."""
        src, dst = edge_index
        if self.depthwise:
            def mix(lin, t):
                return lin(GeometricTensor(t, lin.in_type)).tensor
            mq = self.dw_query.edge_messages(x.tensor, edge_delta, src)
            deg = torch.bincount(dst, minlength=n_out).clamp(min=1).to(mq.dtype)
            agg = torch.zeros(n_out, mq.shape[1], dtype=mq.dtype, device=mq.device).index_add(0, dst, mq) / deg[:, None]
            q = mix(self.mix_query, agg)                                                       # (N_out, K)
            k = mix(self.mix_key, self.dw_key.edge_messages(x.tensor, edge_delta, src))         # (E, K)
            v = mix(self.mix_value, self.dw_value.edge_messages(x.tensor, edge_delta, src))     # (E, O)
        else:
            q = self.query(x, edge_index, edge_delta=edge_delta, out_coords=pos_out).tensor    # (N_out, K)
            k = edge_messages(x.tensor, self.key.basissampler.compute_harmonics(edge_delta),
                              self.key.expand_probe_filter(), src)                             # (E, K)
            v = edge_messages(x.tensor, self.value.basissampler.compute_harmonics(edge_delta),
                              self.value.expand_probe_filter(), src)                           # (E, O)
        if self.attention_kind == "mlp":
            z = torch.nn.functional.leaky_relu(k + q[dst], 0.2).view(k.shape[0], self.heads, -1)
            logits = (z * self.attn_weight.to(z.dtype)).sum(-1)                               # (E, heads)
        else:
            if self.dk:
                dots = (q[dst] * k).view(k.shape[0], self.heads, self.dk).sum(-1)               # (E, heads)
            else:
                dots = torch.zeros(k.shape[0], self.heads, dtype=k.dtype, device=k.device)
                dots = dots.index_add(1, self.head_of_k, q[dst] * k)
            logits = dots / self.k_dims.to(dots.dtype).sqrt()
        return edge_softmax(logits.float(), dst, num_nodes=n_out), v

    def forward(self, x: GeometricTensor, edge_index: torch.Tensor,
                edge_delta: Optional[torch.Tensor] = None,
                out_coords: Optional[torch.Tensor] = None) -> GeometricTensor:
        """Same signature as :class:`R3PointConv`'s forward (``out_coords`` for bipartite edges)."""
        assert x.type == self.in_type
        pos_out = x.coords if out_coords is None else out_coords
        n_out = pos_out.shape[0]
        if edge_delta is None:
            edge_delta = x.coords[edge_index[0]] - pos_out[edge_index[1]]
        alpha, v = self.attention(x, edge_index, edge_delta, n_out, pos_out)
        self.last_attention = alpha.detach()
        if self.dv:
            weighted = (v.view(v.shape[0], self.heads, self.dv) * alpha.to(v.dtype).unsqueeze(-1)).view(v.shape[0], -1)
        else:
            weighted = v * alpha[:, self.head_of_v].to(v.dtype)
        out = torch.zeros(n_out, v.shape[1], dtype=v.dtype, device=v.device).index_add(0, edge_index[1], weighted)
        if not self.depthwise:      # (depthwise: the value's linear map carries the bias)
            bias = self.value.expanded_bias if not self.value.training else self.value.expand_bias()
            if bias is not None:
                out = out + bias
        return GeometricTensor(out, self.out_type, coords=pos_out)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        return (input_shape[0], self.out_type.size)


class R3PointAttention(PointAttention):
    """:class:`PointAttention` with :class:`R3PointConv` kernels (3D point clouds)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, key_type: Optional[FieldType] = None,
                 heads: int = 1, attention: str = "dot", attn_dim: int = 8, depthwise: bool = False, **conv_kwargs):
        super().__init__(R3PointConv, in_type, out_type, key_type, heads, attention, attn_dim, depthwise, **conv_kwargs)


class R2PointAttention(PointAttention):
    """:class:`PointAttention` with :class:`R2PointConv` kernels (2D point clouds)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, key_type: Optional[FieldType] = None,
                 heads: int = 1, attention: str = "dot", attn_dim: int = 8, depthwise: bool = False, **conv_kwargs):
        super().__init__(R2PointConv, in_type, out_type, key_type, heads, attention, attn_dim, depthwise, **conv_kwargs)
