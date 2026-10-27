r"""Steerable local self-attention on 2D / 3D grids with an optionally learnable degree of
equivariance (group-equivariant self-attention with steerable kernels).

For every grid position :math:`i` and neighbourhood offset :math:`\delta` (a ``k^d`` window):

.. math::
    q_i = (K_Q \star x)_i, \quad k_{i\delta} = K_K(\delta)\, x_{i+\delta}, \quad v_{i\delta} = K_V(\delta)\, x_{i+\delta}, \\
    \alpha_{i\delta}^{(h)} = \operatorname{softmax}_\delta\big(\langle q_i^{(h)}, k_{i\delta}^{(h)} \rangle / \sqrt{d_h}\big), \quad
    y_i^{(h)} = \sum_\delta \alpha_{i\delta}^{(h)} v_{i\delta}^{(h)} + b

with :math:`K_Q, K_K, K_V` the steerable filters of :class:`escnn2.r2convolution.R2Conv` /
:class:`escnn2.r3convolution.R3Conv` (same cross-correlation convention: the tap at index ``o``
of a ``k``-sized filter multiplies the input at offset ``o - k // 2``). A grid symmetry permutes
the offsets and the steerable filters transform with them, so the layer is equivariant exactly
where the convolution is (90-degree rotations and mirrors of the grid; other angles
approximately). Each head owns whole fields of the key and output types, so query-key dot
products are invariant. With ``learnable_eq=True`` the three filters share one learnt likelihood
(one ``layer_id``).

Computation: the ``k^d`` shifted copies of the input are gathered once and keys and values of all
offsets come from one batched matrix product each; with heads of equal width (the usual case) the
per-head dot products and the weighting of the values are reshapes and broadcasts over all
offsets at once. Memory: they are kept for the backward pass (``k^d · (I + O + K) · B · |grid|``); ``checkpoint=True`` recomputes them in the backward pass
instead, so only one layer's worth is alive at a time.
"""

import itertools
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from escnn.nn import EquivariantModule, FieldType, GeometricTensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv

__all__ = ["GridAttention", "R2Attention", "R3Attention"]


def _head_index(t: FieldType, heads: int) -> torch.Tensor:
    """Head of every channel of ``t``: consecutive groups of whole fields."""
    n = len(t)
    assert n % heads == 0, f"{n} fields cannot be split into {heads} heads"
    per = n // heads
    idx = torch.empty(t.size, dtype=torch.long)
    for h in range(heads):
        idx[int(t.fields_start[h * per]):int(t.fields_end[(h + 1) * per - 1])] = h
    return idx


def _uniform_width(head_of: torch.Tensor, heads: int) -> int:
    """Channels per head if every head has the same number (heads are consecutive), else 0."""
    counts = torch.bincount(head_of, minlength=heads)
    return int(counts[0]) if bool((counts == counts[0]).all()) else 0


def _attend(x: torch.Tensor, q: torch.Tensor, Fk: torch.Tensor, Fv: torch.Tensor,
            head_of_k: torch.Tensor, head_of_v: torch.Tensor, heads: int, k: int,
            dk: int = 0, dv: int = 0, offsets: Optional[Tuple[Tuple[int, ...], ...]] = None,
            input_keys: bool = False, input_values: bool = False) -> torch.Tensor:
    r"""The attention core: ``x (B, I, *S)``, ``q (B, K, *S)``, filters ``(K|O, I, k, ...)``;
    returns ``(B, O, *S)`` without bias. The ``k^d`` shifted copies of the input are gathered once
    (``(n, I, B·|S|)``), and keys and values of all offsets come from one batched matrix product
    each (batch = offset). With ``dk``/``dv`` (channels per head of keys / values, when equal for
    all heads) the per-head sums and the weighting of the values are views and broadcasts over
    all offsets at once; otherwise (heads of unequal width) a scatter over the channels and a loop
    over the offsets. ``offsets``: the window's offsets (default: all ``k^d``, computed here --
    the layers pass them precomputed, as ``itertools.product`` breaks a ``torch.compile`` graph).

    ``input_keys`` / ``input_values`` (equal head widths only): contract the filters on the other side
    instead of forming keys / values per offset. Logits: :math:`q_i^\top K(\delta) x_{i+\delta} =
    (K(\delta)^\top q_i)^\top x_{i+\delta}`, i.e. a per-offset, per-head query of the input width
    (``(heads, n, I, B·|S|)`` instead of keys ``(n, K, B·|S|)``); output: :math:`\sum_\delta K_V(\delta)
    (\alpha_{i\delta} x_{i+\delta})`, i.e. the weighted inputs ``(heads, n·I, B·|S|)`` times one matrix
    per head instead of values ``(n, O, B·|S|)``. Cheaper where ``heads · I`` is below ``K`` / ``O``
    (narrow inputs, e.g. the first layer)."""
    d = x.dim() - 2
    B, I = x.shape[:2]
    S = tuple(x.shape[2:])
    p = k // 2
    xp = F.pad(x, (p, p) * d).transpose(0, 1)                                            # (I, B, *S+2p)
    X = torch.stack([xp[(slice(None), slice(None)) + tuple(slice(oi, oi + si) for oi, si in zip(o, S))]
                     for o in (offsets or tuple(itertools.product(range(k), repeat=d)))])                    # (n, I, B, *S)
    n = X.shape[0]
    X = X.view(n, I, -1)                                                                  # (n, I, B|S|)
    Kn = Fk.reshape(Fk.shape[0], I, n).permute(2, 0, 1)                                   # (n, K, I)
    Vn = Fv.reshape(Fv.shape[0], I, n).permute(2, 0, 1)                                   # (n, O, I)
    qf = q.transpose(0, 1).reshape(q.shape[1], -1)                                        # (K, B|S|)
    if dk and dv:
        if input_keys:
            A = Kn.reshape(n, heads, dk, I).permute(1, 0, 3, 2).reshape(heads, n * I, dk)
            G = torch.bmm(A, qf.view(heads, dk, -1)).view(heads, n, I, -1)               # (heads, n, I, B|S|)
            dots = (G * X.unsqueeze(0)).sum(2).transpose(0, 1)                          # (n, heads, B|S|)
        else:
            keys = torch.bmm(Kn, X)                                                       # (n, K, B|S|)
            dots = (keys.view(n, heads, dk, -1) * qf.view(1, heads, dk, -1)).sum(2)      # (n, heads, B|S|)
        alpha = torch.softmax(dots.float() / dk ** 0.5, dim=0).to(x.dtype)
        if input_values:
            Y = alpha.transpose(0, 1).contiguous().unsqueeze(2) * X.unsqueeze(0)          # (heads, n, I, B|S|)
            Vh = Vn.reshape(n, heads, dv, I).permute(1, 2, 0, 3).reshape(heads, dv, n * I)
            out = torch.bmm(Vh, Y.reshape(heads, n * I, -1))                              # (heads, dv, B|S|)
        else:
            vals = torch.bmm(Vn, X)                                                       # (n, O, B|S|)
            out = (vals.view(n, heads, dv, -1) * alpha.unsqueeze(2)).sum(0)              # (heads, dv, B|S|)
        return out.reshape(-1, B, *S).transpose(0, 1)
    keys = torch.bmm(Kn, X)                                                               # (n, K, B|S|)
    vals = torch.bmm(Vn, X)                                                               # (n, O, B|S|)
    dots = torch.zeros((n, heads, keys.shape[-1]), dtype=keys.dtype, device=keys.device).index_add(1, head_of_k, keys * qf)
    k_dims = torch.bincount(head_of_k, minlength=heads).to(dots.dtype)
    alpha = torch.softmax(dots.float() / k_dims.sqrt().view(1, heads, 1), dim=0).to(x.dtype)
    out = vals[0] * alpha[0, head_of_v]                                                   # (O, B|S|)
    for j in range(1, n):          # one offset at a time: no (n, O, B|S|) temporary
        out = out + vals[j] * alpha[j, head_of_v]
    return out.view(-1, B, *S).transpose(0, 1)


class GridAttention(EquivariantModule):
    def __init__(self, conv_cls, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False,
                 form: str = "input", **conv_kwargs):
        """
        Args:
            conv_cls: :class:`R2Conv` or :class:`R3Conv`
            in_type, out_type: input and output field types
            kernel_size: odd window size ``k`` (attention over ``k^d`` offsets)
            key_type: field type of queries and keys (default ``out_type``)
            heads: attention heads (each takes whole fields of the key and output types)
            checkpoint: recompute keys, values and attention in the backward pass
            form: "input" (default: contract the filters with the query and with the weighted inputs;
                    see :func:`_attend`), "keys" (form keys and values per offset) or "auto" (per side,
                    whichever has the smaller intermediate: "input" where ``heads · I`` < ``K`` / ``O``).
                    "input" is the fastest and most frugal everywhere once the core is compiled (2D windows
                    3-7, 3D windows 3-5; benchmarks/README.md section 23), even where its intermediate is larger
            conv_kwargs: passed to the three convolutions (``learnable_eq``, ``layer_id``, ``L``,
                    ``L_out``, ...); they share the ``layer_id`` and so one learnt likelihood
        """
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.in_type, self.out_type = in_type, out_type
        self.key_type = key_type if key_type is not None else out_type
        self.heads, self.kernel_size, self.checkpoint = heads, kernel_size, checkpoint
        pad = kernel_size // 2
        self.value = conv_cls(in_type, out_type, kernel_size, padding=pad, **conv_kwargs)
        kw = dict(conv_kwargs, layer_id=self.value.layer_id)
        self.key = conv_cls(in_type, self.key_type, kernel_size, padding=pad, bias=False, **kw)
        self.query = conv_cls(in_type, self.key_type, kernel_size, padding=pad, bias=False, **kw)
        self.layer_id = self.value.layer_id
        self.register_buffer("head_of_k", _head_index(self.key_type, heads), persistent=False)
        self.register_buffer("head_of_v", _head_index(out_type, heads), persistent=False)
        self.dk, self.dv = _uniform_width(self.head_of_k, heads), _uniform_width(self.head_of_v, heads)
        self.offsets = tuple(itertools.product(range(kernel_size), repeat=in_type.gspace.dimensionality))
        assert form in ("keys", "input", "auto"), form
        auto = form == "auto"
        self.input_keys = form == "input" or (auto and heads * in_type.size < self.key_type.size)
        self.input_values = form == "input" or (auto and heads * in_type.size < out_type.size)
        self._core = self.core

    @staticmethod
    def _filter(conv) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not conv.training and hasattr(conv, "filter"):
            return conv.filter, conv.expanded_bias
        return conv.expand_parameters()

    def expand(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Query, key and value filters and the bias, built from the current parameters (eager: the
        learnt likelihood's caches and refresh flags live here)."""
        Fq, _ = self._filter(self.query)
        Fk, _ = self._filter(self.key)
        Fv, bias = self._filter(self.value)
        return Fq, Fk, Fv, bias

    def core(self, x: torch.Tensor, Fq: torch.Tensor, Fk: torch.Tensor, Fv: torch.Tensor,
             bias: Optional[torch.Tensor]) -> torch.Tensor:
        """The layer on a plain tensor ``(B, I, *spatial)`` given the expanded filters: a pure tensor
        function with fixed shapes, which ``torch.compile`` handles without graph breaks."""
        conv = F.conv2d if x.dim() == 4 else F.conv3d
        q = conv(x, Fq, padding=self.kernel_size // 2)
        args = (x, q, Fk.to(q.dtype), Fv.to(q.dtype), self.head_of_k, self.head_of_v, self.heads, self.kernel_size,
                self.dk, self.dv, self.offsets, self.input_keys, self.input_values)
        if self.checkpoint and torch.is_grad_enabled():
            out = torch_checkpoint(_attend, *args, use_reentrant=False)
        else:
            out = _attend(*args)
        if bias is not None:
            out = out + bias.view((1, -1) + (1,) * (out.dim() - 2)).to(out.dtype)
        return out

    def compile_core(self, **compile_kwargs) -> None:
        """Run :meth:`core` through ``torch.compile`` (the filter expansion stays eager)."""
        self._core = torch.compile(self.core, **compile_kwargs)

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        assert x.type == self.in_type
        return GeometricTensor(self._core(x.tensor, *self.expand()), self.out_type)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        return (input_shape[0], self.out_type.size) + tuple(input_shape[2:])


class R2Attention(GridAttention):
    """:class:`GridAttention` on 2D grids (:class:`R2Conv` filters)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False,
                 form: str = "input", **conv_kwargs):
        super().__init__(R2Conv, in_type, out_type, kernel_size, key_type, heads, checkpoint, form, **conv_kwargs)


class R3Attention(GridAttention):
    """:class:`GridAttention` on 3D grids (:class:`R3Conv` filters)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False,
                 form: str = "input", **conv_kwargs):
        super().__init__(R3Conv, in_type, out_type, kernel_size, key_type, heads, checkpoint, form, **conv_kwargs)
