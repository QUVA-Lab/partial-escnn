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
offsets come from one batched matrix product each. Memory: they are kept for the backward pass
(``k^d · (I + O + K) · B · |grid|``); ``checkpoint=True`` recomputes them in the backward pass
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


def _attend(x: torch.Tensor, q: torch.Tensor, Fk: torch.Tensor, Fv: torch.Tensor,
            head_of_k: torch.Tensor, head_of_v: torch.Tensor, heads: int, k: int) -> torch.Tensor:
    """The attention core: ``x (B, I, *S)``, ``q (B, K, *S)``, filters ``(K|O, I, k, ...)``;
    returns ``(B, O, *S)`` without bias. The ``k^d`` shifted copies of the input are gathered once
    (``(n, I, B·|S|)``), and keys and values of all offsets come from one batched matrix product
    each (batch = offset)."""
    d = x.dim() - 2
    B, I = x.shape[:2]
    S = tuple(x.shape[2:])
    p = k // 2
    xp = F.pad(x, (p, p) * d)
    shifts = torch.stack([xp[(slice(None), slice(None)) + tuple(slice(oi, oi + si) for oi, si in zip(o, S))]
                          for o in itertools.product(range(k), repeat=d)])              # (n, B, I, *S)
    n = shifts.shape[0]
    X = shifts.transpose(1, 2).reshape(n, I, -1)                                          # (n, I, B|S|)
    Kn = Fk.reshape(Fk.shape[0], I, n).permute(2, 0, 1)                                   # (n, K, I)
    Vn = Fv.reshape(Fv.shape[0], I, n).permute(2, 0, 1)                                   # (n, O, I)
    keys = torch.bmm(Kn, X).view(n, -1, B, *S)                                            # (n, K, B, *S)
    vals = torch.bmm(Vn, X).view(n, -1, B, *S)                                            # (n, O, B, *S)
    qk = keys * q.transpose(0, 1).unsqueeze(0)                                            # (n, K, B, *S)
    dots = torch.zeros((n, heads, B) + S, dtype=qk.dtype, device=qk.device).index_add(1, head_of_k, qk)
    k_dims = torch.bincount(head_of_k, minlength=heads).to(dots.dtype)
    alpha = torch.softmax(dots.float() / k_dims.sqrt().view((1, heads, 1) + (1,) * d), dim=0).to(x.dtype)
    out = vals[0] * alpha[0, head_of_v]                                                   # (O, B, *S)
    for j in range(1, n):          # one offset at a time: no (n, O, B, *S) temporary
        out = out + vals[j] * alpha[j, head_of_v]
    return out.transpose(0, 1)


class GridAttention(EquivariantModule):
    def __init__(self, conv_cls, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False,
                 **conv_kwargs):
        """
        Args:
            conv_cls: :class:`R2Conv` or :class:`R3Conv`
            in_type, out_type: input and output field types
            kernel_size: odd window size ``k`` (attention over ``k^d`` offsets)
            key_type: field type of queries and keys (default ``out_type``)
            heads: attention heads (each takes whole fields of the key and output types)
            checkpoint: recompute keys, values and attention in the backward pass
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

    @staticmethod
    def _filter(conv) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not conv.training and hasattr(conv, "filter"):
            return conv.filter, conv.expanded_bias
        return conv.expand_parameters()

    def forward(self, x: GeometricTensor) -> GeometricTensor:
        assert x.type == self.in_type
        q = self.query(x).tensor
        Fk, _ = self._filter(self.key)
        Fv, bias = self._filter(self.value)
        args = (x.tensor, q, Fk.to(q.dtype), Fv.to(q.dtype), self.head_of_k, self.head_of_v, self.heads, self.kernel_size)
        if self.checkpoint and torch.is_grad_enabled():
            out = torch_checkpoint(_attend, *args, use_reentrant=False)
        else:
            out = _attend(*args)
        if bias is not None:
            out = out + bias.view((1, -1) + (1,) * (out.dim() - 2)).to(out.dtype)
        return GeometricTensor(out, self.out_type)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        return (input_shape[0], self.out_type.size) + tuple(input_shape[2:])


class R2Attention(GridAttention):
    """:class:`GridAttention` on 2D grids (:class:`R2Conv` filters)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False, **conv_kwargs):
        super().__init__(R2Conv, in_type, out_type, kernel_size, key_type, heads, checkpoint, **conv_kwargs)


class R3Attention(GridAttention):
    """:class:`GridAttention` on 3D grids (:class:`R3Conv` filters)."""

    def __init__(self, in_type: FieldType, out_type: FieldType, kernel_size: int = 3,
                 key_type: Optional[FieldType] = None, heads: int = 1, checkpoint: bool = False, **conv_kwargs):
        super().__init__(R3Conv, in_type, out_type, kernel_size, key_type, heads, checkpoint, **conv_kwargs)
