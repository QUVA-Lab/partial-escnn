from abc import ABC, abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch_geometric.nn import MessagePassing
from escnn.group import Representation
from escnn.kernels import KernelBasis
from escnn.nn import FieldType, GeometricTensor
from escnn.nn.modules.equivariant_module import EquivariantModule
from torch.nn import Parameter

from ..basissampler_blocks import BlocksBasisSampler
from ..tied_breaking import GramSpec, tied
from ..rd_convolution import _RdConv
from .factorised import factorised_messages

__all__ = ["_RdPointConv", "FACTORISED_POINTCONV"]

# Compute the messages with the factorised path (escnn2/pointconv/factorised.py). With
# False, the layer runs PyTorch Geometric's propagate() with escnn's per-edge message,
# i.e. exactly escnn's computation (the reference for A/B comparisons).
FACTORISED_POINTCONV = True


class _RdPointConv(MessagePassing, EquivariantModule, ABC):
    if TYPE_CHECKING:
        # PyTorch Geometric declares these abstract for type checkers only. They must
        # not be implemented: MessagePassing switches propagate() to a fused path when
        # a subclass overrides message_and_aggregate.
        def message_and_aggregate(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

        def edge_update(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

    def __init__(
        self,
        in_type: FieldType,
        out_type: FieldType,
        d: int,
        groups: int = 1,
        bias: bool = True,
        basis_filter: Optional[Callable[[dict], bool]] = None,
        recompute: bool = False,
        learnable_eq: bool = False,
        normalise_basis: bool = True,
        layer_id: Optional[int] = None,
        **mapping_kwargs,
    ):
        r"""
        G-steerable convolution over geometric graphs (point clouds), as
        :class:`escnn.nn.modules.pointconv._RdPointConv`, optionally with a learnable
        degree of equivariance (https://arxiv.org/abs/2406.03946).

        Same interface and semantics as escnn's class: the input is a
        :class:`~escnn.nn.GeometricTensor` whose ``coords`` hold the node positions,
        ``edge_index`` lists the edges ``(source, target)`` as in PyTorch Geometric,
        messages are aggregated with the mean, and the relative position of an edge is
        ``coords[source] - coords[target]``.

        Differences:

        * ``learnable_eq`` / ``layer_id`` / ``**mapping_kwargs`` (``L``, ``L_out``) as in
          :class:`escnn2.rd_convolution._RdConv`. Layer ids are shared with the grid
          convolutions, so automatically assigned ids never collide.
        * The messages are computed without evaluating the filter at every edge (see
          ``escnn2/pointconv/factorised.py``); ``FACTORISED_POINTCONV = False`` restores
          escnn's per-edge computation through ``propagate``.
        * ``forward`` takes an optional ``out_coords``: then the edges go from the input
          nodes to a different set of output nodes at ``out_coords`` (e.g. down-sampled
          centres), ``edge_index[1]`` indexing ``out_coords``.

        Args:
            in_type (FieldType): the type of the input field
            out_type (FieldType): the type of the output field
            d (int): dimensionality of the base space
            groups (int, optional): only ``1`` is supported, as in escnn
            bias (bool, optional): whether to add a bias to fields containing a trivial irrep
            basis_filter (callable, optional): filter on the basis elements' attributes
            recompute (bool, optional): rebuild the (fixed) basis instead of reusing a cached one
            learnable_eq (bool, optional): learn the degree of equivariance
            normalise_basis (bool, optional): learnable layers only: normalise the basis
                    elements once, on a fixed cube of points covering the filters' support
                    (fixed layers use escnn's size normalisation)
            layer_id (int, optional): identifier of the learnt likelihood; layers with the
                    same id share it. ``None`` assigns a new one.
        """
        assert in_type.gspace == out_type.gspace
        super(_RdPointConv, self).__init__(aggr="mean")

        self.d = d
        self.space = in_type.gspace
        self.in_type = in_type
        self.out_type = out_type
        assert self.space.dimensionality == self.d
        self.groups = groups
        self.learnable_eq = learnable_eq

        if layer_id is None:
            layer_id = max(_RdConv._layer_ids) + 1 if _RdConv._layer_ids else 0
        self.layer_id = layer_id
        _RdConv._layer_ids.add(layer_id)

        if groups > 1:
            # TODO support `groups` arg for conv (as in escnn)
            raise NotImplementedError("`groups != 1` not supported yet!")

        if bias:
            # As in escnn: a bias for each trivial irrep, mapped to the fields through
            # their change of basis.
            trivials = 0
            for r in self.out_type:
                for irr in r.irreps:
                    if self.out_type.fibergroup.irrep(*irr).is_trivial():
                        trivials += 1
            if trivials > 0:
                bias_expansion = torch.zeros(self.out_type.size, trivials)
                p, c = 0, 0
                for r in self.out_type:
                    pi = 0
                    for irr in r.irreps:
                        irr = self.out_type.fibergroup.irrep(*irr)
                        if irr.is_trivial():
                            bias_expansion[p:p + r.size, c] = torch.tensor(r.change_of_basis[:, pi])
                            c += 1
                        pi += irr.size
                    p += r.size
                self.register_buffer("bias_expansion", bias_expansion)
                self.bias = Parameter(torch.zeros(trivials), requires_grad=True)
                self.register_buffer("expanded_bias", torch.zeros(out_type.size))
            else:
                self.bias = None
                self.expanded_bias = None
        else:
            self.bias = None
            self.expanded_bias = None

        if not learnable_eq:
            generator = self._build_kernel_basis
        else:
            generator = partial(self._build_kernel_basis, learnable=True,
                                layer_id=self.layer_id, **mapping_kwargs)
            # Learnable bases depend on parameters and are never shared through the
            # basis-sampler cache.
            recompute = True
        self._basissampler = BlocksBasisSampler(
            list(in_type.representations), list(out_type.representations), generator,
            basis_filter=basis_filter, recompute=recompute,
        )
        if self.basissampler.dimension() == 0:
            raise ValueError(
                """
                The basis for the steerable filter is empty!
                Tune the `frequencies_cutoff`, `kernel_size`, `rings` or `basis_filter` parameters to allow
                for a larger basis.
            """
            )
        if learnable_eq and normalise_basis:
            self._basissampler.normalize(self._normalisation_points())
        self._basissampler.set_harmonic_probe(d)

        self.weights = Parameter(torch.zeros(self.basissampler.dimension()), requires_grad=True)

    def _normalisation_points(self, n: int = 9) -> torch.Tensor:
        """A cube of ``n**d`` points covering the filters' support (rings plus two
        widths), on which learnable bases are normalised once -- the point-cloud
        counterpart of normalising on the kernel grid."""
        radius = max(self._rings) + 2 * max(self._sigma)
        axis = torch.linspace(-radius, radius, n)
        grid = torch.stack(torch.meshgrid(*([axis] * self.d), indexing="ij"), dim=-1)
        return grid.reshape(-1, self.d)

    @abstractmethod
    def _build_kernel_basis(self, in_repr: Representation, out_repr: Representation,
                            **kwargs) -> KernelBasis:
        pass

    @property
    def basissampler(self) -> BlocksBasisSampler:
        r"""Submodule building the filter; also used directly to compute the messages."""
        return self._basissampler

    def expand_bias(self) -> Optional[torch.Tensor]:
        """Expand the bias in terms of :attr:`bias`."""
        if self.bias is None:
            return None
        return self.bias_expansion @ self.bias

    def _gram_spec(self) -> GramSpec:
        """The blocks of the probe filter, for tied_breaking's Gram implementation."""
        return GramSpec(self.basissampler, lambda b: b.sample_probe(), self.weights)

    def expand_probe_filter(self) -> torch.Tensor:
        """The filter on the harmonic probe, ``(H', out, in)``: the filter at offsets ``P``
        is ``einsum("ph,hoi->poi", basissampler.compute_harmonics(P), probe_filter)``.
        Cached while in eval mode."""
        cached = getattr(self, "_cached_probe_filter", None)
        if not self.training and cached is not None:
            return cached
        # tied_breaking.tied: unchanged unless tied_breaking.TIED_BREAKING is set (or for fixed layers)
        return tied(self, lambda: self.basissampler.expand_on_probe(self.weights), self._gram_spec())

    def expand_filter(self, points: torch.Tensor) -> torch.Tensor:
        """Expand the filter in terms of :attr:`weights` and sample it on ``points``
        ``(p, d)``: returns ``(p, out, in)``."""
        Y = self.basissampler.compute_harmonics(points)
        return torch.einsum("ph,hoi->poi", Y, self.expand_probe_filter())

    def expand_parameters(self, points: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Expand the filter on ``points`` and the bias."""
        return self.expand_filter(points), self.expand_bias()

    def forward(self, x: GeometricTensor, edge_index: torch.Tensor,  # type: ignore[override]
                edge_delta: Optional[torch.Tensor] = None,
                out_coords: Optional[torch.Tensor] = None) -> GeometricTensor:
        # (escnn's _RdPointConv.forward has the same extended signature.)
        r"""
        Convolve the feature field on the nodes of a geometric graph.

        Args:
            x (GeometricTensor): input field, its ``coords`` the node positions
            edge_index (torch.Tensor): ``(2, m)`` edges ``(source, target)``
            edge_delta (torch.Tensor, optional): ``(m, d)`` relative positions of the
                    edges; by default ``coords[source] - coords[target]``
            out_coords (torch.Tensor, optional): positions of a separate set of output
                    nodes, indexed by ``edge_index[1]``; by default the output lives on
                    the input nodes

        Returns:
            the output field, with ``coords`` the output node positions
        """
        assert isinstance(x, GeometricTensor)
        assert x.type == self.in_type
        assert len(edge_index.shape) == 2
        assert edge_index.shape[0] == 2

        pos_out = x.coords if out_coords is None else out_coords
        n_in, n_out = x.shape[0], pos_out.shape[0]
        if edge_delta is None:
            row, cols = edge_index
            edge_delta = x.coords[row] - pos_out[cols]

        if FACTORISED_POINTCONV and not edge_delta.requires_grad:
            Y = self.basissampler.compute_harmonics(edge_delta)
            out = factorised_messages(x.tensor, Y, self.expand_probe_filter(),
                                      edge_index[0], edge_index[1], n_out, aggr=str(self.aggr))
        else:
            out = self.propagate(edge_index, x=x.tensor, edge_delta=edge_delta, size=(n_in, n_out))

        _bias = self.expanded_bias if not self.training else self.expand_bias()
        if _bias is not None:
            out = out + _bias

        return GeometricTensor(out, self.out_type, coords=pos_out)

    def message(self, x_j: torch.Tensor, edge_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""The message along each edge: the filter at the edge's relative position
        applied to the source feature (escnn's per-edge computation)."""
        assert edge_delta is not None
        return self.basissampler.compute_messages(self.weights, x_j, edge_delta,
                                                  conv_first=True, dynamic=True)

    def train(self, mode: bool = True):
        r"""As escnn: in eval mode the expanded bias is cached. Additionally the filter
        on the harmonic probe is cached (it does not depend on the points)."""
        if mode:
            if hasattr(self, "expanded_bias"):
                del self.expanded_bias
            self._cached_probe_filter = None
        elif self.training:
            _bias = self.expand_bias()
            if _bias is not None:
                self.register_buffer("expanded_bias", _bias)
            else:
                self.expanded_bias = None
            with torch.no_grad():
                self._cached_probe_filter = tied(self, lambda: self.basissampler.expand_on_probe(self.weights), self._gram_spec())
        return super(_RdPointConv, self).train(mode)

    def evaluate_output_shape(self, input_shape: Tuple) -> Tuple:
        assert len(input_shape) == 2
        assert input_shape[1] == self.in_type.size
        return input_shape[0], self.out_type.size

    def __repr__(self):
        extra_lines = []
        extra_repr = self.extra_repr()
        if extra_repr:
            extra_lines = extra_repr.split("\n")
        main_str = self._get_name() + "("
        if len(extra_lines) == 1:
            main_str += extra_lines[0]
        else:
            main_str += "\n  " + "\n  ".join(extra_lines) + "\n"
        main_str += ")"
        return main_str

    def extra_repr(self):
        s = "{in_type}, {out_type}"
        if self.groups != 1:
            s += ", groups={groups}"
        if self.bias is None:
            s += ", bias=False"
        if self.learnable_eq:
            s += ", learnable_eq=True, layer_id={layer_id}"
        return s.format(**self.__dict__)

    def check_equivariance(self, atol: float = 1e-5, rtol: float = 5e-6, assertion: bool = True,
                           verbose: bool = True):
        """As escnn's: random cloud, radius graph, every testing element of the gspace."""
        P = 30
        device = self.weights.device
        pos = torch.randn(P, self.d, device=device)
        x = torch.randn(P, self.in_type.size, device=device)
        x = GeometricTensor(x, self.in_type, pos)
        distance = torch.norm(pos.unsqueeze(1) - pos, dim=2, keepdim=False)
        thr = sorted(distance.view(-1).tolist())[int(P ** 2 // 16)]
        edge_index = torch.nonzero(distance < thr).T.contiguous()

        errors = []
        for el in self.space.testing_elements:
            out1 = self(x, edge_index).transform(el).tensor.detach().cpu().numpy()
            out2 = self(x.transform(el), edge_index).tensor.detach().cpu().numpy()
            errs = np.abs(out1 - out2)
            esum = np.maximum(np.abs(out1), np.abs(out2))
            esum[esum == 0.0] = 1
            tol = rtol * esum + atol
            if np.any(errs > tol) and verbose:
                print(out1[errs > tol])
                print(out2[errs > tol])
                print(tol[errs > tol])
            if assertion:
                assert np.all(errs < tol), (
                    'The error found during equivariance check with element "{}" is too high: '
                    "max = {}, mean = {} var ={}".format(el, errs.max(), errs.mean(), errs.var())
                )
            errors.append((el, errs.mean()))
        return errors
