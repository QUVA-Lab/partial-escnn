from typing import Any, Callable, List, Optional, Tuple, Union, cast

from escnn.nn.init import generalized_he_init
from escnn.group import Representation
from escnn.kernels import KernelBasis
from escnn.nn import FieldType
from escnn.nn.modules.pointconv.r2_point_convolution import compute_basis_params

from .rd_point_convolution import _RdPointConv

__all__ = ["R2PointConv"]


class R2PointConv(_RdPointConv):
    def __init__(
        self,
        in_type: FieldType,
        out_type: FieldType,
        groups: int = 1,
        bias: bool = True,
        sigma: Optional[Union[List[float], float]] = None,
        width: Optional[float] = None,
        n_rings: Optional[int] = None,
        frequencies_cutoff: Optional[Union[float, Callable[[float], float]]] = None,
        rings: Optional[List[float]] = None,
        basis_filter: Optional[Callable[[dict], bool]] = None,
        recompute: bool = False,
        initialize: bool = True,
        learnable_eq: bool = False,
        normalise_basis: bool = True,
        layer_id: Optional[int] = None,
        **mapping_kwargs,
    ):
        r"""
        G-steerable convolution over planar geometric graphs: :class:`escnn.nn.R2PointConv`,
        optionally with a learnable degree of equivariance.

        The arguments up to ``initialize`` are escnn's (see :class:`escnn.nn.R2PointConv`):
        ``width`` / ``n_rings`` or ``rings`` set the radii of the spherical shells the
        filters are parameterised on, ``sigma`` their widths, ``frequencies_cutoff`` the
        maximum frequency per radius. The rest are as for :class:`escnn2.r2convolution.R2Conv`:

        Args:
            learnable_eq (bool, optional): learn the degree of equivariance
            normalise_basis (bool, optional): learnable layers: normalise the basis once on
                    a cube of points covering the support (see ``_RdPointConv``)
            layer_id (int, optional): identifier of the learnt likelihood (shared by layers
                    with the same id); ``None`` assigns a new one
            **mapping_kwargs: passed to the learnable irrep mapping, e.g. ``L`` and ``L_out``
                    (bandlimits of the likelihood's unnormalised / normalised Fourier
                    coefficients)

        See :class:`escnn2.pointconv.rd_point_convolution._RdPointConv` for the forward
        pass (including the optional ``out_coords``).
        """
        # escnn annotates these parameters without Optional although None is its default
        basis_filter, self._rings, self._sigma, self._maximum_frequency = cast(
            Callable[..., Tuple[Any, List[float], List[float], int]], compute_basis_params
        )(frequencies_cutoff, rings, sigma, width, n_rings, basis_filter)

        super(R2PointConv, self).__init__(
            in_type,
            out_type,
            d=2,
            groups=groups,
            bias=bias,
            basis_filter=basis_filter,
            recompute=recompute,
            learnable_eq=learnable_eq,
            normalise_basis=normalise_basis,
            layer_id=layer_id,
            **mapping_kwargs,
        )

        if initialize:
            # by default, the weights are initialized with a generalized form of He's weight initialization
            generalized_he_init(self.weights.data, self.basissampler)

    def _build_kernel_basis(self, in_repr: Representation, out_repr: Representation,
                            **kwargs) -> KernelBasis:
        return self.space.build_kernel_basis(
            in_repr, out_repr, self._sigma, self._rings,
            maximum_frequency=self._maximum_frequency, **kwargs,
        )
