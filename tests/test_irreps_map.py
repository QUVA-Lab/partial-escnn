"""IrrepsMapFourierBLact invariants that CLAUDE.md documents and the scripts do not test on their own:
initialisation, instance sharing by layer id, empty tensor products, and the refresh protocol."""

import pytest
import torch
from escnn.group import cyclic_group, o2_group, o3_group, so2_group, so3_group

import escnn2.kernels.irreps_mapping as imm
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, _RECOMPUTE_FT
from _helpers import refresh

GROUPS = {"SO2": so2_group, "O2": o2_group, "C8": lambda: cyclic_group(8), "SO3": so3_group, "O3": o3_group}


@pytest.mark.parametrize("group", list(GROUPS))
def test_uniform_initialisation(group, lid):
    """fts_in starts as 1 on the trivial irrep, 0 elsewhere; the normalised λ is uniform too."""
    m = IrrepsMapFourierBLact(lid(), GROUPS[group](), L=2, L_out=4)
    f = m.fts_in.detach()
    assert float(f[0]) == 1.0 and float(f[1:].abs().max()) == 0.0
    out = refresh(m).detach()
    assert abs(float(out[0]) - 1) < 1e-5 and float(out[1:].abs().max()) < 1e-5


def test_generator_shares_instances_by_layer_id(lid):
    G = o2_group()
    a, b = lid(), lid()
    m1 = IrrepsMapFourierBLact._generator(a, G, L=2, L_out=4)
    assert IrrepsMapFourierBLact._generator(a, G, L=2, L_out=4) is m1
    assert IrrepsMapFourierBLact._generator(b, G, L=2, L_out=4) is not m1
    assert IrrepsMapFourierBLact._generator(a, G, L=3, L_out=4) is not m1, "the cache key includes L"


def test_empty_tensor_product_is_zero_width(lid):
    """A pair whose tensor product has no irrep within L_out maps to a (0, d_j, d_J) tensor."""
    G = so2_group()
    m = IrrepsMapFourierBLact(lid(), G, L=1, L_out=1)
    c = m(G.irrep(3), G.irrep(0))              # 3 x 0 = 3, beyond L_out = 1
    assert c.shape == (0, G.irrep(3).size, G.irrep(0).size)
    assert f"{G.irrep(3).id}{G.irrep(0).id}" in m.empty_tensor_prod
    assert m.dim(G.irrep(3), G.irrep(0)) == 0
    c = m(G.irrep(1), G.irrep(1))              # 1 x 1 = 0 + 2: frequency 0 is within the band
    assert c.shape[0] > 0


@pytest.mark.parametrize("group", ["O2", "SO3"])
def test_mapping_at_uniform_is_equivariant_projection(group, lid):
    """At uniform λ only the trivial irrep of j x J carries a coefficient: c^{jJ} is non-zero iff j = J."""
    G = GROUPS[group]()
    m = IrrepsMapFourierBLact(lid(), G, L=2, L_out=2)
    irreps = [G.irrep(*i) for i in G.bl_irreps(2)]
    for j in irreps:
        for J in irreps:
            c = m(j, J).detach()
            nonzero = c.numel() > 0 and float(c.abs().max()) > 1e-6
            assert nonzero == (j.id == J.id), f"{j.id} x {J.id}"


def test_refresh_protocol(lid):
    """The normalisation reruns only when the map is dirty: in a forward-only (no_grad) loop λ never refreshes;
    the backward hook on fts_in marks the map dirty."""
    m = IrrepsMapFourierBLact(lid(), so3_group(), L=2, L_out=2)
    refresh(m)
    before = m.fts_out.detach().clone()
    with torch.no_grad():
        m.fts_in.add_(0.5 * torch.randn_like(m.fts_in))       # in place: the hook does not fire
        m.get_fourier_transforms([])
        assert torch.equal(m.fts_out, before), "no refresh without the dirty flag"
        _RECOMPUTE_FT[m] = True
        m.get_fourier_transforms([])
        assert not torch.equal(m.fts_out, before), "refresh once marked dirty"
        assert not _RECOMPUTE_FT[m]
    _RECOMPUTE_FT[m] = True
    m.get_fourier_transforms([])
    _RECOMPUTE_FT[m] = False
    m.fts_out.square().sum().backward()
    assert _RECOMPUTE_FT[m], "backward marks the map dirty"


def test_mapping_cache_cleared_on_refresh(lid):
    G = o2_group()
    m = IrrepsMapFourierBLact(lid(), G, L=2, L_out=4)
    j, J = G.irrep(1, 1), G.irrep(1, 2)
    c0 = m(j, J).detach().clone()
    with torch.no_grad():
        m.fts_in.add_(0.5 * torch.randn_like(m.fts_in))
    _RECOMPUTE_FT[m] = True
    c1 = m(j, J).detach()
    assert not torch.allclose(c0, c1), "a dirty map rebuilds c^{jJ}"


@pytest.mark.parametrize("group", ["SO2", "O3"])
def test_kl_to_uniform_zero_at_uniform(group, lid):
    m = IrrepsMapFourierBLact(lid(), GROUPS[group](), L=2, L_out=2)
    refresh(m)
    assert abs(float(m.kl_divergence(None))) < 1e-5
    with torch.no_grad():
        m.fts_in.add_(0.5 * torch.randn_like(m.fts_in))
    refresh(m)
    assert float(m.kl_divergence(None)) > 1e-4


def test_likelihood_parameters_default(lid):
    m = IrrepsMapFourierBLact(lid(), o2_group(), L=2, L_out=4)
    params = m.likelihood_parameters()
    assert len(params) == 1 and params[0] is m._leaf() and m._leaf() is m.fts_in


def test_unknown_likelihood_rejected(lid):
    imm.LIKELIHOOD = "no-such-mode"
    with pytest.raises(Exception):
        IrrepsMapFourierBLact(lid(), o3_group(), L=2, L_out=4)
