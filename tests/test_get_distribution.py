"""IrrepsMapFourierBLact.get_distribution: batched sampling matrix vs escnn's own construction.
Port of benchmarks/test_get_distribution.py (the timing report is left to the script)."""

import numpy as np
import pytest
import torch
from escnn.group import o3_group, so3_group

import escnn2.kernels.irreps_mapping as imap
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3
from _helpers import new_layer_id


@pytest.fixture(scope="module", params=["SO3", "O3"])
def sampled(request):
    G = so3_group() if request.param == "SO3" else o3_group()
    im = imap.IrrepsMapFourierBLact(new_layer_id(), G, L=2, L_out=4)
    torch.manual_seed(0)
    with torch.no_grad():
        im.fts_in.add_(0.5 * torch.randn_like(im.fts_in))
    im.get_fourier_transforms([])
    imap._INV_FOURIER_CACHE.clear()
    f, _, data = im.get_distribution(n=30, sphere=True, n_theta=4)
    return request.param, G, im, f, data


def test_matches_escnn_construction(sampled):
    name, G, im, f, data = sampled
    assert data is not None
    irreps = list(im.out_irreps)
    fn3d, fn = im.__dict__["inv_fourier_fn3d"], im.__dict__["inv_fourier_fn"]
    ref3d = InvFourier(im.act, irreps=irreps, channels=1, grid=fn3d.grid)
    ref = InvFourier(im.act, irreps=irreps, channels=1, grid=fn.grid)
    x = ref.in_type(im.fts_out[None, :].detach().cpu())
    f_ref = ref(x).flatten().numpy().reshape(f.shape)
    f3_ref = ref3d(x).flatten().numpy()
    f3 = np.concatenate([data["f_id"], data["f"]])
    assert np.abs(f - f_ref).max() / np.abs(f_ref).max() < 1e-6, "per-axis distribution"
    assert np.abs(f3 - f3_ref).max() / np.abs(f3_ref).max() < 1e-6, "sphere distribution"
    assert (fn3d.A - ref3d.A).abs().max().item() / ref3d.A.abs().max().item() < 1e-6, "sampling matrix"


def test_validation_rejects_wrong_matrix(sampled):
    name, G, im, _, _ = sampled
    fn3d = im.__dict__["inv_fourier_fn3d"]
    ev = [g.to("EV") for g in fn3d.grid]
    flips = np.array([int(e[0]) for e in ev]) if name == "O3" else None
    rv = np.stack([np.asarray(e[1] if name == "O3" else e, dtype=np.float64) for e in ev])
    with pytest.raises(ValueError):
        sampling_matrix_so3(G, list(im.out_irreps), -rv, flips, check=fn3d.grid)


def test_samplers_not_in_state_dict(sampled):
    im = sampled[2]
    assert not [k for k in im.state_dict() if "inv_fourier" in k]
