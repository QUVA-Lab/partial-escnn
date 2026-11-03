"""Tied symmetry breaking (escnn2.tied_breaking). Port of benchmarks/test_tied_breaking.py.

For learnable R2Conv (O(2), SO(2)), R3Conv (O(3)), Linear (O(3)) and R3PointConv (O(3)), with the fused
basis maps on and off:

1. off (TIED_BREAKING = None): the kernel is exactly the original one
2. uniform likelihood: the kernel equals its equivariant part K_0, tied or not
3. non-uniform likelihood, tied: breaking > 0 and the tied kernel is homogeneous in the weights
4. inflating the breaking-only weights x10 inflates the untied breaking fraction, not the tied one
5. gradients reach the weights and the likelihood when tied
6. a SteerablePointNet with tied layers trains, and is unchanged by tying at the uniform start
7. eval mode uses the tied kernel too
8. all-zero weights give finite gradients when tied
9. batched (vmapped) expansions = one-by-one expansions, without falling back
10. the Gram implementation equals the exact reference K_0 + α ||K_0|| A_w λ_⊥ / n(w)
"""

import warnings

import pytest
import torch
from escnn.nn import FieldType

import escnn2.basissampler_singleblock as bss
import escnn2.tied_breaking as tb
from escnn2 import gspaces as g2
from escnn2.linear import Linear
from escnn2.pointconv import R3PointConv
from escnn2.pointconv.point_attention import point_type
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv
from networks.networks_point import SteerablePointNet
from _helpers import maps_of, new_layer_id, randomise

KW = dict(learnable_eq=True, L=2, L_out=4)
ALPHA = 0.5


def conv2(gs):
    vec = gs.irrep(*gs.fibergroup.bl_irreps(1)[-1])
    t_in = FieldType(gs, [gs.trivial_repr, vec])
    t_out = FieldType(gs, [gs.trivial_repr] * 2 + [vec] * 2)
    return R2Conv(t_in, t_out, 5, padding=2, layer_id=new_layer_id(), **KW)


def _types3():
    gs = g2.flipRot3dOnR3()
    return (FieldType(gs, [gs.trivial_repr, gs.basespace_action]),
            FieldType(gs, [gs.trivial_repr, gs.basespace_action] * 2))


def conv3():
    t_in, t_out = _types3()
    return R3Conv(t_in, t_out, 3, padding=1, layer_id=new_layer_id(), **KW)


def linear():
    _, t = _types3()
    return Linear(point_type(t), point_type(t), layer_id=new_layer_id(), **KW)


def pconv():
    t_in, t_out = _types3()
    return R3PointConv(t_in, t_out, width=1.0, n_rings=3, frequencies_cutoff=2.0, layer_id=new_layer_id(), **KW)


LAYERS = {"R2Conv-O2": lambda: conv2(g2.flipRot2dOnR2(-1)), "R2Conv-SO2": lambda: conv2(g2.rot2dOnR2(-1)),
          "R3Conv-O3": conv3, "Linear-O3": linear, "R3PointConv-O3": pconv}


def kernel(m):
    return m.expand_probe_filter() if isinstance(m, R3PointConv) else m.expand_parameters()[0]


def raw(m):
    if isinstance(m, R3PointConv):
        return lambda: m.basissampler.expand_on_probe(m.weights)
    if isinstance(m, Linear):
        return lambda: m.basisexpansion(m.weights, m._point)
    return lambda: m.basisexpansion(m.weights, m.grid.type(m.weights.dtype))


def as_kernel(m, K, shape):
    """A raw expansion (k..., O, I layout) in the layout of `kernel(m)`."""
    return K if isinstance(m, R3PointConv) else K.permute(1, 2, 0).reshape(shape)


def nrel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


@pytest.fixture(params=[True, False], ids=["fused", "unfused"])
def fused(request):
    bss.FUSE_LEARNABLE_BASIS = request.param
    return request.param


@pytest.fixture(params=list(LAYERS))
def layer(request, fused):
    return LAYERS[request.param]()


@pytest.fixture
def tied_layer(layer):
    """The layer with a non-uniform likelihood, tied with α = 0.5."""
    randomise(layer, 0.3, torch.Generator().manual_seed(1))
    tb.TIED_BREAKING = ALPHA
    return layer


def test_off_and_uniform(layer):
    m = layer
    K_off = kernel(m).detach().clone()
    K_raw = raw(m)().detach()
    assert nrel(K_off, as_kernel(m, K_raw, K_off.shape)) < 1e-6, "1. off: kernel unchanged"
    _, K0, _ = tb._parts(m, raw(m))
    assert nrel(K_raw, K0) < 1e-5, "2. uniform: K = K_0"
    tb.TIED_BREAKING = ALPHA
    assert nrel(kernel(m).detach(), K_off) < 1e-5, "2. uniform: tied = untied"


def test_tied_breaking_homogeneous(tied_layer):
    m = tied_layer
    Kt = kernel(m).detach().clone()
    _, K0, _ = tb._parts(m, raw(m))
    K0 = (K0.permute(1, 2, 0) if Kt.shape != K0.shape else K0).reshape(Kt.shape)
    assert float((Kt - K0).norm() / Kt.norm()) > 1e-3, "3. tied: breaking > 0"
    with torch.no_grad():
        m.weights.mul_(3.0)
    Kt3 = kernel(m).detach()
    assert nrel(Kt3, 3 * Kt) < 1e-4, "3. tied kernel homogeneous in the weights"


def breaking_only_weights(m):
    """Indices of the weights whose basis elements have no equivariant part (K_0 of a unit weight is ~0)."""
    w0 = m.weights.detach().clone()
    out = []
    with torch.no_grad():
        for i in range(w0.numel()):
            m.weights.zero_()
            m.weights[i] = 1.0
            K, K0, _ = tb._parts(m, raw(m))
            if float(K0.norm()) < 1e-6 * max(float(K.norm()), 1e-12) or float(K0.norm()) < 1e-9:
                out.append(i)
        m.weights.copy_(w0)
    return out


def test_loophole_closed(tied_layer):
    m = tied_layer
    idx = breaking_only_weights(m)
    if not idx:
        pytest.skip("no breaking-only weights in this layer")

    def fractions():
        f_t = tb.breaking_fraction(m, raw(m))
        tb.TIED_BREAKING = None
        f_u = tb.breaking_fraction(m, raw(m))
        tb.TIED_BREAKING = ALPHA
        return f_u, f_t

    u0, t0 = fractions()
    with torch.no_grad():
        m.weights[idx] *= 10
    u1, t1 = fractions()
    assert u1 - u0 > 0.1, f"untied {u0:.3f} -> {u1:.3f}"
    assert abs(t1 - t0) < 0.01, f"tied {t0:.3f} -> {t1:.3f}"


def test_batched_equals_one_by_one(tied_layer):
    m = tied_layer
    res = []
    for batched in (False, True):
        tb.TIED_BATCHED = batched
        tb._evaluate_many._warned = False      # report every fall-back
        m.zero_grad()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            K = kernel(m)
            K.square().sum().backward()
        res.append((K.detach().clone(), m.weights.grad.clone(), maps_of(m)[0]._leaf().grad.clone(),
                    any("vmap" in str(c.message) for c in caught)))
    assert not res[1][3], "the batched expansion fell back to the loop"
    assert nrel(res[1][0], res[0][0]) < 1e-5
    assert nrel(res[1][1], res[0][1]) < 1e-4
    assert nrel(res[1][2], res[0][2]) < 1e-4


def exact_reference(m):
    """The tied kernel with the exact n(w): every non-trivial unit coefficient vector instead of probes."""
    maps = tb._maps(m)
    for im in maps:
        im.get_fourier_transforms([])
    batch, n_perp = [], 0
    for im in maps:
        f = im.fts_out
        mask = tb._trivial_mask(im, f)
        units = torch.eye(f.numel(), dtype=f.dtype, device=f.device)[mask == 0]
        n_perp += units.shape[0]
        batch.append((f, mask, units))
    total = sum(u.shape[0] for _, _, u in batch)
    rows, off = [], 0
    for f, mask, units in batch:
        # rows: trivial part, non-trivial part, then the unit vectors of every map (zeros for the other maps)
        U = torch.zeros(total, f.numel(), dtype=f.dtype, device=f.device)
        U[off:off + units.shape[0]] = units
        off += units.shape[0]
        rows.append(torch.cat([torch.stack([(f * mask).detach(), f * (1 - mask)]), U]))
    Ks = tb._evaluate_many(raw(m), maps, rows).float()
    K0, brk, KU = Ks[0], Ks[1], Ks[2:]
    n2 = KU.square().flatten(1).sum(1).sum() / n_perp
    return K0 + ALPHA * (K0.square().sum() + tb._EPS).sqrt() * brk / (n2 + tb._EPS).sqrt()


def test_gram_equals_exact_reference(tied_layer):
    m = tied_layer
    R = torch.randn(kernel(m).shape, generator=torch.Generator().manual_seed(3))
    grads = []
    for ref in (True, False):
        m.zero_grad()
        K = as_kernel(m, exact_reference(m), R.shape) if ref else kernel(m)
        (K.float() * R).sum().backward()
        grads.append((K.detach().clone(), m.weights.grad.clone(), maps_of(m)[0]._leaf().grad.clone()))
    assert nrel(grads[1][0], grads[0][0]) < 1e-5, "kernel"
    assert nrel(grads[1][1], grads[0][1]) < 1e-4, "weight gradients"
    assert nrel(grads[1][2], grads[0][2]) < 1e-4, "likelihood gradients"


def test_eval_zero_weights_gradients(tied_layer):
    m = tied_layer
    K_train = kernel(m).detach().clone()
    m.eval()
    K_eval = (m.expand_probe_filter() if isinstance(m, R3PointConv)
              else (m.filter if hasattr(m, "filter") else m.matrix)).detach()
    m.train()
    assert float((K_eval.reshape(-1) - K_train.reshape(-1)).norm() / K_train.norm()) < 1e-5, \
        "7. eval mode: the same tied kernel"

    m.zero_grad()
    kernel(m).square().sum().backward()
    assert float(m.weights.grad.abs().sum()) > 0, "5. gradient reaches the weights"
    g_l = maps_of(m)[0]._leaf().grad
    assert g_l is not None and float(g_l.abs().sum()) > 0, "5. gradient reaches λ"

    with torch.no_grad():
        m.weights.zero_()
    m.zero_grad()
    kernel(m).square().sum().backward()
    assert m.weights.grad is not None and bool(torch.isfinite(m.weights.grad).all()), "8. zero weights: finite"


def test_network(device, iteration):
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(2 * 256, 3, generator=g)
    pos = (pos / pos.norm(dim=1, keepdim=True) * torch.rand(2 * 256, 1, generator=g)).to(device)
    normal = torch.nn.functional.normalize(torch.randn(2 * 256, 3, generator=g), dim=1).to(device)
    b = torch.arange(2).repeat_interleave(256).to(device)
    outs = []
    for alpha in (None, ALPHA):
        tb.TIED_BREAKING = alpha
        torch.manual_seed(5)
        net = SteerablePointNet(group="O3", n_classes=5, channels=2, learn_eq=True, L_in=2, L_out=4,
                                iteration=iteration()).to(device).eval()
        with torch.no_grad():
            outs.append(net(pos, normal, b, n_clouds=2))
        net.train()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss = torch.nn.functional.cross_entropy(net(pos, normal, b, n_clouds=2), torch.tensor([0, 1], device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss), f"training step (alpha {alpha})"
    assert float((outs[0] - outs[1]).abs().max() / outs[0].abs().max()) < 1e-4, "uniform start: tying changes nothing"
