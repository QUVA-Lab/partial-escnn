"""The loss helpers of experiments/util.py and a training step of the experiment networks
(the checks experiments/cnn_test.py and mlp_test.py run by hand)."""

import types

import pytest
import torch
from escnn.group import o2_group

import escnn2.kernels.irreps_mapping as imm
import escnn2.tied_breaking as tb
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
from util import configure_likelihood, drop_eq_grads, get_irrepsmaps, get_kl_loss, get_shift_loss, likelihood_params
from _helpers import refresh


def chain(ids):
    G = o2_group()
    maps = [IrrepsMapFourierBLact(i, G, L=2, L_out=4) for i in ids]
    for m in maps:
        with torch.no_grad():
            m.fts_in.add_(0.3 * torch.randn_like(m.fts_in))
        refresh(m)
    return maps


def test_kl_loss_pairs_consecutive_layers(lid):
    base = lid()
    maps = chain([base, base + 1, base + 2])
    kl, kl_u = get_kl_loss(maps)
    want_u = maps[0].kl_divergence(None).squeeze() / 3
    want = (maps[1].kl_divergence(maps[0]).squeeze() + maps[2].kl_divergence(maps[1]).squeeze()) / 3
    assert torch.allclose(kl_u, want_u) and torch.allclose(kl, want)


def test_kl_loss_non_contiguous_ids_fall_back_to_uniform(lid):
    """Documented pitfall: a layer whose layer_id - 1 is missing is compared with the uniform prior."""
    base = lid()
    maps = chain([base, base + 2])
    kl, kl_u = get_kl_loss(maps)
    assert kl == 0
    want = (maps[0].kl_divergence(None).squeeze() + maps[1].kl_divergence(None).squeeze()) / 2
    assert torch.allclose(kl_u, want)


def test_shift_loss_is_minus_identity_val(lid):
    maps = chain([lid(), lid()])
    want = sum(-m.activation.identity_val.flatten()[0] for m in maps)
    assert torch.allclose(get_shift_loss(maps), want)


def test_drop_eq_grads(lid):
    maps = chain([lid()])
    (maps[0].fts_out ** 2).sum().backward()
    assert maps[0].fts_in.grad is not None
    drop_eq_grads(maps)
    assert all(p.grad is None for p in likelihood_params(maps))


def test_configure_likelihood_sets_switches():
    configure_likelihood(dict(group="O3", likelihood="square", legacy_kl=True, pd=True, eq_subgroup="so2",
                              eq_axis="shared", eq_subgroup_layers=2, tied_breaking=0.1))
    assert imm.LIKELIHOOD == "square" and imm.KL_ESTIMATOR == "legacy" and imm.POSITIVE_DEFINITE
    assert imm.SUBGROUP == ((False, False, -1), "shared") and imm.SUBGROUP_LAYERS == 2
    assert tb.TIED_BREAKING == 0.1
    configure_likelihood(types.SimpleNamespace(group="O3"))     # an argparse namespace with defaults
    assert imm.LIKELIHOOD == "grid" and imm.KL_ESTIMATOR == "auto" and not imm.POSITIVE_DEFINITE
    assert imm.SUBGROUP is None and imm.SUBGROUP_LAYERS is None and tb.TIED_BREAKING is None


def train_step(model, x, target_loss):
    irrepmaps = get_irrepsmaps(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    out = model(x)
    out = out.tensor if hasattr(out, "tensor") else out
    kl, kl_u = get_kl_loss(irrepmaps)
    loss = target_loss(out) + 0.1 * kl + 0.1 * kl_u + 0.1 * get_shift_loss(irrepmaps)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss, irrepmaps


@pytest.mark.parametrize("group,restrict", [("O2", False), ("SO2", True)])
def test_steerable_cnn_training_step(group, restrict, iteration):
    from networks.networks_cnn import SteerableCNN
    model = SteerableCNN.from_group(group, mnist_type="double", restrict=restrict, n_classes=10, learn_eq=True,
                                    one_eq=False, iteration=iteration(), L_in=2, L_out=4)
    model.train()
    loss, irrepmaps = train_step(model, torch.randn(4, 1, 56, 56),
                                 lambda out: torch.nn.functional.cross_entropy(out, torch.randint(0, 10, (4,))))
    assert torch.isfinite(loss)
    assert len({m.layer_id for m in irrepmaps}) > 1, "one likelihood per layer"
    assert all(m.fts_in.grad is not None for m in irrepmaps)


def test_o2_steerable_mlp_training_step(iteration):
    from networks.networks import O2SteerableMLP
    model = O2SteerableMLP(2, learn_eq=True, one_eq=False, iteration=iteration())
    loss, irrepmaps = train_step(model, torch.randn(16, 2), lambda out: out.square().mean())
    assert torch.isfinite(loss)
    assert irrepmaps and all(m.fts_in.grad is not None for m in irrepmaps)


def test_two_models_with_disjoint_iterations_do_not_share(iteration):
    """networks_cnn offsets layer ids by 100 * iteration so models of one sweep keep separate likelihoods."""
    from networks.networks_cnn import SteerableCNN
    a, b = (SteerableCNN.from_group("O2", mnist_type="double", n_classes=10, learn_eq=True, one_eq=False,
                                    iteration=iteration(), L_in=2, L_out=4) for _ in range(2))
    ids_a = {id(m) for m in get_irrepsmaps(a)}
    assert ids_a and not ids_a & {id(m) for m in get_irrepsmaps(b)}
