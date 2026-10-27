from escnn import group, gspaces, nn
import torch
import numpy as np
import wandb
from torchvision.transforms.functional import InterpolationMode
import torchvision.transforms.functional as TF
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
import matplotlib.pyplot as plt

import plotly.graph_objects as go
import plotly.express as px
from math import pi
import matplotlib.pyplot as plt
import os
import random
import sys

sys.path.append("..")
from networks import RPPBlock, EqResBlock, ResBlock

from PIL import Image

plt.rcParams["agg.path.chunksize"] = 200

plt.switch_backend("agg")


def RPPConv_L2(mdl, conv_wd, basic_wd):
    conv_l2 = 0.0
    basic_l2 = 0.0
    for block0 in mdl.layers_eq:
        for block1 in block0:
            if isinstance(block1, nn.SequentialModule):
                for operator in block1:
                    if operator.__class__.__name__ == "RPPBlock":
                        conv_l2 += sum(
                            [
                                p.pow(2).sum()
                                for p in operator.conveq.parameters()
                                if p.requires_grad
                            ]
                        )
                        basic_l2 += sum(
                            [
                                p.pow(2).sum()
                                for p in operator.conv.parameters()
                                if p.requires_grad
                            ]
                        )
            elif isinstance(block1, RPPBlock):
                conv_l2 += sum(
                    [
                        p.pow(2).sum()
                        for p in block1.conveq.parameters()
                        if p.requires_grad
                    ]
                )
                basic_l2 += sum(
                    [
                        p.pow(2).sum()
                        for p in block1.conv.parameters()
                        if p.requires_grad
                    ]
                )
    return conv_wd * conv_l2 + basic_wd * basic_l2


def set_seed(iteration):
    random.seed(iteration)
    torch.manual_seed(iteration)
    np.random.seed(iteration)


def test_eq(
    network,
    data_loader,
    config,
    device,
    group=group.o2_group(),
    n=100,
):
    act = gspaces.flipRot2dOnR2()
    trans_type = nn.FieldType(act, [act.trivial_repr])
    img_b, _ = next(iter(data_loader))
    img_b = img_b[:20].to(device)
    transformed_images_list = [
        trans_type(img_b).transform(trans).tensor
        for trans in group.testing_elements(n=n)
    ]
    network.eval()

    errors = []
    with torch.no_grad():
        preds = network(img_b)
        preds_norm = torch.linalg.norm(preds, axis=1)

        for transformed_images in transformed_images_list:
            trans_preds = network(transformed_images)
            error = (torch.linalg.norm(trans_preds - preds, axis=1) / preds_norm).mean()
            errors.append(error.item())

    g_elements = np.arange(4 * np.pi, n)

    data = [
        [g_element, error, network.network_name, config.dataset_symmetries]
        for (g_element, error) in zip(g_elements, errors)
    ]

    table = wandb.Table(
        data=data,
        columns=["transformation element", "error", "network_name", "symmetries"],
    )

    wandb.log(
        {
            "Equivariance error": wandb.plot.line(
                table, "transformation element", "error", title="Equivariance error"
            )
        }
    )
    network.train()
    return errors


class Rotate90Transform:
    def __init__(self, angles=[0, 90, 180, 270]):
        self.angles = angles

    def __call__(self, x):
        angle_small = np.random.uniform(-180, 180)
        # im = Image.fromarray((x.numpy().squeeze() * 255).astype(np.uint8))
        # im.save(f"{angle_small}-before.png")
        x = TF.rotate(x, int(angle_small), InterpolationMode.BILINEAR)
        angle = np.random.choice(self.angles) - angle_small
        img = TF.rotate(x, int(angle), InterpolationMode.BILINEAR)
        # im = Image.fromarray((img.numpy().squeeze() * 255).astype(np.uint8))
        # im.save(f"{angle_small}-after.png")
        # print("hokee")
        return img


def get_kl_loss(irrepmaps):
    irrepmaps = {irrepmap.layer_id: irrepmap for irrepmap in irrepmaps}
    kl_loss_sum = 0
    kl_uniform = 0
    for layer_id, irrepmap in irrepmaps.items():
        if layer_id == 0 or (layer_id - 1) not in irrepmaps:
            kl_uniform += irrepmap.kl_divergence(None).squeeze() / len(irrepmaps)
        else:
            kl_loss_sum += irrepmap.kl_divergence(
                irrepmaps[layer_id - 1]
            ).squeeze() / len(irrepmaps)
        # print(kl_loss)
    return kl_loss_sum, kl_uniform


def get_shift_loss(irrepsmaps):
    loss = 0
    for irrepmap in irrepsmaps:
        if hasattr(irrepmap, "shift_loss"):
            loss += irrepmap.shift_loss.flatten()[0]

    return loss


def make_optimizer(model, irrepmaps, lr, eq_wd=0.0):
    """Adam for the network; for the irrep maps' unnormalised Fourier coefficients
    (``fts_in``) optionally decoupled weight decay ``eq_wd`` (AdamW). Decaying ``fts_in``
    shrinks the likelihood towards uniform by ``lr * eq_wd * fts_in`` per step whatever the
    gradient's scale, so directions the task gradient only jitters (where Adam's
    normalisation lets the likelihood random-walk) decay, while a consistent gradient still
    moves it. The trivial coefficient only shifts the logits, which the softmax ignores.
    With ``eq_wd=0`` this is plain Adam. The likelihood parameters are ``fts_in`` and, for
    ``LIKELIHOOD="sos"``, the extra functions of the normalisation (``likelihood_params``)."""
    lik = likelihood_params(irrepmaps)
    eq_params = {id(p) for p in lik}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in eq_params]
    groups = [dict(params=rest, weight_decay=0.0)]
    if lik:
        groups.append(dict(params=lik, weight_decay=eq_wd))
    return torch.optim.AdamW(groups, lr=lr)


def likelihood_params(irrepmaps):
    """All parameters that define the learnt likelihoods (``IrrepsMapFourierBLact.likelihood_parameters``:
    ``fts_in``, with SUBGROUP the learnt axis, for LIKELIHOOD="sos" the extra functions),
    deduplicated (shared maps)."""
    out, seen = [], set()
    for im in irrepmaps:
        for p in im.likelihood_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def drop_eq_grads(irrepmaps):
    """Discard the likelihoods' gradients (call between backward and optimiser step), so
    the optimiser skips them: the warm-up keeps every likelihood at its current value."""
    for p in likelihood_params(irrepmaps):
        p.grad = None


def get_class_function_loss(irrepmaps):
    """Squared norm of the part of the likelihoods' logits that is not a class function
    (not invariant under conjugation g -> h g h^-1). Per irrep, the Fourier block of a
    class function is a multiple of the identity; the penalty is the squared deviation of
    each block from that. Without a reason in the data to prefer an axis, it keeps the
    likelihood a function of the rotation angle (and the reflection part) alone, instead of
    concentrating on rotations about an arbitrarily chosen axis. Real irreps only."""
    loss = 0.0
    for im in irrepmaps:
        f = im.fts_in.float()
        off = 0
        for irr in im.in_irreps:
            psi = im.group.irrep(*irr)
            assert psi.sum_of_squares_constituents == 1, "class-function loss assumes real irreps"
            d = psi.size
            block = f[off:off + d * d].view(d, d)
            off += d * d
            if d > 1:
                eye = torch.eye(d, device=f.device, dtype=f.dtype)
                loss = loss + (block - torch.diagonal(block).mean() * eye).square().sum()
    return loss


# --eq_subgroup names -> escnn subgroup ids, per group (escnn2.kernels.irreps_mapping.SUBGROUP)
EQ_SUBGROUPS = {
    "O3": {"so2": (False, False, -1),     # rotations about z
           "so2xc2": (True, False, -1),   # ... and the inversion
           "cone": ("cone", -1),          # rotations about z and the mirrors containing z
           "dih": (False, True, -1),      # rotations about z and the 180 deg rotations about horizontal axes
           "cyl": (True, True, -1),       # all of the above and the inversion: the symmetry of an undirected z axis
           "d2h": (True, True, 2),        # the symmetry of the coordinate axes as undirected lines
           "so3": (False, "so3")},        # every rotation: only reflections can break
    "SO3": {"so2": (False, -1), "dih": (True, -1), "d2": (True, 2)},
    # 2D. The rotation subgroups are normal: constraining to them keeps whole irreps (for C_n:
    # the frequencies divisible by n), so e.g. c4 = every layer exactly 90-degree equivariant,
    # 45 degrees and continuous rotations still learnt. The dihedral ones (mirror axis at
    # angle 0) are not normal and keep part of each irrep's block.
    "O2": {"so2": (None, -1), "c2": (None, 2), "c4": (None, 4), "c8": (None, 8),
           "d1": (0.0, 1), "d2": (0.0, 2), "d4": (0.0, 4)},
    "SO2": {"c2": 2, "c4": 4, "c8": 8},
}


def configure_likelihood(config):
    """Set escnn2.kernels.irreps_mapping's module switches from a run's config (before the
    model is built): LIKELIHOOD (--likelihood), KL_ESTIMATOR (--legacy_kl) and SUBGROUP
    (--eq_subgroup, --eq_axis), SUBGROUP_LAYERS (--eq_subgroup_layers), POSITIVE_DEFINITE (--pd) and
    escnn2.tied_breaking.TIED_BREAKING (--tied_breaking). Training scripts and the analysis call this alike."""
    import ast
    import escnn2.kernels.irreps_mapping as irreps_mapping
    get = (lambda k, d=None: config.get(k, d)) if isinstance(config, dict) else (lambda k, d=None: getattr(config, k, d))
    irreps_mapping.LIKELIHOOD = get("likelihood", "grid") or "grid"
    irreps_mapping.KL_ESTIMATOR = "legacy" if get("legacy_kl", False) else "auto"
    irreps_mapping.POSITIVE_DEFINITE = bool(get("pd", False))
    sg = get("eq_subgroup", None)
    if not sg:
        irreps_mapping.SUBGROUP = None
    else:
        table = EQ_SUBGROUPS.get(get("group"), {})
        sg_id = table[sg] if sg in table else ast.literal_eval(sg)
        irreps_mapping.SUBGROUP = (sg_id, get("eq_axis", "z") or "z")
    n = get("eq_subgroup_layers", None)
    irreps_mapping.SUBGROUP_LAYERS = int(n) if n is not None else None
    import escnn2.tied_breaking as tied_breaking
    alpha = get("tied_breaking", None)
    tied_breaking.TIED_BREAKING = float(alpha) if alpha is not None else None


def layer_breaking_fractions(model) -> dict:
    """``||K - K_0|| / ||K||`` per learnable layer (tied or not; escnn2.tied_breaking): how much of each
    kernel is symmetry breaking, measured from the weights, to compare with what the likelihoods say."""
    import escnn2.tied_breaking as tb
    from escnn2.basissampler_blocks import BlocksBasisSampler
    from escnn2.linear import Linear
    from escnn2.rd_convolution import _RdConv
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, _RdConv) and isinstance(getattr(m, "basisexpansion", None), BlocksBasisSampler):
            fn = lambda m=m: m.basisexpansion(m.weights, m.grid.type(m.weights.dtype).to(m.weights.device))  # noqa: E731
        elif isinstance(m, Linear) and isinstance(getattr(m, "basisexpansion", None), BlocksBasisSampler):
            fn = lambda m=m: m.basisexpansion(m.weights, m._point)  # noqa: E731
        elif hasattr(m, "basissampler") and hasattr(m, "expand_probe_filter") and isinstance(m.basissampler, BlocksBasisSampler):
            fn = lambda m=m: m.basissampler.expand_on_probe(m.weights)  # noqa: E731
        else:
            continue
        if tb._maps(m):
            out[name] = tb.breaking_fraction(m, fn)
    return out


def head_norm_of(config) -> str:
    """The head normalisation of a run (--head_norm; the older --no_head_bn means "none")."""
    get = (lambda k, d=None: config.get(k, d)) if isinstance(config, dict) else (lambda k, d=None: getattr(config, k, d))
    return get("head_norm", None) or ("none" if get("no_head_bn", False) else "bn")


_GROUPS_2D = {}


def sample_elements(group_name: str, k: int, rng: np.random.Generator):
    """``k`` random elements as ``(flip, parameter, matrix)``. O(3) / SO(3): rotation vector (axis
    uniform, angle uniform in [0, pi], more small rotations than Haar) and the 3x3 matrix. O(2) /
    SO(2): angle uniform in [0, 2 pi) and the 2x2 standard representation. Flip uniform for O(n)."""
    if group_name in ("O2", "SO2"):
        from escnn.group import o2_group, so2_group
        if group_name not in _GROUPS_2D:
            _GROUPS_2D[group_name] = o2_group() if group_name == "O2" else so2_group()
        G = _GROUPS_2D[group_name]
        std = G.irrep(1, 1) if group_name == "O2" else G.irrep(1)
        out = []
        for _ in range(k):
            a = float(rng.uniform(0, 2 * np.pi))
            flip = int(rng.integers(2)) if group_name == "O2" else 0
            out.append((flip, a, std(G.element((flip, a)) if group_name == "O2" else G.element(a))))
        return out
    from scipy.spatial.transform import Rotation
    out = []
    for _ in range(k):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rv = axis * rng.uniform(0, np.pi)
        flip = int(rng.integers(2)) if group_name == "O3" else 0
        out.append((flip, rv, (-1) ** flip * Rotation.from_rotvec(rv).as_matrix()))
    return out


def data_axis(loader, n_batches: int = 16):
    """The training data's distinguished principal axis, to initialise a learnt subgroup axis
    (``irreps_mapping.AXIS_INIT``, ``--eq_axis_init data``): the mean over clouds of the centred,
    trace-normalised second-moment matrix (over ``n_batches`` batches of a PyTorch Geometric
    loader, with its training transforms), and the eigenvector whose eigenvalue is furthest from
    the other two. Returns ``(axis, eigenvalues, separation)``, separation = that gap / the largest
    eigenvalue (about 0 for isotropic data, where no axis is singled out)."""
    C, n = torch.zeros(3, 3, dtype=torch.float64), 0
    for i, data in enumerate(loader):
        if i >= n_batches:
            break
        pos, b = data.pos.double().cpu(), data.batch.cpu()
        k = int(b.max()) + 1
        mean = torch.zeros(k, 3, dtype=pos.dtype).index_add_(0, b, pos) / torch.bincount(b, minlength=k)[:, None]
        x = pos - mean[b]
        Ci = torch.zeros(k, 3, 3, dtype=pos.dtype).index_add_(0, b, x[:, :, None] * x[:, None, :])
        C += (Ci / Ci.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]).sum(0)
        n += k
    ev, V = torch.linalg.eigh(C / n)
    gaps = [min(abs(float(ev[i] - ev[j])) for j in range(3) if j != i) for i in range(3)]
    i = int(np.argmax(gaps))
    return V[:, i].numpy(), ev.numpy(), gaps[i] / float(ev.max())


def init_axis_from_data(config, loader, min_separation: float = 0.05):
    """``--eq_axis_init data``: set ``irreps_mapping.AXIS_INIT`` from ``data_axis`` before the model
    is built (left random when the data singles out no axis). Returns the stats to record."""
    import escnn2.kernels.irreps_mapping as irreps_mapping
    get = (lambda k, d=None: config.get(k, d)) if isinstance(config, dict) else (lambda k, d=None: getattr(config, k, d))
    irreps_mapping.AXIS_INIT = None
    if get("eq_axis_init", "random") != "data":
        return {}
    axis, ev, sep = data_axis(loader)
    use = sep >= min_separation
    print(f"data axis {np.round(axis, 3).tolist()} (eigenvalues {np.round(ev, 4).tolist()}, separation {sep:.3f})"
          + ("" if use else ": no distinguished axis, learnt axes start at random"))
    if use:
        irreps_mapping.AXIS_INIT = axis
    return dict(data_axis=axis.tolist(), data_axis_eigenvalues=ev.tolist(), data_axis_separation=sep, data_axis_used=use)


def transform_batch(data, M: torch.Tensor, attrs=("pos", "normal")):
    """A copy of a PyTorch Geometric batch with the vector attributes multiplied by ``M``."""
    data = data.clone()
    for a in attrs:
        v = getattr(data, a, None)
        if v is not None:
            with torch.autocast(device_type=v.device.type, enabled=False):
                setattr(data, a, v @ M.to(v).T)
    return data


@torch.no_grad()
def functional_agreement(model, data, elements, logits_fn) -> torch.Tensor:
    """``(k,)`` 1 - TV between the model's predictive distributions on ``data`` and on the
    transformed clouds, averaged over the batch, for each ``(flip, rotvec, M)`` element (eval
    mode, no gradient). ``logits_fn(model, data)`` returns the logits."""
    was_training = model.training
    model.eval()
    p0 = torch.softmax(logits_fn(model, data).float(), -1)
    out = []
    for _, _, M in elements:
        p = torch.softmax(logits_fn(model, transform_batch(data, torch.as_tensor(M))).float(), -1)
        out.append(1 - 0.5 * (p - p0).abs().sum(-1).mean())
    model.train(was_training)
    return torch.stack(out)


def _band_key(im, device):
    """Maps with the same group, output irreps and device share translation matrices."""
    return str(im.group), repr(im.out_irreps), str(device)


def _group_elements(G, elements):
    """The ``(flip, parameter, matrix)`` elements as elements of the irrep map's group ``G``."""
    if isinstance(G, group.O3):
        return [G.element((fl, p), param="EV") for fl, p, _ in elements]
    if isinstance(G, group.SO3):
        return [G.element(p, param="EV") for fl, p, _ in elements]
    if isinstance(G, group.O2):
        return [G.element((fl, p)) for fl, p, _ in elements]
    if isinstance(G, group.SO2):
        return [G.element(p) for fl, p, _ in elements]
    raise NotImplementedError(f"layer_equivariance: group {G}")


def _translations_of(elements):
    """``translations(im)`` for ``layer_equivariance``: the ``(k, n, n)`` matrices rho(h) of the
    ``(flip, rotvec, M)`` elements on the map's output irreps, computed once per band limit."""
    from escnn2.kernels.irreps_mapping import translation_matrices
    memo = {}

    def translations(im):
        dev = im.fts_out.device
        key = _band_key(im, dev)
        if key not in memo:
            memo[key] = torch.as_tensor(translation_matrices(im.group, im.out_irreps, _group_elements(im.group, elements)),
                                        dtype=torch.float32, device=dev)
        return memo[key]
    return translations


class ElementBank:
    """A fixed set of ``n`` random elements (``sample_elements``, seeded) whose translation
    matrices rho(h) are computed once per band limit and device and kept there, so a loss that
    needs a few random elements every step (``get_nesting_loss``) indexes them instead of
    evaluating the irreps on the CPU (~2 ms per element and band limit for O(3), L_out 4).
    ``n`` = 256 at L_out 4 (330 coefficients): 110 MB."""

    def __init__(self, group_name: str, n: int = 256, seed: int = 0):
        self.n = n
        self.elements = sample_elements(group_name, n, np.random.default_rng(seed))
        self._S = {}

    def translations(self, idx):
        """``translations(im)`` for ``layer_equivariance``, for the bank elements ``idx``."""
        from escnn2.kernels.irreps_mapping import translation_matrices
        idx_t = {}

        def translations(im):
            dev = im.fts_out.device
            key = _band_key(im, dev)
            if key not in self._S:
                self._S[key] = torch.as_tensor(
                    translation_matrices(im.group, im.out_irreps, _group_elements(im.group, self.elements)),
                    dtype=torch.float32, device=dev)
            if dev not in idx_t:
                idx_t[dev] = torch.as_tensor(idx, device=dev)
            return self._S[key][idx_t[dev]]
        return translations


def layer_equivariance(irrepmaps, elements=None, n_points: int = 4096, translations=None):
    """``[(layer_id, (k,))]`` degree of equivariance eq_l(h) = 1 - TV(lambda_l, lambda_l(h^-1 .)) of
    every distinct layer for each ``(flip, rotvec, M)`` element, with lambda_l = A_out @ fts_out
    the likelihood the layer uses, on ``n_points`` fixed Haar elements (the same for every layer
    with the same band limit); differentiable in the likelihoods. Call after the forward pass.
    Instead of ``elements``, ``translations(im)`` can supply the ``(k, n, n)`` matrices rho(h)
    (``ElementBank.translations``)."""
    from escnn2.kernels.irreps_mapping import _kl_sampling_matrix
    translations = translations or _translations_of(elements)
    out = []
    seen = set()
    for im in irrepmaps:
        if id(im) in seen:
            continue
        seen.add(id(im))
        f = im.fts_out.float()
        A = getattr(im, "_cal_A", None)
        if A is None or A.device != f.device:
            A = _kl_sampling_matrix(im.group, im.out_irreps, n_points, seed=1).to(f.device, torch.float32)
            im._cal_A = A
        S = translations(im)
        with torch.autocast(device_type=f.device.type, enabled=False):
            lam = A @ f
            lam_h = A @ (S @ f).T                      # (n_points, k): lambda(h^-1 g)
            out.append((im.layer_id, 1 - 0.5 * (lam[:, None] - lam_h).abs().mean(0) / lam.mean()))
    return out


def lambda_equivariance(irrepmaps, elements, n_points: int = 4096):
    """``(k,)`` degree of equivariance of the whole network as the likelihoods describe it:
    the product over the (distinct) layers of eq_l(h) (``layer_equivariance``)."""
    eq_net = None
    for _, eq in layer_equivariance(irrepmaps, elements, n_points):
        eq_net = eq if eq_net is None else eq_net * eq
    return eq_net


_NEST_BANKS = {}


def get_nesting_loss(irrepmaps, group_name: str, k: int = 4, rng=None, n_points: int = 4096):
    """Nesting of the layers' symmetries: a layer can only use the symmetry the previous layer
    kept (once layer l breaks h its output no longer transforms under h, so h-equivariance of
    layer l+1 buys nothing), so eq_{l+1}(h) <= eq_l(h) for every h. Penalises the regain
    ``mean_h max(0, eq_l(h) - eq_{l-1}(h))`` for ``k`` random elements, drawn each step from a
    fixed ``ElementBank`` of 256, with layer l-1 detached, so breaking more is free and the
    gradient reaches layer l only. Layers pair by ``layer_id`` and ``layer_id - 1``, as in
    ``get_kl_loss``; mean over pairs."""
    assert group_name in ("O3", "SO3", "O2", "SO2"), f"--nest: O3 / SO3 / O2 / SO2 only, not {group_name}"
    rng = rng if rng is not None else np.random.default_rng()
    bank = _NEST_BANKS.get(group_name)
    if bank is None:
        bank = _NEST_BANKS[group_name] = ElementBank(group_name)
    idx = rng.choice(bank.n, size=k, replace=False)
    eq = dict(layer_equivariance(irrepmaps, n_points=n_points, translations=bank.translations(idx)))
    regains = [torch.relu(e - eq[lid - 1].detach()).mean() for lid, e in eq.items() if lid - 1 in eq]
    if not regains:
        return torch.zeros(())
    return torch.stack(regains).mean()


def get_calibration_loss(model, data, irrepmaps, group_name: str, logits_fn, k: int = 2, rng=None):
    """Self-calibration of the likelihoods: squared difference between the network's degree of
    equivariance as the likelihoods describe it (``lambda_equivariance``) and as measured on
    the batch (``functional_agreement``, detached) for ``k`` random elements. The gradient
    reaches the likelihoods only. Returns ``(loss, eq_lambda, agreement)``."""
    rng = rng if rng is not None else np.random.default_rng()
    els = sample_elements(group_name, k, rng)
    target = functional_agreement(model, data, els, logits_fn)
    eq = lambda_equivariance(irrepmaps, els)
    return (eq - target).square().mean(), eq.detach(), target


def save_run_stats(path, stats, irrepmaps, **summary):
    """Write a run's timings and memory (``stats``, plus ``summary`` such as the best
    accuracies) and every layer's learnt likelihood to ``path`` (torch.save), for
    comparing runs, e.g. AMP vs fp32. The density is the normalised likelihood on the
    irrepmap's own group grid (the softmax of A @ fts_in), in fp32."""
    if torch.cuda.is_available():
        stats["peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2**20
    stats.update(summary)
    likelihoods = {}
    with torch.no_grad():
        for im in irrepmaps:
            if im.positive_definite:
                # the last update is not projected yet (the next refresh would do it)
                im._refresh_fts()
            device_type = im.fts_in.device.type
            with torch.autocast(device_type=device_type, enabled=False):
                logits = im.activation.A @ im.fts_in.float()
                likelihoods[im.layer_id] = dict(
                    fts_in=im.fts_in.detach().float().cpu(),
                    fts_out=im.fts_out.detach().float().cpu(),
                    density=torch.softmax(logits, 0).cpu() * logits.numel(),
                    kl_uniform=float(im.kl_divergence(None)),
                    likelihood=getattr(im, "likelihood_mode", "grid"),
                    # the layers use lambda = A_out @ fts_out (runs without this key: the old
                    # convention, irreps_mapping.legacy_layer_coefficients)
                    fourier="fixed",
                )
                if im.positive_definite:
                    likelihoods[im.layer_id].update(positive_definite=True)
                if im.subgroup is not None:
                    likelihoods[im.layer_id].update(subgroup=repr(im.subgroup.sg_id), axis=im.subgroup.axis())
    torch.save(dict(stats=stats, likelihoods=likelihoods), path)
    print(f"saved run stats to {path}")


def get_irrepsmaps(model):
    irrepmaps = list(
        filter(lambda x: isinstance(x, IrrepsMapFourierBLact), model.modules())
    )
    return irrepmaps


def number_of_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calc_accuracy(preds, targets):
    pred_class = torch.argmax(preds, dim=1)
    return ((pred_class == targets).sum() / pred_class.shape[0]).item()


def plot_signal(sphere_data: dict, label=None, f_max=None, f_min=None) -> None:
    # set up figure layouts
    _axis = dict(
        showbackground=False,
        showticklabels=False,
        showgrid=False,
        zeroline=True,
        title="",
        nticks=3,
    )

    _layout = dict(
        scene=dict(
            xaxis=dict(
                **_axis,
            ),
            yaxis=dict(
                **_axis,
            ),
            zaxis=dict(
                **_axis,
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=1, r=1, t=1, b=1),
    )

    _cmap_bwr = [
        [0, "rgb(0,50,255)"],
        [0.5, "rgb(200,200,200)"],
        [1, "rgb(255,50,0)"],
    ]

    f, f_identity, n, grid, n_theta = (
        sphere_data["f"],
        sphere_data["f_id"],
        sphere_data["n"],
        sphere_data["grid"],
        sphere_data["n_theta"],
    )
    if f_max is None:
        f_max = max(np.max(f), np.max(f_identity))
    if f_min is None:
        f_min = min(np.min(f), np.min(f_identity))

    n_points = (n**2) * n_theta
    # n_points = (n**2) * len(alphas)

    fs = np.split(f, len(f) // n_points)
    grid = grid
    if isinstance(grid[0].to("EV"), tuple):
        grid_array = np.array([elem.to("EV")[1] for elem in grid])
    else:
        grid_array = np.array([elem.to("EV") for elem in grid])
    thetas = np.linalg.norm(grid_array, axis=1)
    unique_theta = np.unique(np.round(thetas, 3))
    # grid_array /= thetas[:, None]
    # x = torch.outer(torch.cos(gamma), torch.sin(beta))
    # y = torch.outer(torch.sin(gamma), torch.sin(beta))
    # z = torch.outer(torch.ones(n), torch.cos(beta))

    x, y, z = (
        grid_array[: n**2, 0] / unique_theta[0],
        grid_array[: n**2, 1] / unique_theta[0],
        grid_array[: n**2, 2] / unique_theta[0],
    )

    thetas = [0] + list(unique_theta)
    figs = []
    for j, f in enumerate(fs):
        frames = []
        for i, theta in enumerate(thetas):
            data = []
            if i == 0:
                f_theta = np.ones_like(f[: n**2].reshape(n, n)) * f_identity[j]
                x_max, y_max, z_max = 0, 0, 0
                x_min, y_min, z_min = 0, 0, 0
            else:
                f_theta = f[(i - 1) * (n**2) : i * (n**2)].reshape(n, n)
                max_ind = np.argmax(f_theta)
                min_ind = np.argmin(f_theta)
                x_max, y_max, z_max = x[max_ind], y[max_ind], z[max_ind]
                x_min, y_min, z_min = x[min_ind], y[min_ind], z[min_ind]

            data += [
                go.Surface(
                    x=x.reshape(n, n),
                    y=y.reshape(n, n),
                    z=z.reshape(n, n),
                    surfacecolor=f_theta,
                    colorscale=_cmap_bwr,
                    cmin=f_min - 1e-3,
                    cmax=f_max,
                    opacity=1,
                    name=f"Equivariance",
                    showlegend=True,
                ),
                go.Scatter3d(
                    x=[x_max * 0.9, x_max * 1.5],
                    y=[y_max * 0.9, y_max * 1.5],
                    z=[z_max * 0.9, z_max * 1.5],
                    mode="lines+text",
                    line=dict(color="purple", width=30),
                    name="Maximum equivariance",
                    showlegend=True,
                    # text=["", f"({x_max:.2f}, {y_max:.2f}, {z_max:.2f})"],
                    # textfont=dict(size=60, color="purple"),
                ),
                go.Scatter3d(
                    x=[x_min * 0.9, x_min * 1.5],
                    y=[y_min * 0.9, y_min * 1.5],
                    z=[z_min * 0.9, z_min * 1.5],
                    mode="lines+text",
                    line=dict(color="darkgreen", width=30),
                    name="Minimum equivariance",
                    showlegend=True,
                    # text=["", f"({x_min:.2f}, {y_min:.2f}, {z_min:.2f})"],
                    # textfont=dict(size=60, color="darkgreen"),
                ),
                go.Scatter3d(
                    x=[-x_max * 0.9, -x_max * 1.5],
                    y=[-y_max * 0.9, -y_max * 1.5],
                    z=[-z_max * 0.9, -z_max * 1.5],
                    mode="lines+text",
                    line=dict(color="purple", width=30, dash="longdash"),
                    name="Maximum equivariance complement",
                    showlegend=True,
                    # text=["", f"({x_max:.2f}, {y_max:.2f}, {z_max:.2f})"],
                    # textfont=dict(size=60, color="purple"),
                ),
                go.Scatter3d(
                    x=[-x_min * 0.9, -x_min * 1.5],
                    y=[-y_min * 0.9, -y_min * 1.5],
                    z=[-z_min * 0.9, -z_min * 1.5],
                    mode="lines+text",
                    line=dict(color="darkgreen", width=30, dash="longdash"),
                    name="Minimum equivariance complement",
                    showlegend=True,
                    # text=["", f"({x_min:.2f}, {y_min:.2f}, {z_min:.2f})"],
                    # textfont=dict(size=60, color="darkgreen"),
                ),
                go.Scatter3d(
                    x=[-1.5, 1.5],
                    y=[0, 0],
                    z=[0, 0],
                    mode="lines+text",
                    line=dict(color="black", width=10),
                    name="x-axis",
                    # showlegend=True,
                    text=["", "x"],
                    textfont=dict(size=60),
                ),
                go.Scatter3d(
                    x=[0, 0],
                    y=[-1.5, 1.5],
                    z=[0, 0],
                    mode="lines+text",
                    line=dict(color="black", width=10),
                    name="y-axis",
                    # showlegend=True,
                    text=["", "y"],
                    textfont=dict(size=60),
                ),
                go.Scatter3d(
                    x=[0, 0],
                    y=[0, 0],
                    z=[-1.5, 1.5],
                    mode="lines+text",
                    line=dict(color="black", width=10),
                    name="z-axis",
                    # showlegend=True,
                    text=["", "z"],
                    textfont=dict(size=60),
                ),
            ]
            frames.append(
                go.Frame(
                    data=data,
                    name=f"{theta/pi:.02f} \u03C0",  # pi
                )
            )
        # To show surface at figure initialization
        fig = go.Figure(layout=_layout, frames=frames)
        f_theta = np.ones_like(f[: n**2].reshape(n, n)) * f_identity[j]
        fig.add_trace(
            go.Surface(
                x=x.reshape(n, n),
                y=y.reshape(n, n),
                z=z.reshape(n, n),
                surfacecolor=f_theta,
                colorscale=_cmap_bwr,
                cmin=f_min - 1e-3,
                cmax=f_max,
                opacity=1,
                name=f"Equivariance",
                showlegend=True,
            )
        )

        fig.add_trace(
            go.Scatter3d(
                y=[-0.1, 0.1],
                x=[-0.1, 0.1],
                z=[-0.1, 0.1],
                mode="lines+text",
                line=dict(color="purple", width=30),
                name="Maximum equivariance",
                showlegend=True,
                textfont=dict(size=60, color="purple"),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[-0.1, 0.1],
                y=[-0.1, 0.1],
                z=[-0.1, 0.1],
                mode="lines+text",
                line=dict(color="darkgreen", width=30),
                name="Minimum equivariance",
                showlegend=True,
                textfont=dict(size=60, color="darkgreen"),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                y=[-0.1, 0.1],
                x=[-0.1, 0.1],
                z=[-0.1, 0.1],
                mode="lines",
                line=dict(color="purple", width=30, dash="longdash"),
                name="Maximum equivariance complement",
                showlegend=True,
                textfont=dict(size=60),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                y=[-0.1, 0.1],
                x=[-0.1, 0.1],
                z=[-0.1, 0.1],
                mode="lines",
                line=dict(color="darkgreen", width=30, dash="longdash"),
                name="Minimum equivariance complement",
                showlegend=True,
                textfont=dict(size=60),
            )
        )

        fig.add_trace(
            go.Scatter3d(
                x=[-1.5, 1.5],
                y=[0, 0],
                z=[0, 0],
                mode="lines+text",
                line=dict(color="black", width=10),
                name="x-axis",
                # showlegend=True,
                text=["", "x"],
                textfont=dict(size=60),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[0, 0],
                y=[-1.5, 1.5],
                z=[0, 0],
                mode="lines+text",
                line=dict(color="black", width=10),
                name="y-axis",
                # showlegend=True,
                text=["", "y"],
                textfont=dict(size=60),
            ),
        )
        fig.add_trace(
            go.Scatter3d(
                x=[0, 0],
                y=[0, 0],
                z=[-1.5, 1.5],
                mode="lines+text",
                line=dict(color="black", width=10),
                name="z-axis",
                # showlegend=True,
                text=["", "z"],
                textfont=dict(size=60),
            ),
        )
        sliders = [
            {
                "pad": {"b": 10, "t": 60},
                "len": 1.5,
                "x": 0.1,
                "y": 0,
                "steps": [
                    {
                        "args": [
                            [f.name],
                            {
                                "frame": {"duration": 0},
                                "mode": "immediate",
                                "fromcurrent": True,
                                "transition": {"duration": 0, "easing": "linear"},
                            },
                        ],
                        "label": str(f.name),
                        "method": "animate",
                    }
                    for f in fig.frames
                ],
            }
        ]

        fig.update_layout(
            sliders=sliders,
            legend=dict(
                yanchor="top", y=1.59, xanchor="left", x=0.01, title_text=label
            ),
        )
        figs.append(fig)
    return figs


def log_learned_equivariance(irrepmaps, epoch, config, sphere=False):
    layer_ids = set()
    layer_ids = set([irrepmap.layer_id for irrepmap in irrepmaps])
    if list(layer_ids) == []:
        return

    layer_offset = min(layer_ids)
    n = 100
    for irrepmap in irrepmaps:
        layer_id = irrepmap.layer_id
        (prob_fn, g_elements, data) = irrepmap.get_distribution(n=n, sphere=sphere)
        if data is not None and sphere:
            figs = plot_signal(data)
            for i, fig in enumerate(figs):
                try:
                    os.makedirs("temp/", exist_ok=True)
                except FileNotFoundError:
                    pass
                except FileExistsError:
                    pass
                reflection = " reflection" if i else ""
                table = wandb.Table(columns=["test plots"])
                path_to_plotly = f"temp/{layer_id}{i}.html"
                fig.write_html(path_to_plotly, auto_play=False)
                table.add_data(wandb.Html(path_to_plotly))
                wandb.log(
                    {
                        f"Learned degree of equivariance layer {layer_id - layer_offset} 3-Sphere{reflection} plot": table
                    },
                    step=epoch,
                )

                # reflection = " reflection" if i else ""
                # wandb.log(
                #     {
                #         f"Learned degree of equivariance layer {layer_id - layer_offset} 3-Sphere{reflection}": fig
                #     },
                #     step=epoch,
                # )
        plt.title(f"Degree of equivariance layer {layer_id - layer_offset}")
        plt.ylabel("likelihood of h")
        plt.xlabel("groupelement g")
        for angle_id in range(prob_fn.shape[0]):
            angle_name = f" angle: {angle_id}" if prob_fn.shape[0] > 1 else ""
            data = [
                [g_element, prob, layer_id, config.run_name, angle_id]
                for (g_element, prob) in zip(g_elements[angle_id], prob_fn[angle_id])
            ]

            table = wandb.Table(
                data=data,
                columns=[
                    "transformation element",
                    "equivariance degree",
                    "layer_id",
                    "run_name",
                    "angle_id",
                ],
            )
            wandb.log(
                {
                    f"Learned Degree of equivariance layer {layer_id - layer_offset}{angle_name}": wandb.plot.line(
                        table,
                        "transformation element",
                        "equivariance degree",
                        title=f"Degree of equivariance layer {layer_id - layer_offset}{angle_name}",
                    )
                },
                step=epoch,
            )
            plt.plot(g_elements[angle_id], prob_fn[angle_id], label=angle_name)

        if prob_fn.shape[0] > 1:
            plt.legend()

        plt.ylim([0, 1.5])

        wandb.log(
            {
                f"gradual Degree of equivariance layer {layer_id - layer_offset}": wandb.Image(
                    plt
                )
            },
            step=epoch,
        )
        plt.close()
