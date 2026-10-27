"""ModelNet classification with steerable point convolutions and an optionally
learnable degree of equivariance (escnn2.pointconv, networks/networks_point.py).

    cd experiments
    python modelnet_points.py -m disabled --dataset modelnet10 -g SO3 --learn_eq
    python modelnet_points.py -m disabled --dataset modelnet10 -g SO3               # fixed SO(3)
    python modelnet_points.py -m disabled -g SO3 --learn_eq --rot_train z --rot_test so3

Data: PyTorch Geometric's ``ModelNet`` (meshes, downloaded and processed once into
``--data_root``); every epoch samples ``--npoints`` points with normals from each
mesh, after normalising it to the unit sphere. ``--rot_train`` / ``--rot_test`` rotate
the clouds (none, about the z axis, or uniformly in SO(3)).

Conventions as in medical_mnist2d.py: wandb (``-m disabled`` for local runs), the
KL / alignment regularisers from experiments/util.py, ``--amp`` (bf16 by default:
README section 8 found it reproduces fp32's learnt likelihoods), ``--save_stats``.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import wandb
from scipy.spatial.transform import Rotation

sys.path.append("..")
import torch_geometric.transforms as T  # noqa: E402
from torch_geometric.datasets import ModelNet  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from networks.networks_point import SteerablePointNet  # noqa: E402
from util import (  # noqa: E402
    layer_breaking_fractions,
    get_irrepsmaps,
    get_kl_loss,
    get_shift_loss,
    get_class_function_loss,
    make_optimizer,
    drop_eq_grads,
    log_learned_equivariance,
    save_run_stats,
    set_seed,
    configure_likelihood,
    init_axis_from_data,
    head_norm_of,
    get_calibration_loss,
    get_nesting_loss,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RandomRotation:
    """Rotate ``pos`` and ``normal`` by a random rotation: about z, or uniform in SO(3)."""

    def __init__(self, mode: str):
        assert mode in ("none", "z", "so3")
        self.mode = mode

    def __call__(self, data):
        if self.mode == "none":
            return data
        if self.mode == "z":
            R = Rotation.from_euler("z", np.random.uniform(0, 2 * np.pi)).as_matrix()
        else:
            R = Rotation.random().as_matrix()
        R = torch.as_tensor(R, dtype=data.pos.dtype)
        data.pos = data.pos @ R.T
        data.normal = data.normal @ R.T
        return data


def make_loaders(config):
    name = "10" if config.dataset == "modelnet10" else "40"
    root = os.path.join(config.data_root, f"ModelNet{name}")

    def transform(rot):
        return T.Compose([T.NormalizeScale(), T.SamplePoints(config.npoints, include_normals=True),
                          RandomRotation(rot)])

    train = ModelNet(root, name=name, train=True, transform=transform(config.rot_train))
    kw = dict(num_workers=config.nr_workers, persistent_workers=config.nr_workers > 0)
    # Always evaluate on aligned clouds too: comparing it with the rotated test set
    # shows whether a model is invariant or exploits ModelNet's canonical alignment.
    tests = {}
    for rot in dict.fromkeys(["none"] + config.rot_test.split(",")):
        tests[rot] = DataLoader(ModelNet(root, name=name, train=False, transform=transform(rot)),
                                batch_size=config.batch_size, shuffle=False, **kw)
    return (DataLoader(train, batch_size=config.batch_size, shuffle=True, drop_last=True, **kw),
            tests, train.num_classes)


def build_model(config, n_classes):
    return SteerablePointNet(
        group=config.group,
        n_classes=n_classes,
        channels=config.channels,
        max_freq=config.max_freq,
        learn_eq=config.learn_eq,
        one_eq=config.one_eq,
        L_in=config.L_in,
        L_out=config.L_out,
        normalise_basis=config.normalization,
        iteration=config.iteration,
        activation=config.activation,
        head_norm=head_norm_of(config),
        layer=getattr(config, "arch", "conv"),
        heads=getattr(config, "heads", 4),
        blocks=getattr(config, "blocks", 1),
        attention=getattr(config, "attention", "mlp"),
    ).to(DEVICE)


def forward(model, data):
    data = data.to(DEVICE, non_blocking=True)
    return model(data.pos, data.normal, data.batch, n_clouds=data.num_graphs), data.y


def evaluate(model, loader, amp_dtype):
    model.eval()
    correct = total = 0
    loss = 0.0
    with torch.no_grad(), torch.autocast(DEVICE, dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
        for data in loader:
            logits, y = forward(model, data)
            loss += torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
            correct += (logits.argmax(-1) == y).sum().item()
            total += y.numel()
    model.train()
    return loss / total, correct / total


def train(config):
    set_seed(config.iteration)
    train_loader, test_loaders, n_classes = make_loaders(config)
    axis_stats = init_axis_from_data(config, train_loader)
    model = build_model(config, n_classes)
    print(f"Nr of model params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    irrepmaps = get_irrepsmaps(model)

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[config.amp]
    scaler = torch.amp.grad_scaler.GradScaler("cuda", enabled=config.amp == "fp16")
    optimizer = make_optimizer(model, irrepmaps, config.lr, config.eq_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    stats = dict(amp=config.amp, epochs=[], iter_ms=[], data_wait_ms=[], **axis_stats)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best_acc = 0.0
    calib_rng = np.random.default_rng(config.iteration)
    nest_rng = np.random.default_rng(config.iteration + 1)
    for epoch in range(config.epochs):
        model.train()
        start = time.time()
        run_loss = run_acc = run_kl = run_klu = run_shift = run_nest = 0.0
        i = 0  # also used after the loop
        t_prev = time.perf_counter()
        for i, data in enumerate(train_loader):
            t_batch = time.perf_counter()
            stats["data_wait_ms"].append((t_batch - t_prev) * 1e3)
            with torch.autocast(DEVICE, dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
                logits, y = forward(model, data)
                loss = torch.nn.functional.cross_entropy(logits.float(), y)
                kl_loss, kl_uniform = get_kl_loss(irrepmaps)
                shift_loss = get_shift_loss(irrepmaps)
                total = (loss + config.alignment_loss * shift_loss
                         + config.kl_div * kl_loss + config.kl_uniform * kl_uniform)
                if config.class_fn:
                    total = total + config.class_fn * get_class_function_loss(irrepmaps)
                if getattr(config, "calib", 0) and epoch >= config.eq_warmup:
                    calib, _, _ = get_calibration_loss(model, data, irrepmaps, config.group,
                                                       lambda m, d: forward(m, d)[0], config.calib_k, calib_rng)
                    total = total + config.calib * calib
                if getattr(config, "nest", 0) and epoch >= config.eq_warmup:
                    nest = get_nesting_loss(irrepmaps, config.group, config.nest_k, nest_rng)
                    total = total + config.nest * nest
                    run_nest += float(nest)
            scaler.scale(total).backward()
            if epoch < config.eq_warmup:
                drop_eq_grads(irrepmaps)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            run_loss += loss.item()
            run_acc += (logits.argmax(-1) == y).float().mean().item()
            run_kl += float(kl_loss)
            run_klu += float(kl_uniform)
            run_shift += float(shift_loss)
            t_prev = time.perf_counter()
            stats["iter_ms"].append((t_prev - t_batch) * 1e3)
        scheduler.step()
        n = i + 1
        train_s = time.time() - start

        results = {rot: evaluate(model, loader, amp_dtype) for rot, loader in test_loaders.items()}
        test_loss, test_acc = results[config.rot_test.split(",")[-1]]
        best_acc = max(best_acc, test_acc)
        stats["epochs"].append(dict(train_s=train_s, iters=n, train_loss=run_loss / n, train_acc=run_acc / n,
                                    test_loss=test_loss, test_acc=test_acc, nest=run_nest / n,
                                    **{f"test_acc_{rot}": acc for rot, (_, acc) in results.items()}))
        print(f"Epoch {epoch}: train loss {run_loss / n:.4f} acc {run_acc / n:.4f} | test acc "
              + ", ".join(f"{rot} {acc:.4f}" for rot, (_, acc) in results.items()) + f" | {train_s:.1f}s")
        log = {"Train Loss": run_loss / n, "Train Accuracy": run_acc / n, "Test Loss": test_loss,
               "Test Accuracy": test_acc, "max Test Accuracy": best_acc,
               "Running KL-Divergence": run_kl / n, "Running KL-Divergence_uniform": run_klu / n,
               "Running Shift loss": run_shift / n}
        log.update({f"Test Accuracy ({rot})": acc for rot, (_, acc) in results.items()})
        wandb.log(log, step=epoch + 1)
        if irrepmaps and (epoch % 10 == 0 or epoch + 1 == config.epochs):
            log_learned_equivariance(irrepmaps, epoch + 1, config, sphere=False)

    if config.save_stats:
        save_run_stats(config.save_stats, stats, irrepmaps, max_test_acc=best_acc,
                       breaking_fraction=layer_breaking_fractions(model))
    if config.save_model:
        torch.save({"state_dict": model.state_dict(), "config": dict(config.items())}, config.save_model)
    return best_acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--mode_wandb", default="online", help="wandb mode: online, offline, disabled")
    p.add_argument("-p", "--project", default="modelnet_points")
    p.add_argument("-g", "--group", default="SO3", choices=["SO3", "O3", "SO2z", "trivial"],
                   help="SO2z: rotations about the z axis only (fixed-equivariance reference)")
    p.add_argument("--learn_eq", action="store_true", help="learn the degree of equivariance")
    p.add_argument("--one_eq", action="store_true", help="one likelihood shared by all layers")
    p.add_argument("--no_norm", action="store_false", dest="normalization",
                   help="do not normalise the learnable bases")
    p.add_argument("-L", "--L_in", type=int, default=2)
    p.add_argument("-L_out", "--L_out", type=int, default=2,
                   help="bandlimit of the normalised likelihood; 4 is recommended (at 2 peaked likelihoods are not "
                        "densities; benchmarks/README.md section 12). Default 2 for reproducibility")
    p.add_argument("-kl", "--kl_div", type=float, default=1.0)
    p.add_argument("-kl_U", "--kl_uniform", type=float, default=1.0)
    p.add_argument("-align", "--alignment_loss", type=float, default=5.0)
    p.add_argument("-c", "--channels", type=int, default=4)
    p.add_argument("--max_freq", type=int, default=2)
    p.add_argument("--activation", default="gated", choices=["gated", "fourier"],
                   help="gated: exactly equivariant; fourier: FourierELU, only approximately")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--nr_workers", type=int, default=8)
    p.add_argument("-i", "--iterations", type=int, nargs="*", default=[0])
    p.add_argument("--dataset", default="modelnet10", choices=["modelnet10", "modelnet40"])
    p.add_argument("--data_root", default="../data/modelnet")
    p.add_argument("--npoints", type=int, default=1024)
    p.add_argument("--rot_train", default="none", choices=["none", "z", "so3"])
    p.add_argument("--rot_test", default="so3", help="test rotation(s): none, z, so3 or a comma-separated list (e.g. z,so3); the aligned test set is always evaluated too, and the last listed rotation is the headline test metric")
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    p.add_argument("--legacy_kl", action="store_true",
                   help="use the original KL estimator for every group (reproduces runs made before the fix; biased for SO(3)/O(3): see benchmarks/README.md section 11). Default: fine-grid quadrature for SO(3)/O(3), original estimator (exact there) for 2D and finite groups")
    p.add_argument("--save_stats", default=None,
                   help="write timings, peak memory and the learnt likelihoods to this file")
    p.add_argument("--save_model", default=None, help="write the final state_dict and config to this file")
    p.add_argument("--no_head_bn", action="store_true", help="same as --head_norm none: no batch norm in the classification head")
    p.add_argument("--head_norm", default=None, choices=["bn", "bn_noaffine", "none", "spectral"],
                   help="normalisation of the head (default bn; see networks_point.SteerablePointNet); controls how far "
                        "the head can amplify a small leak of non-equivariance (benchmarks/README.md section 16)")
    p.add_argument("--eq_subgroup", default=None,
                   help="constrain the learnt likelihoods to be invariant under a subgroup, so the layers can break "
                        "the symmetry only down to it: a name from util.EQ_SUBGROUPS (O3: so2, so2xc2, cone, dih, cyl, "
                        "d2h, so3) or an escnn subgroup id (benchmarks/README.md section 16)")
    p.add_argument("--eq_axis", default="z", choices=["z", "learn", "shared"],
                   help="with --eq_subgroup: the subgroup's axis is z, or learnt (initialised at random): per layer "
                        "(learn) or one axis for the whole network (shared)")
    p.add_argument("--arch", default="conv", choices=["conv", "attention", "equiformer"],
                   help="encoder layers: steerable convolutions, or steerable local attention (escnn2.pointconv."
                        "R3PointAttention; query, key and value share the layer's likelihood)")
    p.add_argument("--heads", type=int, default=4, help="attention heads for --arch attention / equiformer")
    p.add_argument("--blocks", type=int, default=1, help="Equiformer blocks per encoder level (--arch equiformer)")
    p.add_argument("--attention", default="mlp", choices=["mlp", "dot"], help="attention of the Equiformer blocks")
    p.add_argument("--eq_axis_init", default="random", choices=["random", "data"],
                   help="with --eq_axis learn/shared: initialise the learnt axis at random or at the training data's "
                        "distinguished principal axis (util.data_axis; benchmarks/README.md section 20)")
    p.add_argument("--eq_subgroup_layers", type=int, default=None,
                   help="with --eq_subgroup: constrain only the first N layers (layer index layer_id %% 100 %% 10), "
                        "for symmetries the task has only locally; default every layer (benchmarks/README.md section 20)")
    p.add_argument("--calib", type=float, default=0.0,
                   help="weight of the self-calibration loss: the likelihoods' degree of equivariance of the network "
                        "is pulled towards the one measured on the batch (util.get_calibration_loss; classification "
                        "only; benchmarks/README.md section 16)")
    p.add_argument("--calib_k", type=int, default=2, help="random group elements per step for --calib")
    p.add_argument("--nest", type=float, default=0.0,
                   help="weight of the nesting loss: penalises a layer for being more equivariant to an element than "
                        "the previous layer (util.get_nesting_loss; SO3/O3; benchmarks/README.md section 17)")
    p.add_argument("--nest_k", type=int, default=4, help="random group elements per step for --nest")
    p.add_argument("--pd", action="store_true",
                   help="parametrise the learnt likelihoods as positive-definite functions: mode exactly at the identity "
                        "(the gauge the alignment loss fixes) and a high value at h only if the layer is nearly "
                        "h-equivariant (escnn2.kernels.irreps_mapping.POSITIVE_DEFINITE; benchmarks/README.md section 18)")
    p.add_argument("--tied_breaking", type=float, default=None, metavar="ALPHA",
                   help="tie the size of each learnt layer's symmetry breaking to its equivariant part (breaking = ALPHA "
                        "||K_0|| x a lambda-weighted direction), so the likelihood is the only gate on it "
                        "(escnn2.tied_breaking; benchmarks/README.md section 24)")
    p.add_argument("--likelihood", default="grid", choices=["grid", "quadrature", "smoothed", "square", "sos"],
                   help="normalisation of the learnt likelihoods (SO(3)/O(3)); see escnn2.kernels.irreps_mapping.LIKELIHOOD "
                        "and benchmarks/README.md section 13")
    p.add_argument("--eq_wd", type=float, default=0.0,
                   help="decoupled weight decay on the likelihoods' Fourier coefficients (shrinks them towards uniform; "
                        "not recommended by default, see benchmarks/README.md section 12)")
    p.add_argument("--eq_warmup", type=int, default=0,
                   help="keep the likelihoods fixed (uniform at init) for this many epochs; about 10-20%% of the "
                        "epochs is recommended (benchmarks/README.md section 12)")
    p.add_argument("--class_fn", type=float, default=0.0,
                   help="weight of the penalty on the likelihoods' non-class-function part (conjugation-variant); "
                        "experimental, was unstable in tests")
    args = p.parse_args()
    assert all(r in ("none", "z", "so3") for r in args.rot_test.split(",")), args.rot_test
    configure_likelihood(vars(args))

    for iteration in args.iterations:
        config = dict(vars(args), iteration=iteration)
        config["run_name"] = (f"{'Learnable ' if args.learn_eq else ''}{args.group} PointNet "
                              f"on {args.dataset} (rot {args.rot_train}/{args.rot_test})")
        with wandb.init(project=args.project, config=config, mode=args.mode_wandb, name=config["run_name"]):
            train(wandb.config)


if __name__ == "__main__":
    main()
