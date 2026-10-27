"""Point-cloud tasks with a known (or expected) symmetry structure, for checking the
learnt degree of equivariance of steerable point convolutions (escnn2.pointconv,
networks/networks_point.py).

    cd experiments
    python point_tasks.py -m disabled --task synthetic_chiral -g O3 --learn_eq
    python point_tasks.py -m disabled --task qm9 -g O3                       # fixed O(3)
    python point_tasks.py -m disabled --task shapenet -g O3 --learn_eq

Tasks:

``synthetic_orient`` / ``synthetic_chiral`` (data/synthetic_points.py) -- ground truth.
    *orient*: rods along x, y or z made of isotropic blobs; locally symmetric, the label
    is the global orientation (a fully O(3)-invariant model is at chance, 1/3).
    *chiral*: randomly oriented left- or right-handed helices; rotation invariant at
    every scale, every reflection flips the label (O(3)-invariant: chance, 1/2; SO(3)
    suffices).
``shapenet`` -- ShapeNetPart part segmentation (PyTorch Geometric ``ShapeNet``, 16
    categories, 50 parts, points with normals; the category is given, as is standard).
    Metric: instance mean IoU over the parts of each shape's category. The shapes are
    aligned, so a learnt break of equivariance can exploit gravity / the canonical pose.
``qm9`` -- regression of the HOMO-LUMO gap (eV) of QM9 molecules from atom types and
    positions: a physically invariant target, so the expectation is that the learnt
    likelihoods stay (close to) uniform. Metric: mean absolute error in meV. Standard
    split: 110k / 10k / rest (seeded permutation).

``--rot_train`` / ``--rot_test`` rotate the clouds (none, about z, uniform in SO(3)); the
test set is always evaluated unrotated too. Conventions as in modelnet_points.py.
"""

import argparse
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import wandb
from scipy.spatial.transform import Rotation

sys.path.append("..")
import torch_geometric.transforms as T  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from networks.networks_point import SteerablePointNet, SteerablePointSegNet  # noqa: E402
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
QM9_TARGET = 4                  # HOMO-LUMO gap, eV
QM9_ATOMS = (1, 6, 7, 8, 9)     # H, C, N, O, F
SHAPENET_CATEGORIES = 16


class RandomRotation:
    """Rotate ``pos`` (and ``normal`` or the ShapeNet normals in ``x``, if present)."""

    def __init__(self, mode: str, normal_attr: Optional[str] = None):
        assert mode in ("none", "z", "so3")
        self.mode, self.normal_attr = mode, normal_attr

    def __call__(self, data):
        if self.mode == "none":
            return data
        if self.mode == "z":
            R = Rotation.from_euler("z", np.random.uniform(0, 2 * np.pi)).as_matrix()
        else:
            R = Rotation.random().as_matrix()
        R = torch.as_tensor(R, dtype=data.pos.dtype)
        data.pos = data.pos @ R.T
        if self.normal_attr is not None:
            setattr(data, self.normal_attr, getattr(data, self.normal_attr) @ R.T)
        return data


class QM9Features:
    """One-hot atom types as ``scalars``, the standardised target as ``y``."""

    def __init__(self, mean: float, std: float):
        self.mean, self.std = mean, std
        self.table = torch.full((10,), -1, dtype=torch.long)
        self.table[list(QM9_ATOMS)] = torch.arange(len(QM9_ATOMS))

    def __call__(self, data):
        data.scalars = torch.nn.functional.one_hot(self.table[data.z], len(QM9_ATOMS)).float()
        data.y = (data.y[:, QM9_TARGET] - self.mean) / self.std
        return data


def make_data(config):
    """``(train loader, {rot: test loader}, n_outputs, extra)``."""
    kw = dict(num_workers=config.nr_workers, persistent_workers=config.nr_workers > 0)
    bs = config.batch_size
    extra: Dict = {}
    tests = {}
    rots = list(dict.fromkeys(["none"] + config.rot_test.split(",")))
    if config.task.startswith("synthetic"):
        from data.synthetic_points import SyntheticPoints
        variant = config.task[len("synthetic_"):]

        class _Rot(torch.utils.data.Dataset):
            def __init__(self, ds, rot):
                self.ds, self.rot = ds, RandomRotation(rot)

            def __len__(self):
                return len(self.ds)

            def __getitem__(self, i):
                return self.rot(self.ds[i])

        train = _Rot(SyntheticPoints(variant, config.n_train, config.npoints, seed=1000 + config.iteration),
                     config.rot_train)
        test = SyntheticPoints(variant, config.n_test, config.npoints, seed=999)
        for rot in rots:
            tests[rot] = DataLoader(_Rot(test, rot), batch_size=bs, shuffle=False, **kw)
        n_out = SyntheticPoints.num_classes_of[variant]
    elif config.task == "shapenet":
        from torch_geometric.datasets import ShapeNet
        root = os.path.join(config.data_root, "shapenet")

        def tf(rot, train):
            pre = [T.FixedPoints(config.npoints, replace=False, allow_duplicates=True)] if train else []
            return T.Compose(pre + [T.NormalizeScale(), RandomRotation(rot, "x")])

        train = ShapeNet(root, include_normals=True, split="trainval", transform=tf(config.rot_train, True))
        for rot in rots:
            tests[rot] = DataLoader(ShapeNet(root, include_normals=True, split="test", transform=tf(rot, False)),
                                    batch_size=bs, shuffle=False, **kw)
        n_out = train.num_classes
        extra["seg_classes"] = train.seg_classes
    elif config.task == "qm9":
        from torch_geometric.datasets import QM9
        full = QM9(os.path.join(config.data_root, "qm9"))
        perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(0))
        i_train, i_val, i_test = perm[:110_000], perm[110_000:120_000], perm[120_000:]
        ys = full._data.y[i_train, QM9_TARGET]
        mean, std = float(ys.mean()), float(ys.std())
        extra["y_std"] = std

        def subset(idx, rot):
            ds = QM9(os.path.join(config.data_root, "qm9"),
                     transform=T.Compose([QM9Features(mean, std), RandomRotation(rot)]))
            return ds[idx]

        train = subset(i_train, config.rot_train)
        tests = {rot: DataLoader(subset(i_test, rot), batch_size=bs, shuffle=False, **kw) for rot in rots}
        extra["val"] = DataLoader(subset(i_val, "none"), batch_size=bs, shuffle=False, **kw)
        n_out = 1
    else:
        raise ValueError(config.task)
    train_loader = DataLoader(train, batch_size=bs, shuffle=True, drop_last=True, **kw)
    return train_loader, tests, n_out, extra


def build_model(config, n_out):
    common = dict(group=config.group, channels=config.channels, max_freq=config.max_freq,
                  learn_eq=config.learn_eq, one_eq=config.one_eq, L_in=config.L_in, L_out=config.L_out,
                  normalise_basis=config.normalization, iteration=config.iteration,
                  activation=config.activation, layer=getattr(config, "arch", "conv"),
                  heads=getattr(config, "heads", 4), blocks=getattr(config, "blocks", 1),
                  attention=getattr(config, "attention", "mlp"))
    head = dict(head_norm=head_norm_of(config))
    if config.task == "shapenet":
        return SteerablePointSegNet(n_parts=n_out, n_categories=SHAPENET_CATEGORIES, **common).to(DEVICE)
    if config.task == "qm9":
        return SteerablePointNet(n_classes=1, levels=((1.0, 2.0), (1.0, 3.0), (1.0, 4.0)), final_radius=5.0,
                                 use_normals=False, in_scalars=len(QM9_ATOMS), pool="mean",
                                 **head, **common).to(DEVICE)
    return SteerablePointNet(n_classes=n_out, use_normals=False, **head, **common).to(DEVICE)


def forward(model, data, task):
    data = data.to(DEVICE, non_blocking=True)
    if task == "shapenet":
        return model(data.pos, data.x, data.batch, category=data.category), data.y
    if task == "qm9":
        return model(data.pos, None, data.batch, n_clouds=data.num_graphs, scalars=data.scalars).squeeze(-1), data.y
    return model(data.pos, None, data.batch, n_clouds=data.num_graphs), data.y


def task_loss(out, y, task):
    if task == "qm9":
        return torch.nn.functional.l1_loss(out.float(), y)
    return torch.nn.functional.cross_entropy(out.float(), y)


def shape_ious(pred, y, batch, category, seg_classes):
    """Per-shape mean IoU over the parts of its category (a part absent from both the
    prediction and the ground truth counts as IoU 1, the usual convention)."""
    names = list(seg_classes)
    ious = []
    for b in range(int(batch.max()) + 1):
        m = batch == b
        parts = seg_classes[names[int(category[b])]]
        # restrict the prediction to the category's parts, as is standard
        logits = pred[m][:, parts]
        p = torch.as_tensor(parts, device=pred.device)[logits.argmax(-1)]
        t = y[m]
        iou = []
        for part in parts:
            inter = ((p == part) & (t == part)).sum().item()
            union = ((p == part) | (t == part)).sum().item()
            iou.append(1.0 if union == 0 else inter / union)
        ious.append(float(np.mean(iou)))
    return ious


def evaluate(model, loader, config, amp_dtype, extra):
    """``(loss, metric)``: accuracy, instance mIoU or MAE in meV."""
    model.eval()
    loss = 0.0
    n = 0
    metric = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
        for data in loader:
            out, y = forward(model, data, config.task)
            if config.task == "qm9":
                err = (out.float() - y).abs() * extra["y_std"] * 1000
                metric.extend(err.tolist())
                loss += float(err.sum()) / (extra["y_std"] * 1000)
                n += y.numel()
            elif config.task == "shapenet":
                loss += torch.nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
                n += y.numel()
                metric.extend(shape_ious(out.float(), y, data.batch, data.category, extra["seg_classes"]))
            else:
                loss += torch.nn.functional.cross_entropy(out.float(), y, reduction="sum").item()
                n += y.numel()
                metric.extend((out.argmax(-1) == y).float().tolist())
    model.train()
    return loss / n, float(np.mean(metric))


def train(config):
    set_seed(config.iteration)
    train_loader, test_loaders, n_out, extra = make_data(config)
    axis_stats = init_axis_from_data(config, train_loader)
    model = build_model(config, n_out)
    print(f"Nr of model params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    irrepmaps = get_irrepsmaps(model)
    lower_better = config.task == "qm9"
    metric_name = {"qm9": "MAE (meV)", "shapenet": "instance mIoU"}.get(config.task, "accuracy")

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[config.amp]
    scaler = torch.amp.grad_scaler.GradScaler("cuda", enabled=config.amp == "fp16")
    optimizer = make_optimizer(model, irrepmaps, config.lr, config.eq_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    stats = dict(amp=config.amp, task=config.task, metric=metric_name, epochs=[], iter_ms=[], **axis_stats)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best = float("inf") if lower_better else -float("inf")
    best_val = float("inf")
    test_at_best_val = None
    calib_rng = np.random.default_rng(config.iteration)
    nest_rng = np.random.default_rng(config.iteration + 1)
    for epoch in range(config.epochs):
        model.train()
        start = time.time()
        run_loss = run_kl = run_klu = run_shift = run_nest = 0.0
        i = 0
        for i, data in enumerate(train_loader):
            t0 = time.perf_counter()
            with torch.autocast(DEVICE, dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
                out, y = forward(model, data, config.task)
                loss = task_loss(out, y, config.task)
                kl_loss, kl_uniform = get_kl_loss(irrepmaps)
                shift_loss = get_shift_loss(irrepmaps)
                total = (loss + config.alignment_loss * shift_loss
                         + config.kl_div * kl_loss + config.kl_uniform * kl_uniform)
                if config.class_fn:
                    total = total + config.class_fn * get_class_function_loss(irrepmaps)
                if config.calib and epoch >= config.eq_warmup:
                    assert config.task.startswith("synthetic"), "--calib: classification tasks only"
                    calib, _, _ = get_calibration_loss(model, data, irrepmaps, config.group,
                                                       lambda m, d: forward(m, d, config.task)[0], config.calib_k,
                                                       calib_rng)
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
            run_kl += float(kl_loss)
            run_klu += float(kl_uniform)
            run_shift += float(shift_loss)
            stats["iter_ms"].append((time.perf_counter() - t0) * 1e3)
            if config.max_steps and i + 1 >= config.max_steps:
                break
        scheduler.step()
        n = i + 1
        train_s = time.time() - start

        results = {rot: evaluate(model, loader, config, amp_dtype, extra) for rot, loader in test_loaders.items()}
        test_loss, test_metric = results[config.rot_test.split(",")[-1]]
        best = min(best, test_metric) if lower_better else max(best, test_metric)
        ep = dict(train_s=train_s, iters=n, train_loss=run_loss / n, nest=run_nest / n, test_loss=test_loss,
                  test_metric=test_metric,
                  **{f"test_metric_{rot}": m for rot, (_, m) in results.items()})
        msg = ""
        if "val" in extra:
            _, val = evaluate(model, extra["val"], config, amp_dtype, extra)
            ep["val_metric"] = val
            if val < best_val:
                best_val, test_at_best_val = val, test_metric
            msg = f" | val {val:.2f}"
        stats["epochs"].append(ep)
        print(f"Epoch {epoch}: train loss {run_loss / n:.4f}{msg} | test {metric_name} "
              + ", ".join(f"{rot} {m:.4f}" for rot, (_, m) in results.items()) + f" | {train_s:.1f}s", flush=True)
        log = {"Train Loss": run_loss / n, "Test Loss": test_loss, f"Test {metric_name}": test_metric,
               f"best Test {metric_name}": best, "Running KL-Divergence": run_kl / n,
               "Running KL-Divergence_uniform": run_klu / n, "Running Shift loss": run_shift / n}
        log.update({f"Test {metric_name} ({rot})": m for rot, (_, m) in results.items()})
        wandb.log(log, step=epoch + 1)
        if irrepmaps and (epoch % 10 == 0 or epoch + 1 == config.epochs):
            log_learned_equivariance(irrepmaps, epoch + 1, config, sphere=False)

    if config.save_stats:
        summary = dict(best_test_metric=best)
        if test_at_best_val is not None:
            summary.update(best_val_metric=best_val, test_at_best_val=test_at_best_val)
        save_run_stats(config.save_stats, stats, irrepmaps, breaking_fraction=layer_breaking_fractions(model), **summary)
    if config.save_model:
        torch.save({"state_dict": model.state_dict(), "config": dict(config.items())}, config.save_model)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--mode_wandb", default="online", help="wandb mode: online, offline, disabled")
    p.add_argument("-p", "--project", default="point_tasks")
    p.add_argument("--task", required=True, choices=["synthetic_orient", "synthetic_orient_nuisance", "synthetic_tilt", "synthetic_chiral", "shapenet", "qm9"])
    p.add_argument("-g", "--group", default="O3", choices=["SO3", "O3", "SO2z", "trivial"],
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
    p.add_argument("--max_steps", type=int, default=0, help="cap the steps per epoch (0: no cap)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--nr_workers", type=int, default=8)
    p.add_argument("-i", "--iterations", type=int, nargs="*", default=[0])
    p.add_argument("--data_root", default="/gpfs/work3/1/hpmlprjs/partial_escnn/datasets")
    p.add_argument("--npoints", type=int, default=1024, help="points per cloud (synthetic, ShapeNet training)")
    p.add_argument("--n_train", type=int, default=4000, help="synthetic training clouds")
    p.add_argument("--n_test", type=int, default=1000, help="synthetic test clouds")
    p.add_argument("--rot_train", default="none", choices=["none", "z", "so3"])
    p.add_argument("--rot_test", default=None,
                   help="test rotation(s): none, z, so3 or a comma-separated list (e.g. z,so3); the aligned test set is "
                        "always evaluated too, the last listed rotation is the headline metric. Default: none for the "
                        "synthetic tasks (their labels are not rotation invariant), so3 otherwise")
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    p.add_argument("--legacy_kl", action="store_true",
                   help="use the original KL estimator for every group (biased for SO(3)/O(3): see benchmarks/README.md section 11)")
    p.add_argument("--save_stats", default=None,
                   help="write timings, peak memory and the learnt likelihoods to this file")
    p.add_argument("--save_model", default=None, help="write the final state_dict and config to this file")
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
    p.add_argument("--no_head_bn", action="store_true", help="same as --head_norm none: no batch norm in the classification / regression head")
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
    args = p.parse_args()
    if args.rot_test is None:
        args.rot_test = "none" if args.task.startswith("synthetic") else "so3"
    assert all(r in ("none", "z", "so3") for r in args.rot_test.split(",")), args.rot_test
    configure_likelihood(vars(args))

    for iteration in args.iterations:
        config = dict(vars(args), iteration=iteration)
        config["run_name"] = (f"{'Learnable ' if args.learn_eq else ''}{args.group} on {args.task} "
                              f"(rot {args.rot_train}/{args.rot_test})")
        with wandb.init(project=args.project, config=config, mode=args.mode_wandb, name=config["run_name"]):
            train(wandb.config)


if __name__ == "__main__":
    main()
