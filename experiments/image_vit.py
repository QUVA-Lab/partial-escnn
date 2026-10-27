"""Train the patch-based steerable ViT (networks/networks_vit.py) on higher-resolution images.

    cd experiments
    python image_vit.py -m disabled --dataset imagenette -g O2 --learn_eq --likelihood square --pd -align 0 \\
        -L 2 -L_out 4 -kl 1 -kl_U 1 --nest 10 --eq_warmup 10 --epochs 100

Datasets (data/images.py; prepare them once in a staging job): ``imagenette`` (upright photographs:
orientation is informative) and ``galaxy10`` (galaxies: no preferred orientation). The whole dataset lives
on the GPU as uint8; augmentation runs there (``--aug``: none; ``crop``: pad 8 and random crop; ``crop_flip``:
plus horizontal flips; ``crop_d4``: plus a random element of D4, i.e. 90-degree rotations and mirrors;
``rrc_flip``: random resized crop, area 25-100% and aspect ratio 3/4-4/3, plus horizontal flips), with
optional mixup / cutmix (``--mixup A``, ``--cutmix A``: Beta(A, A) mixing; with both, one of the two per batch).
Evaluation on the test set and on the test set rotated by 90 degrees (``test_acc_rot90``: how much the
network relies on orientation). The reported test accuracy is the one at the best validation accuracy.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import wandb

sys.path.append("..")

from data.images import load  # noqa: E402
from networks.networks_vit import SteerableViT  # noqa: E402
from util import (configure_likelihood, drop_eq_grads, get_irrepsmaps, get_kl_loss, get_nesting_loss,  # noqa: E402
                  get_shift_loss, likelihood_params, save_run_stats, set_seed)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = {"imagenette": (0.485, 0.456, 0.406), "galaxy10": (0.17, 0.16, 0.15)}
STD = {"imagenette": (0.229, 0.224, 0.225), "galaxy10": (0.13, 0.12, 0.11)}


def random_resized_crop(x: torch.Tensor, gen: torch.Generator, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3),
                        flip: bool = True) -> torch.Tensor:
    """Per image: a crop of a random area fraction and aspect ratio at a random position, resized to the
    full size (bilinear), optionally mirrored left-right. ``x`` ``(B, 3, H, W)``; returns float."""
    B = x.shape[0]
    dev = x.device
    area = torch.empty(B, device=dev).uniform_(*scale, generator=gen)
    logr = torch.empty(B, device=dev).uniform_(float(np.log(ratio[0])), float(np.log(ratio[1])), generator=gen)
    w = (area * logr.exp()).sqrt().clamp(max=1.0)                                   # crop size, fraction of the side
    h = (area / logr.exp()).sqrt().clamp(max=1.0)
    cx = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - h)
    sx = w * (torch.where(torch.rand(B, device=dev, generator=gen) < 0.5, -1.0, 1.0) if flip else 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx, cx, h, cy
    grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    return torch.nn.functional.grid_sample(x.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def mix(x: torch.Tensor, y: torch.Tensor, mixup: float, cutmix: float, gen: torch.Generator):
    """Mixup or cutmix (one of the two per batch when both are on): returns the images, the partner
    labels and the weight of the original labels."""
    use = [m for m, a in (("mixup", mixup), ("cutmix", cutmix)) if a > 0]
    if not use:
        return x, y, 1.0
    kind = use[int(torch.randint(len(use), (1,), generator=gen, device=x.device))]
    alpha = mixup if kind == "mixup" else cutmix
    lam = float(np.random.default_rng(int(torch.randint(2**31, (1,), generator=gen, device=x.device))).beta(alpha, alpha))
    perm = torch.randperm(x.shape[0], generator=gen, device=x.device)
    if kind == "mixup":
        return lam * x + (1 - lam) * x[perm], y[perm], lam
    H, W = x.shape[2:]
    rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
    cy, cx = int(torch.randint(H, (1,), generator=gen, device=x.device)), int(torch.randint(W, (1,), generator=gen, device=x.device))
    y0, y1, x0, x1 = max(cy - rh // 2, 0), min(cy + rh // 2, H), max(cx - rw // 2, 0), min(cx + rw // 2, W)
    x = x.clone()
    x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
    return x, y[perm], 1 - (y1 - y0) * (x1 - x0) / (H * W)


def augment(x: torch.Tensor, mode: str, gen: torch.Generator) -> torch.Tensor:
    """``x`` uint8 ``(B, 3, H, W)`` on the GPU."""
    if mode == "none":
        return x
    if mode == "rrc_flip":
        return random_resized_crop(x, gen)
    B, _, H, W = x.shape
    pad = 8
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect" if x.is_floating_point() else "constant")
    dy, dx = torch.randint(0, 2 * pad + 1, (2, B), generator=gen, device=x.device)
    rows = (torch.arange(H, device=x.device)[None, :] + dy[:, None])                  # (B, H)
    cols = (torch.arange(W, device=x.device)[None, :] + dx[:, None])                  # (B, W)
    x = xp[torch.arange(B, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None],
           rows[:, None, :, None], cols[:, None, None, :]]
    if mode in ("crop_flip", "crop_d4"):
        flip = torch.rand(B, generator=gen, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if mode == "crop_d4":
        k = torch.randint(0, 4, (B,), generator=gen, device=x.device)
        x = torch.stack([torch.rot90(xi, int(ki), (1, 2)) for xi, ki in zip(x, k.tolist())])
    return x


def normalise(x: torch.Tensor, dataset: str) -> torch.Tensor:
    mean = torch.tensor(MEAN[dataset], device=x.device)[None, :, None, None]
    std = torch.tensor(STD[dataset], device=x.device)[None, :, None, None]
    return (x.float() / 255 - mean) / std


def build_model(config, n_classes):
    return SteerableViT(group=config.group, n_classes=n_classes, image_size=config.image_size, patch=config.patch,
                        fields=config.fields, depth=config.depth, heads=config.heads, act_L=config.act_L,
                        learn_eq=config.learn_eq, one_eq=config.one_eq, L_in=config.L_in, L_out=config.L_out,
                        normalise_basis=config.normalization, iteration=config.iteration, dropout=config.dropout)


def evaluate(model, x, y, config, amp_dtype, rot=0):
    model.eval()
    correct = 0
    loss = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
        for i in range(0, len(y), 256):
            xb = normalise(x[i:i + 256], config.dataset)
            if rot:
                xb = torch.rot90(xb, rot, (2, 3))
            logits = model(xb).float()
            loss += torch.nn.functional.cross_entropy(logits, y[i:i + 256], reduction="sum").item()
            correct += (logits.argmax(-1) == y[i:i + 256]).sum().item()
    model.train()
    return loss / len(y), correct / len(y)


def train(config):
    set_seed(config.iteration)
    configure_likelihood(config)
    data, classes = load(os.path.join(config.data_root, f"{config.dataset}_{config.image_size}.npz"))
    data = {s: (x.to(DEVICE), y.to(DEVICE)) for s, (x, y) in data.items()}
    xtr, ytr = data["train"]
    model = build_model(config, len(classes)).to(DEVICE)
    if config.compile:
        model.compile_cores()
    print(f"Nr of model params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    irrepmaps = get_irrepsmaps(model)

    amp_dtype = {"bf16": torch.bfloat16, "off": None}[config.amp]
    lik = {id(p) for p in likelihood_params(irrepmaps)}
    decay = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in lik and p.dim() > 1]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in lik and p.dim() <= 1]
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=config.wd), dict(params=rest, weight_decay=0.0),
                                   dict(params=list(likelihood_params(irrepmaps)), weight_decay=0.0)], lr=config.lr)
    steps_per_epoch = len(ytr) // config.batch_size
    total = config.epochs * steps_per_epoch
    warm = config.warmup * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, total)))))

    gen = torch.Generator(device=DEVICE).manual_seed(config.iteration)
    nest_rng = np.random.default_rng(config.iteration + 1)
    stats = dict(amp=config.amp, epochs=[], iter_ms=[])
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best_val, test_at_best, rot_at_best = -1.0, 0.0, 0.0
    for epoch in range(config.epochs):
        model.train()
        start = time.time()
        perm = torch.randperm(len(ytr), generator=gen, device=DEVICE)
        run_loss = run_acc = run_kl = run_klu = run_nest = 0.0
        for i in range(steps_per_epoch):
            t0 = time.perf_counter()
            idx = perm[i * config.batch_size:(i + 1) * config.batch_size]
            xb = normalise(augment(xtr[idx], config.aug, gen), config.dataset)
            yb = ytr[idx]
            xb, yb2, lam = mix(xb, yb, config.mixup, config.cutmix, gen)
            with torch.autocast("cuda", dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
                logits = model(xb)
                ce = lambda t: torch.nn.functional.cross_entropy(logits.float(), t, label_smoothing=config.label_smoothing)  # noqa: E731
                loss = ce(yb) if lam == 1.0 else lam * ce(yb) + (1 - lam) * ce(yb2)
                kl_loss, kl_uniform = get_kl_loss(irrepmaps)
                shift_loss = get_shift_loss(irrepmaps)
                total_loss = (loss + config.alignment_loss * shift_loss
                              + config.kl_div * kl_loss + config.kl_uniform * kl_uniform)
                if config.nest and irrepmaps and epoch >= config.eq_warmup:
                    nest = get_nesting_loss(irrepmaps, config.group, config.nest_k, nest_rng)
                    total_loss = total_loss + config.nest * nest
                    run_nest += float(nest)
            total_loss.backward()
            if epoch < config.eq_warmup:
                drop_eq_grads(irrepmaps)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            run_loss += loss.item()
            run_acc += (logits.argmax(-1) == yb).float().mean().item()
            run_kl += float(kl_loss)
            run_klu += float(kl_uniform)
            stats["iter_ms"].append((time.perf_counter() - t0) * 1e3)
        n = steps_per_epoch
        train_s = time.time() - start
        val_loss, val_acc = evaluate(model, *data["val"], config, amp_dtype)
        test_loss, test_acc = evaluate(model, *data["test"], config, amp_dtype)
        _, rot_acc = evaluate(model, *data["test"], config, amp_dtype, rot=1)
        if val_acc > best_val:
            best_val, test_at_best, rot_at_best = val_acc, test_acc, rot_acc
        stats["epochs"].append(dict(train_s=train_s, iters=n, train_loss=run_loss / n, train_acc=run_acc / n,
                                    val_acc=val_acc, test_loss=test_loss, test_acc=test_acc, test_acc_rot90=rot_acc,
                                    kl=run_kl / n, kl_uniform=run_klu / n, nest=run_nest / n))
        print(f"Epoch {epoch}: train loss {run_loss / n:.4f} acc {run_acc / n:.4f} | val {val_acc:.4f} | test {test_acc:.4f} "
              f"rot90 {rot_acc:.4f} | {train_s:.1f}s", flush=True)
        wandb.log({"Train Loss": run_loss / n, "Train Accuracy": run_acc / n, "Validation Accuracy": val_acc,
                   "Test Accuracy": test_acc, "Test Accuracy (rot90)": rot_acc, "Test Accuracy at best val": test_at_best,
                   "Running KL-Divergence": run_kl / n, "Running KL-Divergence_uniform": run_klu / n}, step=epoch + 1)

    print(f"best val {best_val:.4f}: test {test_at_best:.4f}, rot90 {rot_at_best:.4f}")
    if config.save_stats:
        save_run_stats(config.save_stats, stats, irrepmaps, max_val_acc=best_val, test_at_best_val=test_at_best,
                       rot90_at_best_val=rot_at_best)
    if config.save_model:
        torch.save({"state_dict": model.state_dict(), "config": dict(config.items())}, config.save_model)
    return test_at_best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--mode_wandb", default="online", help="wandb mode: online, offline, disabled")
    p.add_argument("-p", "--project", default="image_vit")
    p.add_argument("-g", "--group", default="O2", choices=["O2", "SO2", "D8", "C8", "D4", "C4", "trivial"])
    p.add_argument("--learn_eq", action="store_true", help="learn the degree of equivariance")
    p.add_argument("--one_eq", action="store_true", help="one likelihood shared by all layers")
    p.add_argument("--no_norm", action="store_false", dest="normalization", help="do not normalise the learnable basis")
    p.add_argument("-L", "--L_in", type=int, default=2)
    p.add_argument("-L_out", "--L_out", type=int, default=4)
    p.add_argument("-kl", "--kl_div", type=float, default=1.0)
    p.add_argument("-kl_U", "--kl_uniform", type=float, default=1.0)
    p.add_argument("-align", "--alignment_loss", type=float, default=0.0)
    p.add_argument("--likelihood", default="square", choices=["grid", "quadrature", "smoothed", "square", "sos"])
    p.add_argument("--pd", action="store_true", help="positive-definite likelihoods (irreps_mapping.POSITIVE_DEFINITE)")
    p.add_argument("--tied_breaking", type=float, default=None, metavar="ALPHA",
                   help="tie the size of each learnt layer's symmetry breaking to its equivariant part (breaking = ALPHA "
                        "||K_0|| x a lambda-weighted direction), so the likelihood is the only gate on it "
                        "(escnn2.tied_breaking; benchmarks/README.md section 24)")
    p.add_argument("--legacy_kl", action="store_true")
    p.add_argument("--nest", type=float, default=0.0, help="weight of the nesting loss (util.get_nesting_loss; O2/SO2)")
    p.add_argument("--nest_k", type=int, default=4)
    p.add_argument("--eq_warmup", type=int, default=0, help="epochs with uniform likelihoods")
    p.add_argument("--dataset", default="imagenette", choices=["imagenette", "galaxy10"])
    p.add_argument("--data_root", default="/gpfs/work3/1/hpmlprjs/partial_escnn/datasets/images")
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--aug", default="crop", choices=["none", "crop", "crop_flip", "crop_d4", "rrc_flip"])
    p.add_argument("--mixup", type=float, default=0.0, help="mixup Beta(A, A) (0: off)")
    p.add_argument("--cutmix", type=float, default=0.0, help="cutmix Beta(A, A) (0: off)")
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--fields", type=int, default=16, help="fields per token")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--act_L", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5, help="epochs of linear learning-rate warm-up")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--amp", default="bf16", choices=["bf16", "off"])
    p.add_argument("--compile", action="store_true", help="torch.compile the blocks' cores (SteerableViT.compile_cores)")
    p.add_argument("--nr_workers", type=int, default=0, help="unused (data lives on the GPU); accepted for the batch runners")
    p.add_argument("-i", "--iterations", type=int, nargs="*", default=[0])
    p.add_argument("--save_stats", default=None)
    p.add_argument("--save_model", default=None)
    args = p.parse_args()
    for it in args.iterations:
        cfg = dict(vars(args), iteration=it)
        cfg.pop("iterations")
        with wandb.init(project=args.project, config=cfg, mode=args.mode_wandb, reinit=True) as run:
            train(run.config)


if __name__ == "__main__":
    main()
