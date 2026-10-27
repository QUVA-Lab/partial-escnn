"""Higher-resolution image classification datasets for the steerable ViT (experiments/image_vit.py),
stored as one ``.npz`` of uint8 arrays each, so training reads one file instead of thousands of small
images (Snellius: many small files belong in a staging job; run ``prepare`` there).

    python -m data.images prepare imagenette DIR [--size 128]     # fast.ai Imagenette (160 px) -> DIR/imagenette_128.npz
    python -m data.images prepare galaxy10 DIR [--size 128]       # Galaxy10 DECaLS (256 px)   -> DIR/galaxy10_128.npz

Arrays: ``x_{train,val,test}`` ``(n, size, size, 3)`` uint8, ``y_*`` int64; ``classes``.

* Imagenette: ten easy ImageNet classes, upright photographs (orientation is informative). The official
  validation set is the test set; 10% of the training set (fixed seed) is held out for validation. Shorter
  side resized to ``size``, centre crop.
* Galaxy10 DECaLS: ten galaxy morphologies (no preferred orientation on the sky). No official split:
  80 / 10 / 10 with a fixed seed, stratified by class. Area-averaged from 256 px.

The raw downloads are kept in ``DIR/raw`` (one file each), so a rerun does not download again.
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np

URLS = {
    "imagenette": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "galaxy10": "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5",
}
IMAGENETTE_CLASSES = {
    "n01440764": "tench", "n02102040": "English springer", "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn", "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888605": "parachute",
}
GALAXY10_CLASSES = ["disturbed", "merging", "round smooth", "in-between round smooth", "cigar-shaped smooth",
                    "barred spiral", "unbarred tight spiral", "unbarred loose spiral", "edge-on without bulge",
                    "edge-on with bulge"]


def _download(url: str, dest: str) -> None:
    subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "3", "-o", dest, url], check=True)


def _resize_crop(img, size: int) -> np.ndarray:
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def _split(y: np.ndarray, fractions, seed: int):
    """Stratified index split."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in fractions]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        bounds = np.cumsum([0] + [round(f * len(idx)) for f in fractions[:-1]] + [len(idx)])
        bounds[-1] = len(idx)
        for k in range(len(fractions)):
            parts[k].extend(idx[bounds[k]:bounds[k + 1]])
    return [np.sort(np.array(p)) for p in parts]


def _fetch(name: str, out_dir: str, filename: str) -> str:
    """The raw download, kept as one file in ``out_dir/raw`` (downloaded once)."""
    raw = os.path.join(out_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, filename)
    if not os.path.exists(path):
        _download(URLS[name], path + ".part")
        os.replace(path + ".part", path)
    return path


def prepare_imagenette(out_dir: str, size: int = 128) -> str:
    from PIL import Image
    tgz = _fetch("imagenette", out_dir, "imagenette2-160.tgz")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        subprocess.run(["tar", "-xzf", tgz, "-C", tmp], check=True)
        root = os.path.join(tmp, "imagenette2-160")
        train = os.path.join(root, "train")
        wnids = sorted(d for d in os.listdir(train) if os.path.isdir(os.path.join(train, d)))   # class folders as shipped
        sets = {}
        for split in ("train", "val"):
            xs, ys = [], []
            for c, wnid in enumerate(wnids):
                d = os.path.join(root, split, wnid)
                for f in sorted(os.listdir(d)):
                    if not f.lower().endswith((".jpeg", ".jpg", ".png")):
                        continue
                    with Image.open(os.path.join(d, f)) as img:
                        xs.append(_resize_crop(img, size))
                    ys.append(c)
            sets[split] = (np.stack(xs), np.array(ys, dtype=np.int64))
    x, y = sets["train"]
    tr, va = _split(y, [0.9, 0.1], seed=0)
    out = os.path.join(out_dir, f"imagenette_{size}.npz")
    np.savez(out, x_train=x[tr], y_train=y[tr], x_val=x[va], y_val=y[va], x_test=sets["val"][0], y_test=sets["val"][1],
             classes=np.array([IMAGENETTE_CLASSES.get(w, w) for w in wnids]))
    return out


def prepare_galaxy10(out_dir: str, size: int = 128) -> str:
    import h5py
    import torch
    h5 = _fetch("galaxy10", out_dir, "Galaxy10_DECals.h5")
    with h5py.File(h5, "r") as f:
        images = f["images"][:]                                   # (n, 256, 256, 3) uint8, read in one go
        y = np.asarray(f["ans"], dtype=np.int64)
    x = []
    for i in range(0, len(y), 1024):                              # area-averaged downsampling, in chunks
        t = torch.from_numpy(images[i:i + 1024]).permute(0, 3, 1, 2).float()
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="area")
        x.append(t.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy())
    x = np.concatenate(x)
    tr, va, te = _split(y, [0.8, 0.1, 0.1], seed=0)
    out = os.path.join(out_dir, f"galaxy10_{size}.npz")
    np.savez(out, x_train=x[tr], y_train=y[tr], x_val=x[va], y_val=y[va], x_test=x[te], y_test=y[te],
             classes=np.array(GALAXY10_CLASSES))
    return out


def load(path: str):
    """``{split: (x uint8 (n, 3, H, W), y int64)}`` and the class names."""
    import torch
    d = np.load(path)
    out = {s: (torch.from_numpy(d[f"x_{s}"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d[f"y_{s}"]))
           for s in ("train", "val", "test")}
    return out, [str(c) for c in d["classes"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare"])
    ap.add_argument("dataset", choices=["imagenette", "galaxy10"])
    ap.add_argument("out_dir")
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    path = (prepare_imagenette if a.dataset == "imagenette" else prepare_galaxy10)(a.out_dir, a.size)
    d = np.load(path)
    print(path, {k: d[k].shape for k in d.files})
