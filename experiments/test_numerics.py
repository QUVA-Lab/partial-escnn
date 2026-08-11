"""Verify the learnable-equivariance path still produces (approximately) the
same numbers as the captured baseline_numerics.pt.

Re-runs the exact same seeded computation as capture_baseline.py and compares.
Run AFTER optimization changes. Exit code 0 = pass, 1 = fail.

    /home/larsve/projects/thesis_venv/bin/python test_numerics.py
"""
import sys

import torch

sys.path.append("..")
from capture_baseline import fwd_bwd  # noqa: E402

REF = "baseline_numerics.pt"


def compare(name, a, b, rtol, atol):
    a = a.detach().cpu()
    b = b.detach().cpu()
    if a.shape != b.shape:
        return False, f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
    ok = torch.allclose(a, b, rtol=rtol, atol=atol)
    max_abs = (a - b).abs().max().item() if a.numel() else 0.0
    denom = b.abs().max().item() if b.numel() else 1.0
    rel = max_abs / (denom + 1e-12)
    return ok, f"{name}: max_abs={max_abs:.3e} rel={rel:.3e}"


def main():
    ref = torch.load(REF)
    # TF32 / float32 matmul on different code paths -> loose but meaningful tol.
    rtol, atol = 2e-3, 2e-3
    all_ok = True
    for mode in ("learnable", "fixed"):
        cur = fwd_bwd(mode == "learnable")
        for k in ref[mode]:
            ok, msg = compare(f"{mode}/{k}", cur[k], ref[mode][k], rtol, atol)
            status = "OK " if ok else "FAIL"
            print(f"[{status}] {msg}")
            all_ok = all_ok and ok
    print("=" * 50)
    print("PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
