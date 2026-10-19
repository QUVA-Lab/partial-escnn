"""IrrepsMapFourierBLact.get_distribution: batched sampling matrix vs escnn's own.

    cd benchmarks
    python test_get_distribution.py            # SO(3) and O(3)

For a non-uniform likelihood, compares the sampled distributions (per-axis and
sphere) produced through `sampling_matrix_so3` with the element-by-element escnn
construction of the same InvFourier samplers on the same grid. Also checks that
the self-validation rejects a wrong matrix, that the samplers stay out of the
state_dict, and times the first call at the size the experiment scripts use.
"""

import sys
import time
from typing import List, cast

import numpy as np
import torch
from escnn.group import o3_group, so3_group

import common  # noqa: F401  (sets up sys.path)
import escnn2.kernels.irreps_mapping as imap
from escnn2.kernels.fouriernonliniearity import InvFourier, sampling_matrix_so3


def main():
    ok = True
    for name, G, lid in [("SO3", so3_group(), 9901), ("O3", o3_group(), 9902)]:
        im = imap.IrrepsMapFourierBLact(lid, G, L=2, L_out=4)
        torch.manual_seed(0)
        with torch.no_grad():
            im.fts_in.add_(0.5 * torch.randn_like(im.fts_in))
        im.get_fourier_transforms([])
        irreps = cast(List, im.out_irreps)   # bl_irreps(L_out): a list of irrep ids

        n, n_theta = 30, 4
        imap._INV_FOURIER_CACHE.clear()
        t0 = time.perf_counter()
        f, el, data = im.get_distribution(n=n, sphere=True, n_theta=n_theta)
        t_fast = time.perf_counter() - t0
        assert data is not None  # 3D group with sphere=True

        # reference: escnn's element-by-element construction on the very same grids
        fn3d, fn = im.__dict__["inv_fourier_fn3d"], im.__dict__["inv_fourier_fn"]
        t0 = time.perf_counter()
        ref3d = InvFourier(im.act, irreps=irreps, channels=1, grid=fn3d.grid)
        ref = InvFourier(im.act, irreps=irreps, channels=1, grid=fn.grid)
        t_slow = time.perf_counter() - t0
        x = ref.in_type(im.fts_out[None, :].detach().cpu())
        f_ref = ref(x).flatten().numpy().reshape(f.shape)
        f3_ref = ref3d(x).flatten().numpy()
        f3 = np.concatenate([data["f_id"], data["f"]])
        e1 = np.abs(f - f_ref).max() / np.abs(f_ref).max()
        e2 = np.abs(f3 - f3_ref).max() / np.abs(f3_ref).max()
        eA = (fn3d.A - ref3d.A).abs().max().item() / ref3d.A.abs().max().item()
        good = max(e1, e2, eA) < 1e-6
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {name}: per-axis f rel err {e1:.1e}, sphere f {e2:.1e},"
              f" sampling matrix {eA:.1e}   ({len(fn3d.grid)} sphere elements:"
              f" batched {t_fast:.1f}s vs escnn {t_slow:.1f}s)")

        # the validation must reject a wrong matrix (here: rotation vectors negated)
        ev = [g.to("EV") for g in fn3d.grid]
        flips = np.array([int(e[0]) for e in ev]) if name == "O3" else None
        rv = np.stack([np.asarray(e[1] if name == "O3" else e, dtype=np.float64) for e in ev])
        try:
            sampling_matrix_so3(G, irreps, -rv, flips, check=fn3d.grid)
            print(f"[FAIL] {name}: validation accepted a wrong sampling matrix")
            ok = False
        except ValueError:
            print(f"[PASS] {name}: validation rejects a wrong sampling matrix")

        keys = [k for k in im.state_dict() if "inv_fourier" in k]
        ok &= not keys
        print(f"[{'PASS' if not keys else 'FAIL'}] {name}: samplers not in state_dict ({len(keys)} keys)")

    # first-call time at the experiment scripts' size (log_learned_equivariance: n=100)
    imap._INV_FOURIER_CACHE.clear()
    im = imap.IrrepsMapFourierBLact(9903, so3_group(), L=2, L_out=4)
    im.get_fourier_transforms([])
    t0 = time.perf_counter()
    im.get_distribution(n=100, sphere=True)
    print(f"[INFO] SO3, n=100 (40301 sphere elements), first call: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    im.get_distribution(n=100, sphere=True)
    print(f"[INFO] cached call: {(time.perf_counter() - t0) * 1e3:.1f} ms")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
