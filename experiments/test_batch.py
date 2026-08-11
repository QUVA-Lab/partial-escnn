"""Sanity check: the shared IrrepsMapFourierBLact cache stays consistent.

The learnable path relies on ``self.c`` being cleared whenever the learnable
Fourier parameters are updated (via the grad-hook flag), so that all steerable
blocks sharing one irrepmap see fresh mappings each optimisation step. This
checks that invariant.
"""
import sys

import torch

sys.path.append("..")
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact, set_grad_flag
from escnn import gspaces

act = gspaces.flipRot2dOnR2(N=-1)
G = act.fibergroup
im = IrrepsMapFourierBLact._generator(999, G, L=4, L_out=4)

pair = ((1, 1), (1, 4))
set_grad_flag.recompute_ft[im] = True
c1 = im(*pair).detach().clone()

# Cached: second call without an update returns the same tensor values.
c2 = im(*pair).detach().clone()
assert torch.allclose(c1, c2), "cache should be stable without a param update"

# Simulate a parameter update: change fts_in and mark for recompute.
with torch.no_grad():
    im.fts_in.add_(torch.randn_like(im.fts_in) * 0.5)
set_grad_flag.recompute_ft[im] = True
c3 = im(*pair).detach().clone()
assert not torch.allclose(c1, c3), "mapping must change after a param update"

# And the cache is repopulated consistently again.
c4 = im(*pair).detach().clone()
assert torch.allclose(c3, c4), "cache should be stable after recompute"

print("PASS: shared irrepmap cache invalidates/repopulates correctly")
