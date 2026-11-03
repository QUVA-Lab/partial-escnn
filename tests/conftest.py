"""Shared fixtures for the escnn2 test suite.

    cd <repo>
    pytest                         # everything (CUDA tests skip without a GPU)
    pytest -m "not slow"           # the quick part
    pytest -n 8                    # in parallel (pytest-xdist)

The library keeps a lot of process-global state, which the fixtures here isolate:

* irrep maps and Wigner-Eckart bases are cached on ``layer_id`` (and networks derive their ids
  from ``iteration``), so every test takes fresh ids from the ``lid`` / ``iteration`` fixtures;
* behaviour is switched by module-level constants (``LIKELIHOOD``, ``SUBGROUP``, ``FUSE_*``,
  ``TIED_BREAKING``, ...), which ``_restore_switches`` puts back after every test;
* escnn shares one basis module between all layers with the same basis (``_stored_filters``), so a
  model moved to the GPU moves that module for every other model too: the caches are emptied before
  every test;
* importing ``bench_network`` turns TF32 on (``set_float32_matmul_precision("high")``): switched off
  again before every test.
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The repo root (escnn2, networks, data) first; benchmarks/ (common, bench_network) and experiments/ (util)
# last, so their test_*.py scripts never shadow this directory's modules.
sys.path.insert(0, ROOT)
for p in (os.path.join(ROOT, "tests"), os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "experiments")):
    if p not in sys.path:
        sys.path.append(p)



def _no_tf32():
    """Exact fp32 references: TF32 would hide the differences these tests measure."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


_no_tf32()

CUDA = torch.cuda.is_available()

# Under pytest-xdist every worker would otherwise start one thread per core.
_WORKERS = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
if _WORKERS > 1:
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0)) // _WORKERS))

import escnn.nn.modules.basismanager.basisexpansion_singleblock as _escnn_bes  # noqa: E402
import escnn.nn.modules.basismanager.basissampler_singleblock as _escnn_bss  # noqa: E402
import escnn2.basissampler_singleblock as _bss  # noqa: E402
import escnn2.fused_basis as _fb  # noqa: E402
import escnn2.kernels.fouriernonliniearity as _fnl  # noqa: E402
import escnn2.kernels.irreps_mapping as _imm  # noqa: E402
import escnn2.kernels.wignereckart_solver as _wes  # noqa: E402
import escnn2.pointconv.factorised as _fac  # noqa: E402
import escnn2.pointconv.rd_point_convolution as _rdp  # noqa: E402
import escnn2.tied_breaking as _tb  # noqa: E402
from _helpers import new_iteration, new_layer_id  # noqa: E402

_SWITCH_MODULES = (_bss, _fb, _fnl, _imm, _wes, _fac, _rdp, _tb)


def _switches():
    out = {}
    for mod in _SWITCH_MODULES:
        for name, value in vars(mod).items():
            if name.isupper() and isinstance(value, (bool, int, float, str, tuple, np.ndarray, type(None))):
                out[(mod, name)] = value
    return out


_DEFAULTS = _switches()


@pytest.fixture(autouse=True)
def _restore_switches():
    """Every test starts from the library's default switches, fp32 matmuls, empty shared basis caches and
    seeded RNGs."""
    for (mod, name), value in _DEFAULTS.items():
        setattr(mod, name, value)
    _no_tf32()
    for m in (_escnn_bes, _escnn_bss, _bss):
        m._stored_filters.clear()
    dtype, grad = torch.get_default_dtype(), torch.is_grad_enabled()
    torch.manual_seed(0)
    np.random.seed(0)
    yield
    for (mod, name), value in _DEFAULTS.items():
        setattr(mod, name, value)
    torch.set_default_dtype(dtype)
    torch.set_grad_enabled(grad)


@pytest.fixture
def lid():
    """``lid()`` returns an unused layer id (see _helpers.new_layer_id)."""
    return new_layer_id


@pytest.fixture
def iteration():
    """``iteration()`` returns an unused network ``iteration`` (networks use ids 100 * iteration + ...)."""
    return new_iteration


@pytest.fixture
def device():
    return "cuda" if CUDA else "cpu"


def pytest_collection_modifyitems(config, items):
    if CUDA:
        return
    skip = pytest.mark.skip(reason="needs CUDA")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
