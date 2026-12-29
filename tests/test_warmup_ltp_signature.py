"""Issue #118: warmup() compiles the reversed-view signature of afc_ltp_best_lag.

``ClosedLoopAFC._update_lpc`` calls ``afc_ltp_best_lag(seg, c, ...)`` with
``c = correlation[::-1]``, a reversed negative-stride view. Numba compiles
that layout as a separate signature from the C-contiguous array used by the
original warmup call, so without this the first LPC/LTP update compiled it
inside the audio callback. These tests check that engine construction leaves
both signatures compiled, and that the reversed-view call gives the same
result as the contiguous call. Kernel cases skip when Numba is unavailable.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

import nullyn._accel as accel
from nullyn.closedloop.afc import ClosedLoopAFC
from nullyn.engine import NullynEngine

needs_numba = pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba not active")
RATES = [16000, 44100, 48000]


def _layout(sig):
    return sig[1].layout


def _reversed_c():
    base = np.linspace(-0.3, 0.5, 40).astype(np.float64)
    c = base[::-1]
    assert not c.flags.c_contiguous
    return base, c


@needs_numba
def test_warmup_compiles_reversed_view_signature():
    accel.warmup()
    layouts = {_layout(s) for s in accel.afc_ltp_best_lag.signatures}
    assert "C" in layouts
    assert "A" in layouts


@needs_numba
@pytest.mark.parametrize("fs", RATES)
def test_engine_construction_compiles_reversed_view_signature(fs):
    NullynEngine(fs=fs, mode="closedloop")
    layouts = {_layout(s) for s in accel.afc_ltp_best_lag.signatures}
    assert "A" in layouts


@needs_numba
@pytest.mark.parametrize("fs", RATES)
def test_closed_loop_afc_construction_compiles_reversed_view_signature(fs):
    ClosedLoopAFC(fs=fs, soundcheck_s=0.0)
    layouts = {_layout(s) for s in accel.afc_ltp_best_lag.signatures}
    assert "A" in layouts


@needs_numba
def test_reversed_view_matches_contiguous_copy():
    accel.warmup()
    rng = np.random.default_rng(118)
    for seg_len, corr_len in ((24, 8), (1608, 768), (536, 256)):
        seg = rng.standard_normal(seg_len)
        base = rng.standard_normal(seg_len - corr_len + 1)
        c_rev = base[::-1]
        c_copy = np.ascontiguousarray(c_rev)
        sq1 = np.zeros(seg_len + 1)
        sq2 = np.zeros(seg_len + 1)
        r1 = accel.afc_ltp_best_lag(seg, c_rev, corr_len, sq1)
        r2 = accel.afc_ltp_best_lag(seg, c_copy, corr_len, sq2)
        assert r1 == r2
        assert np.array_equal(sq1, sq2)


@needs_numba
def test_first_lpc_update_adds_no_signature():
    code = (
        "import numpy as np\n"
        "import nullyn._accel as a\n"
        "from nullyn.closedloop.afc import ClosedLoopAFC\n"
        "afc = ClosedLoopAFC(fs=48000, soundcheck_s=0.0)\n"
        "before = set(afc_sigs := [str(s) for s in a.afc_ltp_best_lag.signatures])\n"
        "rng = np.random.default_rng(0)\n"
        "B = afc.B\n"
        "for i in range(64):\n"
        "    x = 0.05 * rng.standard_normal(B)\n"
        "    afc.process(x)\n"
        "    afc.push_ref(0.05 * rng.standard_normal(B))\n"
        "after = set(str(s) for s in a.afc_ltp_best_lag.signatures)\n"
        "assert any(\"'A'\" in s for s in before), before\n"
        "assert after == before, (before, after)\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


def test_warmup_without_numba_is_noop():
    code = (
        "import nullyn._accel as a\n"
        "assert a.HAS_NUMBA is False\n"
        "assert a.afc_ltp_best_lag is None\n"
        "assert a.warmup() is None\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, NULLYN_NUMBA="0"))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"
