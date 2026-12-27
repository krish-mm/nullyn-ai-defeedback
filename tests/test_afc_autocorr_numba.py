"""Issue #116: Numba LPC autocorrelation lags match the Python loop bit for bit.

The kernel writes ``rr[k] = np.dot(w[:n - k], w[k:])`` for ``k`` in
``0..ord``. Output is compared with ``np.array_equal`` on the two LPC window
lengths (1024 and 3072, order 16) and on zeros / tiny-magnitude windows.
Engine output SHA-256 matches ``NULLYN_NUMBA=0`` on a short seeded
closed-loop run. Kernel cases skip when Numba is unavailable.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import nullyn._accel as accel
from nullyn.closedloop.afc import ClosedLoopAFC
from nullyn.engine import NullynEngine

needs_numba = pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba is not installed")
ORD = 16
WINDOWS = (1024, 3072)
RATES = [16000, 48000]


def _python_lags(w, ordp1):
    n = len(w)
    rr = np.empty(ordp1, dtype=np.float64)
    for k in range(ordp1):
        rr[k] = np.dot(w[:n - k], w[k:])
    return rr


def _engine_digest(fs, seconds=0.4, seed=1160):
    rng = np.random.default_rng(seed + int(fs))
    eng = NullynEngine(fs=fs, mode="closedloop", detector="nullyn_v0",
                       soundcheck_s=0.0)
    B = eng.block
    n = int(seconds * fs) // B * B
    h = hashlib.sha256()
    t = np.arange(n) / float(fs)
    src = 0.04 * rng.standard_normal(n) + 0.15 * np.sin(2 * np.pi * 1250 * t)
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    for i in range(0, n, B):
        mic = src[i:i + B] + 0.6 * hist[:B]
        ref = hist[:B].copy()
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        h.update(y.tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest()


def _fallback_engine_digest(fs, seconds=0.4):
    code = r"""
import hashlib, sys
import numpy as np
from nullyn.engine import NullynEngine
import nullyn._accel as accel
assert accel.HAS_NUMBA is False
fs = int(sys.argv[1])
seconds = float(sys.argv[2])
rng = np.random.default_rng(1160 + fs)
eng = NullynEngine(fs=fs, mode="closedloop", detector="nullyn_v0",
                   soundcheck_s=0.0)
B = eng.block
n = int(seconds * fs) // B * B
h = hashlib.sha256()
t = np.arange(n) / float(fs)
src = 0.04 * rng.standard_normal(n) + 0.15 * np.sin(2 * np.pi * 1250 * t)
delay = int(0.009 * fs)
hist = np.zeros(delay + B)
for i in range(0, n, B):
    mic = src[i:i + B] + 0.6 * hist[:B]
    ref = hist[:B].copy()
    y = np.asarray(eng.process(mic, ref), dtype=np.float64)
    h.update(y.tobytes())
    hist[:-B] = hist[B:]
    hist[-B:] = y
print(h.hexdigest())
"""
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run(
        [sys.executable, "-c", code, str(fs), str(seconds)],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout.strip()


@needs_numba
@pytest.mark.parametrize("n", WINDOWS)
def test_kernel_matches_python_loop_on_random_windows(n):
    rng = np.random.default_rng(116 + n)
    w = rng.standard_normal(n).astype(np.float64)
    rr = np.empty(ORD + 1, dtype=np.float64)
    accel.afc_autocorr_lags_into(w, rr, ORD + 1)
    assert np.array_equal(rr, _python_lags(w, ORD + 1))


@needs_numba
@pytest.mark.parametrize("n", WINDOWS)
def test_kernel_matches_python_loop_on_zeros(n):
    w = np.zeros(n, dtype=np.float64)
    rr = np.empty(ORD + 1, dtype=np.float64)
    accel.afc_autocorr_lags_into(w, rr, ORD + 1)
    assert np.array_equal(rr, _python_lags(w, ORD + 1))
    assert np.array_equal(rr, np.zeros(ORD + 1, dtype=np.float64))


@needs_numba
@pytest.mark.parametrize("n", WINDOWS)
def test_kernel_matches_python_loop_on_tiny_windows(n):
    rng = np.random.default_rng(1160 + n)
    w = (rng.standard_normal(n) * 1e-18).astype(np.float64)
    rr = np.empty(ORD + 1, dtype=np.float64)
    accel.afc_autocorr_lags_into(w, rr, ORD + 1)
    assert np.array_equal(rr, _python_lags(w, ORD + 1))


@needs_numba
def test_warmup_compiles_autocorr_kernel():
    accel.warmup()
    assert accel.afc_autocorr_lags_into.nopython_signatures
    w = np.linspace(-0.1, 0.2, 1024).astype(np.float64)
    rr = np.empty(ORD + 1, dtype=np.float64)
    accel.afc_autocorr_lags_into(w, rr, ORD + 1)
    assert np.array_equal(rr, _python_lags(w, ORD + 1))


@needs_numba
@pytest.mark.parametrize("fs", RATES)
def test_update_lpc_rr_matches_python_loop(fs):
    afc = ClosedLoopAFC(fs=fs, fallback=False, P=4, soundcheck_s=0.0, ltp=False)
    rng = np.random.default_rng(1162 + int(fs))
    afc.eh = rng.standard_normal(afc.win) * 0.1
    afc._update_lpc()
    w = afc._lpc_w
    ref = _python_lags(w, afc.ord + 1)
    ref = ref * afc._lag_win
    ref[0] *= 1.0001
    assert np.array_equal(afc._lpc_rr, ref)


@pytest.mark.parametrize("fs", RATES)
def test_engine_closedloop_sha256_matches_fallback(fs):
    assert _engine_digest(fs) == _fallback_engine_digest(fs)


def test_fallback_kernel_is_none_without_numba():
    code = (
        "import nullyn._accel as a\n"
        "assert a.HAS_NUMBA is False\n"
        "assert a.afc_autocorr_lags_into is None\n"
        "assert a.warmup() is None\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stdout.strip() == "ok"
