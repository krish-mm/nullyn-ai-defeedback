"""numba kernel bodies run as plain Python, and the no-numba fallback (issue #77).

``_levinson_nb`` and ``_sosfilt_nb`` run compiled, so line coverage never sees
their bodies. ``.py_func`` is the original Python function: running it checks
the algorithm against SciPy and puts the lines under coverage.
"""
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import signal
from scipy.linalg import solve_toeplitz

import nullyn._accel as accel
from nullyn.filters import peaking_eq

needs_numba = pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba is not installed")


def _autocorr(rng, n, p):
    w = rng.standard_normal(n) * np.hanning(n)
    r = np.array([np.dot(w[:n - k], w[k:]) for k in range(p + 1)])
    r = r * np.exp(-0.5 * (0.01 * np.arange(p + 1)) ** 2)
    r[0] *= 1.0001
    return r


@needs_numba
@pytest.mark.parametrize("n,p", [(256, 16), (1024, 16), (64, 8), (32, 1), (400, 24)])
def test_levinson_py_func_matches_solve_toeplitz(n, p):
    r = _autocorr(np.random.default_rng(100 + p), n, p)
    got = accel._levinson_nb.py_func(np.ascontiguousarray(r))
    np.testing.assert_allclose(got, solve_toeplitz(r[:-1], -r[1:]), rtol=0, atol=1e-10)
    # compiled and plain-Python bodies are the same algorithm
    np.testing.assert_allclose(accel._levinson_nb(np.ascontiguousarray(r)), got, rtol=0, atol=1e-12)


@needs_numba
def test_levinson_py_func_white_noise_gives_zero_coefficients():
    r = np.zeros(9)
    r[0] = 2.0
    got = accel._levinson_nb.py_func(r)
    assert got.shape == (8,)
    assert np.array_equal(got, np.zeros(8))


def _sos(k, fs=48000.0):
    return np.array([np.r_[peaking_eq(800 + 250 * i, -9.0, 20.0, fs)] for i in range(k)], dtype=np.float64)


@needs_numba
@pytest.mark.parametrize("k", [1, 4, 12])
def test_sosfilt_py_func_matches_scipy(k):
    rng = np.random.default_rng(7 + k)
    sos = _sos(k)
    x = rng.standard_normal(192)
    zi = rng.standard_normal((k, 2)) * 0.01
    y_ref, z_ref = signal.sosfilt(sos, x, zi=zi)
    z = zi.copy()
    y = accel._sosfilt_nb.py_func(sos, x, z)
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z, z_ref, rtol=0, atol=1e-12)


@needs_numba
def test_sosfilt_py_func_normalises_a0():
    rng = np.random.default_rng(3)
    sos = _sos(3)
    x = rng.standard_normal(96)
    zi = np.zeros((3, 2))
    y_ref, _ = signal.sosfilt(sos, x, zi=zi)
    scaled = sos.copy()
    scaled[:, :] *= 2.0  # b and a both x2, so a0 == 2 and the filter is unchanged
    y = accel._sosfilt_nb.py_func(scaled, x, zi.copy())
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12)


@needs_numba
def test_sosfilt_py_func_empty_block_keeps_state():
    sos = _sos(2)
    zi = np.array([[0.1, -0.2], [0.3, 0.4]])
    z = zi.copy()
    y = accel._sosfilt_nb.py_func(sos, np.zeros(0), z)
    assert y.shape == (0,)
    assert np.array_equal(z, zi)


@needs_numba
def test_sosfilt_wrapper_does_not_modify_the_callers_state():
    sos = _sos(2)
    zi = np.array([[0.1, -0.2], [0.3, 0.4]])
    zi0 = zi.copy()
    y, z = accel.sosfilt(sos, np.linspace(-1, 1, 64), zi)
    assert np.array_equal(zi, zi0)
    assert not np.array_equal(z, zi0)


def test_fallback_without_numba_in_a_subprocess():
    """NULLYN_NUMBA=0 forces the SciPy path even when numba is installed."""
    code = (
        "import numpy as np\n"
        "from scipy import signal\n"
        "from scipy.linalg import solve_toeplitz\n"
        "import nullyn._accel as a\n"
        "assert a.HAS_NUMBA is False and a._levinson_nb is None and a._sosfilt_nb is None\n"
        "assert a.warmup() is None\n"
        "r = np.array([4.0, 1.0, 0.5, 0.2])\n"
        "assert np.array_equal(a.levinson(r), solve_toeplitz(r[:-1], -r[1:]))\n"
        "sos = signal.butter(4, 0.2, output='sos')\n"
        "x = np.sin(np.arange(64)); zi = np.zeros((sos.shape[0], 2))\n"
        "y, z = a.sosfilt(sos, x, zi)\n"
        "y2, z2 = signal.sosfilt(sos, x, zi=zi)\n"
        "assert np.array_equal(y, y2) and np.array_equal(z, z2)\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
