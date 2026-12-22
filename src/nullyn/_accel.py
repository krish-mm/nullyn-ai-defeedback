"""Optional numba accelerators for Levinson-Durbin and the notch cascade.

Numba is an optional extra (``pip install nullyn[fast]``). When it is not
installed, every public function here is a thin wrapper around the same SciPy
routines the package used before this module existed. When it is installed,
the implementations are compiled with ``cache=True`` and without ``fastmath``,
and :func:`warmup` must be called once at construction so the first audio
callback does not pay JIT time.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import signal
from scipy.linalg import solve_toeplitz

HAS_NUMBA = False
_NUMBA = None

# Set NULLYN_NUMBA=0 to force the SciPy path even when numba is installed.
if os.environ.get("NULLYN_NUMBA", "1") not in ("0", "false", "False"):
    try:
        from numba import njit as _NUMBA
        HAS_NUMBA = True
    except ImportError:
        HAS_NUMBA = False
        _NUMBA = None


def levinson_scipy(r):
    """LPC coefficients a[1:] from autocorrelation ``r`` of length p+1."""
    r = np.asarray(r, dtype=float).reshape(-1)
    return solve_toeplitz(r[:-1], -r[1:])


def sosfilt_scipy(sos, x, zi):
    """DF2T biquad cascade; same contract as ``scipy.signal.sosfilt``."""
    return signal.sosfilt(sos, x, zi=zi)


if HAS_NUMBA:
    @_NUMBA(cache=True, fastmath=False)
    def _levinson_nb(r):
        p = r.shape[0] - 1
        a = np.zeros(p + 1)
        a[0] = 1.0
        e = r[0]
        tmp = np.zeros(p + 1)
        for i in range(1, p + 1):
            acc = r[i]
            for j in range(1, i):
                acc += a[j] * r[i - j]
            k = -acc / e
            tmp[:i + 1] = a[:i + 1]
            for j in range(1, i):
                a[j] = tmp[j] + k * tmp[i - j]
            a[i] = k
            e *= (1.0 - k * k)
        return a[1:]

    @_NUMBA(cache=True, fastmath=False)
    def _sosfilt_nb(sos, x, zi):
        y = x.copy()
        for s in range(sos.shape[0]):
            b0 = sos[s, 0]
            b1 = sos[s, 1]
            b2 = sos[s, 2]
            a0 = sos[s, 3]
            a1 = sos[s, 4]
            a2 = sos[s, 5]
            if a0 != 1.0:
                inv = 1.0 / a0
                b0 *= inv
                b1 *= inv
                b2 *= inv
                a1 *= inv
                a2 *= inv
            z0 = zi[s, 0]
            z1 = zi[s, 1]
            for n in range(y.shape[0]):
                xn = y[n]
                yn = b0 * xn + z0
                z0 = b1 * xn - a1 * yn + z1
                z1 = b2 * xn - a2 * yn
                y[n] = yn
            zi[s, 0] = z0
            zi[s, 1] = z1
        return y

    @_NUMBA(cache=True, fastmath=False)
    def _sosfilt_inplace_nb(sos, x, out, zi):
        """Same DF2T cascade as ``_sosfilt_nb``, writing into ``out`` and ``zi``.

        ``out`` may alias ``x``. Samples are copied first so a later section
        always reads the previous section's output, matching ``y = x.copy()``.
        """
        n_samp = x.shape[0]
        for n in range(n_samp):
            out[n] = x[n]
        for s in range(sos.shape[0]):
            b0 = sos[s, 0]
            b1 = sos[s, 1]
            b2 = sos[s, 2]
            a0 = sos[s, 3]
            a1 = sos[s, 4]
            a2 = sos[s, 5]
            if a0 != 1.0:
                inv = 1.0 / a0
                b0 *= inv
                b1 *= inv
                b2 *= inv
                a1 *= inv
                a2 *= inv
            z0 = zi[s, 0]
            z1 = zi[s, 1]
            for n in range(n_samp):
                xn = out[n]
                yn = b0 * xn + z0
                z0 = b1 * xn - a1 * yn + z1
                z1 = b2 * xn - a2 * yn
                out[n] = yn
            zi[s, 0] = z0
            zi[s, 1] = z1
        return out
else:
    _levinson_nb = None
    _sosfilt_nb = None
    _sosfilt_inplace_nb = None


def levinson(r):
    """LPC coefficients a[1:] from autocorrelation ``r`` of length p+1."""
    r = np.ascontiguousarray(r, dtype=np.float64).reshape(-1)
    if HAS_NUMBA:
        return _levinson_nb(r)
    return levinson_scipy(r)


def sosfilt(sos, x, zi):
    """DF2T biquad cascade with state ``zi``, matching ``scipy.signal.sosfilt``."""
    if not HAS_NUMBA:
        return sosfilt_scipy(sos, x, zi)
    sos = np.ascontiguousarray(sos, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    z = np.array(zi, dtype=np.float64, copy=True, order="C")
    y = _sosfilt_nb(sos, x, z)
    return y, z


def _c_f64(a, ndim=None):
    """``a`` as C-contiguous float64, copying only when it is not already."""
    if isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous:
        if ndim is None or a.ndim == ndim:
            return a
    out = np.ascontiguousarray(a, dtype=np.float64)
    if ndim == 1:
        return out.reshape(-1)
    return out


def sosfilt_into(sos, x, out, zi):
    """DF2T cascade that writes samples into ``out`` and updates ``zi`` in place.

    Same values as :func:`sosfilt`. ``out`` may alias ``x``. When numba is
    available the compiled kernel runs on C-contiguous float64 buffers and
    skips copies for arrays that already satisfy that. The SciPy fallback
    writes the SciPy result into ``out`` and ``zi``.
    """
    sos_arr = np.asarray(sos)
    x_1d = np.asarray(x, dtype=np.float64).reshape(-1)
    out_arr = out if isinstance(out, np.ndarray) else np.asarray(out)
    out_1d = out_arr.reshape(-1)
    if x_1d.size == 0:
        return out
    if sos_arr.ndim == 2 and sos_arr.shape[0] == 0:
        np.copyto(out_1d, x_1d)
        return out
    if not HAS_NUMBA:
        y, z = sosfilt_scipy(sos, x, zi)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        np.copyto(out_1d, y)
        np.copyto(zi, z)
        return out
    sos_c = _c_f64(sos)
    x_c = _c_f64(x_1d, ndim=1)
    zi_c = zi
    zi_copy = False
    if not (isinstance(zi, np.ndarray) and zi.dtype == np.float64 and zi.flags.c_contiguous):
        zi_c = np.array(zi, dtype=np.float64, copy=True, order="C")
        zi_copy = True
    out_c = out_1d
    out_copy = False
    if not (out_1d.dtype == np.float64 and out_1d.flags.c_contiguous):
        out_c = np.empty(x_c.shape[0], dtype=np.float64)
        out_copy = True
    _sosfilt_inplace_nb(sos_c, x_c, out_c, zi_c)
    if out_copy:
        np.copyto(out_1d, out_c)
    if zi_copy:
        np.copyto(zi, zi_c)
    return out


def warmup():
    """Compile the numba kernels (if any) so the first callback is not a JIT."""
    if not HAS_NUMBA:
        return
    r = np.zeros(17, dtype=np.float64)
    r[0] = 1.0001
    r[1] = 0.5
    _levinson_nb(r)
    sos = np.zeros((4, 6), dtype=np.float64)
    sos[:, 0] = 1.0
    sos[:, 3] = 1.0
    x = np.zeros(192, dtype=np.float64)
    zi = np.zeros((4, 2), dtype=np.float64)
    _sosfilt_nb(sos, x, zi)
    out = np.zeros(192, dtype=np.float64)
    zi2 = np.zeros((4, 2), dtype=np.float64)
    _sosfilt_inplace_nb(sos, x, out, zi2)
