"""Issue #114: Numba ClosedLoopAFC kernels match the NumPy path bit for bit.

Each kernel is compared with ``tobytes()`` / ``np.array_equal`` against the
0.4.32 NumPy expressions, including signed zeros, ``P > 128`` fallback, LTP
ties, all-non-positive correlations, NaN, and ``m == 0``. Engine and canceller
SHA-256 at 16 kHz and 48 kHz match ``NULLYN_NUMBA=0``.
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
SHAPES = [(1, 65), (1, 193), (64, 65), (64, 193)]
RATES = [16000, 48000]


def _bytes_equal(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _numpy_ltp(seg, c, corr_len):
    sq = np.zeros(len(seg) + 1, dtype=np.float64)
    sq2 = np.empty(len(seg), dtype=np.float64)
    np.cumsum(np.square(seg, out=sq2), out=sq[1:])
    den = np.subtract(sq[corr_len:], sq[:-corr_len])[::-1]
    den = den + 1e-12
    n = min(len(c), len(den))
    c = np.asarray(c[:n], dtype=np.float64)
    den = den[:n]
    m = n
    if m == 0:
        return None
    sc = np.empty(m, dtype=np.float64)
    np.multiply(c, c, out=sc)
    np.divide(sc, den, out=sc)
    sc[c <= 0.0] = 0.0
    j = int(np.argmax(sc))
    return j, float(sc[j]), float(den[j]), sq


def _afc_digest(fs, P=64, seconds=0.35, seed=114):
    afc = ClosedLoopAFC(fs=fs, fallback=False, P=P, soundcheck_s=0.0,
                        tracking=True, pem=True, ltp=True)
    B = afc.B
    rng = np.random.default_rng(seed + int(fs) + int(P))
    n = int(seconds * fs) // B * B
    h = hashlib.sha256()
    t = np.arange(n) / float(fs)
    src = 0.04 * rng.standard_normal(n) + 0.12 * np.sin(2 * np.pi * 180 * t)
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    for i in range(0, n, B):
        ref = hist[:B].copy()
        mic = src[i:i + B] + 0.55 * ref
        y = np.asarray(afc.process(mic), dtype=np.float64)
        h.update(y.tobytes())
        h.update(afc.W.tobytes())
        afc.push_ref(ref)
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest()


def _engine_digest(fs, seconds=0.4, seed=1140):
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


def _fallback_digest(kind, fs, P=64, seconds=None):
    code = r"""
import hashlib, sys
import numpy as np
from nullyn.closedloop.afc import ClosedLoopAFC
from nullyn.engine import NullynEngine
import nullyn._accel as accel
assert accel.HAS_NUMBA is False
kind = sys.argv[1]
fs = int(sys.argv[2])
P = int(sys.argv[3])
seconds = float(sys.argv[4])

def afc_digest(fs, P, seconds=0.35, seed=114):
    afc = ClosedLoopAFC(fs=fs, fallback=False, P=P, soundcheck_s=0.0,
                        tracking=True, pem=True, ltp=True)
    B = afc.B
    rng = np.random.default_rng(seed + int(fs) + int(P))
    n = int(seconds * fs) // B * B
    h = hashlib.sha256()
    t = np.arange(n) / float(fs)
    src = 0.04 * rng.standard_normal(n) + 0.12 * np.sin(2 * np.pi * 180 * t)
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    for i in range(0, n, B):
        ref = hist[:B].copy()
        mic = src[i:i + B] + 0.55 * ref
        y = np.asarray(afc.process(mic), dtype=np.float64)
        h.update(y.tobytes())
        h.update(afc.W.tobytes())
        afc.push_ref(ref)
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest()

def engine_digest(fs, seconds=0.4, seed=1140):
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

print(afc_digest(fs, P, seconds=seconds) if kind == "afc" else engine_digest(fs, seconds=seconds))
"""
    if seconds is None:
        seconds = 0.35 if kind == "afc" else 0.4
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run(
        [sys.executable, "-c", code, kind, str(fs), str(P), str(seconds)],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout.strip()


# ---------------------------------------------------------------------------
# Kernels vs NumPy
# ---------------------------------------------------------------------------

@needs_numba
@pytest.mark.parametrize("P, K", SHAPES)
def test_conj_matches_numpy(P, K):
    rng = np.random.default_rng(1140 + P + K)
    Xs = (rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex128)
    Xs[0, 0] = complex(-0.0, 0.0)
    Xs[0, 1] = complex(0.0, -0.0)
    Xs[0, 2] = complex(-0.0, -0.0)
    out = np.empty_like(Xs)
    accel.afc_conj_into(Xs, out)
    ref = np.empty_like(Xs)
    np.conjugate(Xs, out=ref)
    assert _bytes_equal(out, ref)


@needs_numba
@pytest.mark.parametrize("P, K", SHAPES + [(128, 65), (129, 193)])
def test_col_sum_matches_numpy(P, K):
    rng = np.random.default_rng(1141 + P + K)
    Xp = rng.random((P, K)) * 10 ** rng.uniform(-6, 3, (P, K))
    Xp[0, 0] = -0.0
    out = np.empty(K, dtype=np.float64)
    accel.afc_col_sum_f64_into(Xp, out)
    ref = np.sum(Xp, axis=0)
    assert _bytes_equal(out, ref)


@needs_numba
@pytest.mark.parametrize("K", [65, 193])
def test_nrm_add_matches_numpy(K):
    rng = np.random.default_rng(1142 + K)
    nrm = rng.random(K)
    nrm[0] = -0.0
    add_val = 0.01 * (float(np.add.reduce(nrm)) / len(nrm))
    ref = nrm.copy()
    ref += add_val
    ref += 1e-12
    got = nrm.copy()
    accel.afc_nrm_add_into(got, add_val)
    assert _bytes_equal(got, ref)


@needs_numba
@pytest.mark.parametrize("P, K", SHAPES)
@pytest.mark.parametrize("mu", [0.02, 0.08])
def test_adapt_update_matches_numpy(P, K, mu):
    rng = np.random.default_rng(1143 + P + K)
    W = (rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex128)
    R = (rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex128)
    W[0, 0] = complex(-0.0, -0.0)
    R[0, 0] = complex(-0.0, 0.0)
    W[0, 1] = complex(0.0, -0.0)
    R_keep = R.copy()
    ref_W = W.copy()
    ref_R = R.copy()
    ref_R *= mu
    ref_W += ref_R
    got = W.copy()
    accel.afc_adapt_update_into(got, R, float(mu))
    assert _bytes_equal(got, ref_W)
    assert _bytes_equal(R, R_keep)


@needs_numba
@pytest.mark.parametrize("P, K", SHAPES + [(128, 193)])
def test_yhat_sum_matches_numpy(P, K):
    rng = np.random.default_rng(1144 + P + K)
    prod = (rng.standard_normal((P, K)) + 1j * rng.standard_normal((P, K))).astype(np.complex128)
    prod[0, 0] = complex(-0.0, -0.0)
    prod[0, 1] = complex(0.0, -0.0)
    out = np.empty(K, dtype=np.complex128)
    accel.afc_yhat_sum_into(prod, out)
    ref = np.empty(K, dtype=np.complex128)
    np.add.reduce(prod, axis=0, out=ref)
    assert _bytes_equal(out, ref)


@needs_numba
@pytest.mark.parametrize("corr_len, span", [(256, 280), (768, 840)])
def test_ltp_best_lag_matches_numpy(corr_len, span):
    rng = np.random.default_rng(1145 + corr_len)
    nseg = corr_len + span
    seg = rng.standard_normal(nseg)
    c = rng.standard_normal(span + 1)
    sq = np.zeros(nseg + 1, dtype=np.float64)
    j, best, den = accel.afc_ltp_best_lag(seg, c, corr_len, sq)
    jr, bestr, denr, sqr = _numpy_ltp(seg, c, corr_len)
    assert j == jr
    assert best == bestr
    assert den == denr
    assert _bytes_equal(sq, sqr)


@needs_numba
def test_ltp_all_nonpositive_ties_and_reversed_c():
    rng = np.random.default_rng(1146)
    corr_len = 256
    nseg = corr_len + 40
    seg = rng.standard_normal(nseg)
    c_neg = -np.abs(rng.standard_normal(41))
    c_neg[7] = 0.0
    sq = np.zeros(nseg + 1)
    j, best, den = accel.afc_ltp_best_lag(seg, c_neg, corr_len, sq)
    jr, bestr, denr, sqr = _numpy_ltp(seg, c_neg, corr_len)
    assert (j, best, den) == (jr, bestr, denr)
    assert j == 0 and best == 0.0
    assert _bytes_equal(sq, sqr)

    c_tie = np.zeros(41)
    c_tie[4] = 1.5
    c_tie[11] = 1.5
    sq = np.zeros(nseg + 1)
    j, best, den = accel.afc_ltp_best_lag(seg, c_tie, corr_len, sq)
    jr, bestr, denr, _ = _numpy_ltp(seg, c_tie, corr_len)
    assert (j, best, den) == (jr, bestr, denr)

    c_fwd = rng.standard_normal(41)
    c_rev = c_fwd[::-1]
    assert not c_rev.flags.c_contiguous
    sq = np.zeros(nseg + 1)
    j, best, den = accel.afc_ltp_best_lag(seg, c_rev, corr_len, sq)
    jr, bestr, denr, sqr = _numpy_ltp(seg, np.ascontiguousarray(c_rev), corr_len)
    # reversed view vs contiguous copy of the same values
    jr2, bestr2, denr2, _ = _numpy_ltp(seg, c_rev, corr_len)
    assert (jr, bestr, denr) == (jr2, bestr2, denr2)
    assert (j, best, den) == (jr2, bestr2, denr2)


@needs_numba
def test_ltp_nan_and_empty_m_request_fallback():
    rng = np.random.default_rng(1147)
    corr_len = 32
    nseg = corr_len + 12
    seg = rng.standard_normal(nseg)
    c = rng.standard_normal(13)
    c[3] = np.nan
    sq = np.zeros(nseg + 1)
    j, _, _ = accel.afc_ltp_best_lag(seg, c, corr_len, sq)
    assert j == -1
    jr, bestr, _, _ = _numpy_ltp(seg, c, corr_len)
    assert jr == 3
    assert np.isnan(bestr)

    seg_nan = seg.copy()
    seg_nan[0] = np.nan
    c_pos = np.abs(rng.standard_normal(13)) + 0.1
    sq = np.zeros(nseg + 1)
    j, _, _ = accel.afc_ltp_best_lag(seg_nan, c_pos, corr_len, sq)
    assert j == -1

    sq = np.zeros(1)
    j, _, _ = accel.afc_ltp_best_lag(np.zeros(0), np.zeros(0), 0, sq)
    assert j == -1


@needs_numba
def test_warmup_compiles_afc_kernels():
    accel.warmup()
    Xs = np.ones((2, 4), dtype=np.complex128)
    out = np.empty_like(Xs)
    accel.afc_conj_into(Xs, out)
    Xp = np.ones((2, 4), dtype=np.float64)
    nrm = np.empty(4, dtype=np.float64)
    accel.afc_col_sum_f64_into(Xp, nrm)
    accel.afc_nrm_add_into(nrm, 0.01)
    W = np.zeros((2, 4), dtype=np.complex128)
    R = np.ones((2, 4), dtype=np.complex128)
    accel.afc_adapt_update_into(W, R, 0.02)
    y = np.empty(4, dtype=np.complex128)
    accel.afc_yhat_sum_into(Xs, y)
    seg = np.linspace(-0.1, 0.2, 12)
    c = np.linspace(-0.2, 0.3, 9)
    sq = np.zeros(13)
    accel.afc_ltp_best_lag(seg, c, 4, sq)


def test_vt_is_tiled_over_partitions():
    afc = ClosedLoopAFC(fs=48000, fallback=False, soundcheck_s=0.0)
    assert afc._vt.shape == (afc.P, afc.B + 1)


def test_p_gt_128_uses_numpy_column_sum_and_matches_fallback():
    afc = ClosedLoopAFC(fs=16000, fallback=False, P=129, soundcheck_s=0.0)
    rng = np.random.default_rng(1148)
    B = afc.B
    for _ in range(24):
        afc.process(0.04 * rng.standard_normal(B))
        afc.push_ref(0.04 * rng.standard_normal(B))
    _, nrm = afc._adapt_shared()
    ref = np.sum(afc.Xp, axis=0)
    add_val = afc.delta_rel * (float(np.add.reduce(ref)) / len(ref))
    ref = (ref + add_val) + 1e-12
    assert nrm.tobytes() == ref.tobytes()
    y = afc._yhat(afc.W)
    want = np.fft.irfft(np.sum(afc.X * afc.W, axis=0), n=2 * B)[B:]
    assert y.tobytes() == want.tobytes()


# ---------------------------------------------------------------------------
# SHA-256: Numba vs NULLYN_NUMBA=0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs", RATES)
def test_closedloop_afc_sha256_matches_fallback(fs):
    assert _afc_digest(fs) == _fallback_digest("afc", fs)


@pytest.mark.parametrize("fs", RATES)
def test_engine_closedloop_sha256_matches_fallback(fs):
    assert _engine_digest(fs) == _fallback_digest("engine", fs)


@pytest.mark.parametrize("fs", RATES)
def test_p129_fallback_sha256_matches_numba_env(fs):
    assert _afc_digest(fs, P=129, seconds=0.2) == _fallback_digest(
        "afc", fs, P=129, seconds=0.2)


def test_fallback_kernels_are_none_without_numba():
    code = (
        "import nullyn._accel as a\n"
        "assert a.HAS_NUMBA is False\n"
        "assert a.afc_conj_into is None\n"
        "assert a.afc_col_sum_f64_into is None\n"
        "assert a.afc_nrm_add_into is None\n"
        "assert a.afc_adapt_update_into is None\n"
        "assert a.afc_yhat_sum_into is None\n"
        "assert a.afc_autocorr_lags_into is None\n"
        "assert a.afc_ltp_best_lag is None\n"
        "assert a.warmup() is None\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stdout.strip() == "ok"
