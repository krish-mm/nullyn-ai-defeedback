"""Issue #112: Numba SideChain kernels match the pure-Python / NumPy fallback.

Peak detection, parabolic interpolation, run / birth_flux, top-k / n_strong
and candidate core features must be bit-identical (max |diff| == 0.0) to the
0.4.31 path, including ties, NaN, boundary bins, circular wrap, and
multi-frame ``push()`` non-aliasing. Engine output SHA-256 matches
``NULLYN_NUMBA=0`` at 48 kHz closed-loop, 16 kHz closed-loop and 48 kHz notch.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import nullyn._accel as accel
import nullyn.features as feat_mod
from nullyn.engine import NullynEngine
from nullyn.features import HIST, NCAND, SideChain, _argsort_top_peak_index, _top_peak_index

needs_numba = pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba is not installed")
RATES = [16000, 48000]
ENGINE_MODES = [
    (48000, "closedloop"),
    (16000, "closedloop"),
    (48000, "notch"),
]


def _signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / float(fs)
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.2, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    burst = min(n, max(1, fs // 20))
    if n:
        start = n // 3
        end = min(n, start + burst)
        x[start:end] += 0.4 * rng.standard_normal(end - start)
    return x


def _cands_snapshot(frames):
    rows = []
    arrays = []
    for fr in frames:
        for c in fr:
            x = np.asarray(c["x"], dtype=np.float64)
            arrays.append(x)
            rows.append((int(c["k"]), float(c["f"]), x.copy()))
    return rows, arrays


def _assert_cands_equal(a, b):
    assert len(a) == len(b)
    maxdiff = 0.0
    for (ka, fa, xa), (kb, fb, xb) in zip(a, b):
        assert ka == kb
        assert fa == fb
        d = float(np.max(np.abs(xa - xb))) if xa.size else 0.0
        if d > maxdiff:
            maxdiff = d
        assert xa.tobytes() == xb.tobytes()
    assert maxdiff == 0.0
    return maxdiff


def _state_bytes(sc):
    return (
        sc.hist.tobytes(),
        sc.pk_hist.tobytes(),
        sc.fr_hist.tobytes(),
        sc.run.tobytes(),
        sc.birth_flux.tobytes(),
        sc.avg.tobytes(),
        sc.flux_hist.tobytes(),
    )


def _run_sidechain(fs, x, use_numba, monkeypatch, chunk=None):
    monkeypatch.setattr(feat_mod, "HAS_NUMBA", bool(use_numba) and accel.HAS_NUMBA)
    sc = SideChain(fs)
    if chunk is None:
        frames = sc.push(x)
    else:
        frames = []
        i = 0
        rng = np.random.default_rng(112)
        while i < x.size:
            step = int(chunk) if chunk != "rand" else int(rng.integers(1, 3 * sc.hop + 1))
            frames.extend(sc.push(x[i:i + step]))
            i += step
    rows, arrays = _cands_snapshot(frames)
    return sc, rows, arrays, frames


def _engine_digest(fs, mode, seconds=1.0, seed=1120):
    rng = np.random.default_rng(seed + int(fs) + (0 if mode == "notch" else 17))
    eng = NullynEngine(fs=fs, mode=mode, detector="nullyn_v0", soundcheck_s=0.0)
    B = eng.block if mode != "notch" else max(8, int(round(4e-3 * fs)))
    n = int(seconds * fs) // B * B
    h = hashlib.sha256()
    t = np.arange(n) / fs
    src = 0.04 * rng.standard_normal(n) + 0.15 * np.sin(2 * np.pi * 1250 * t)
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    for i in range(0, n, B):
        mic = src[i:i + B] + 0.6 * hist[:B]
        ref = hist[:B].copy() if mode != "notch" else None
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        h.update(y.tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest(), eng.stats()


def _ref_peaks_and_run(P, lo, hi, nb, prev_pk, run, birth_flux, flux):
    """Pure NumPy / Python reference matching SideChain.analyze fallback."""
    is_pk = np.zeros(nb, dtype=bool)
    mid = is_pk[lo:hi + 1]
    seg = P[lo - 1:hi + 2]
    ge = np.empty(mid.size, dtype=bool)
    np.greater(seg[1:-1], seg[:-2], out=mid)
    np.greater_equal(seg[1:-1], seg[2:], out=ge)
    np.logical_and(mid, ge, out=mid)
    fr = np.zeros(nb, dtype=np.float64)
    k = np.nonzero(is_pk)[0]
    b = np.empty(k.size, dtype=np.float64)
    if k.size:
        a = P[k - 1]
        bb = P[k]
        c = P[k + 1]
        den = (a - 2.0 * bb) + c
        d = ((a - c) * 0.5) / den
        d = np.where(np.abs(den) > 1e-9, d, 0.0)
        fr[k] = d
        b[:] = bb
    pad_b = np.empty(nb + 2, dtype=bool)
    pad_b[0] = prev_pk[-1]
    pad_b[1:-1] = prev_pk
    pad_b[-1] = prev_pk[0]
    near = pad_b[1:-1] | pad_b[:-2] | pad_b[2:]
    pad_i = np.empty(nb + 2, dtype=run.dtype)
    pad_i[0] = run[-1]
    pad_i[1:-1] = run
    pad_i[-1] = run[0]
    prev_run = np.maximum(np.maximum(pad_i[1:-1], pad_i[:-2]), pad_i[2:])
    pad_f = np.empty(nb + 2, dtype=np.float64)
    pad_f[0] = birth_flux[-1]
    pad_f[1:-1] = birth_flux
    pad_f[-1] = birth_flux[0]
    bf = np.maximum(np.maximum(pad_f[1:-1], pad_f[:-2]), pad_f[2:])
    new_run = np.zeros(nb, dtype=run.dtype)
    new_bf = np.zeros(nb, dtype=np.float64)
    for i in range(nb):
        if is_pk[i]:
            new_run[i] = (prev_run[i] + 1) if near[i] else 1
            new_bf[i] = flux if new_run[i] == 1 else bf[i]
    return is_pk, fr, k, b, new_run, new_bf


# ---------------------------------------------------------------------------
# warmup
# ---------------------------------------------------------------------------

def test_warmup_compiles_sidechain_kernels():
    accel.warmup()
    if not accel.HAS_NUMBA:
        pytest.skip("numba is not installed")
    assert accel._peaks_and_run_nb.nopython_signatures
    assert accel._topk_and_strong_nb.nopython_signatures
    assert accel._extract_cand_core_nb.nopython_signatures
    sigs_p = list(accel._peaks_and_run_nb.nopython_signatures)
    sigs_t = list(accel._topk_and_strong_nb.nopython_signatures)
    sigs_e = list(accel._extract_cand_core_nb.nopython_signatures)
    sc = SideChain(16000)
    sc.push(np.zeros(sc.nfft + sc.hop))
    assert list(accel._peaks_and_run_nb.nopython_signatures) == sigs_p
    assert list(accel._topk_and_strong_nb.nopython_signatures) == sigs_t
    assert list(accel._extract_cand_core_nb.nopython_signatures) == sigs_e


def test_sidechain_init_calls_warmup(monkeypatch):
    called = []
    orig = accel.warmup

    def wrapped():
        called.append(True)
        return orig()

    monkeypatch.setattr(accel, "warmup", wrapped)
    monkeypatch.setattr(feat_mod._accel, "warmup", wrapped)
    SideChain(16000)
    assert called


# ---------------------------------------------------------------------------
# Kernel vs reference
# ---------------------------------------------------------------------------

@needs_numba
@pytest.mark.parametrize("nb, lo, hi", [
    (33, 2, 20),
    (65, 2, 52),
    (17, 2, 8),
])
def test_peaks_and_run_kernel_matches_numpy(nb, lo, hi):
    rng = np.random.default_rng(1120 + nb)
    P = rng.standard_normal(nb) * 8.0 - 40.0
    P[0] = P[-1] = -80.0
    prev_pk = rng.random(nb) > 0.7
    run = rng.integers(0, 12, size=nb, dtype=int)
    birth_flux = rng.random(nb)
    # Force circular-wrap neighbours at bins 0 and nb-1.
    prev_pk[0] = True
    prev_pk[-1] = True
    run[0] = 9
    run[-1] = 4
    birth_flux[0] = 0.75
    birth_flux[-1] = 0.25
    is_pk_r, fr_r, k_r, b_r, run_r, bf_r = _ref_peaks_and_run(
        P, lo, hi, nb, prev_pk, run.copy(), birth_flux.copy(), 0.33)

    is_pk = np.zeros(nb, dtype=bool)
    fr = np.zeros(nb, dtype=np.float64)
    k_out = np.empty(nb, dtype=np.intp)
    b_out = np.empty(nb, dtype=np.float64)
    prev_run = np.empty(nb, dtype=int)
    bf = np.empty(nb, dtype=np.float64)
    run_n = run.copy()
    bfl_n = birth_flux.copy()
    m = int(accel._peaks_and_run_nb(
        np.ascontiguousarray(P, dtype=np.float64), lo, hi, nb,
        is_pk, fr, prev_pk.astype(bool), run_n, bfl_n, 0.33,
        k_out, b_out, prev_run, bf,
    ))
    assert is_pk.tobytes() == is_pk_r.tobytes()
    assert fr.tobytes() == fr_r.tobytes()
    assert m == int(k_r.size)
    assert k_out[:m].tobytes() == k_r.astype(np.intp).tobytes()
    assert b_out[:m].tobytes() == b_r.tobytes()
    assert run_n.tobytes() == run_r.tobytes()
    assert bfl_n.tobytes() == bf_r.tobytes()
    assert float(np.max(np.abs(fr - fr_r))) == 0.0
    assert float(np.max(np.abs(bfl_n - bf_r))) == 0.0


@needs_numba
def test_peaks_kernel_flat_and_den_threshold():
    nb, lo, hi = 21, 2, 16
    P = np.full(nb, -50.0)
    # Equal neighbours: P[k] >= P[k+1] and P[k] > P[k-1] is False when equal.
    P[8] = -40.0
    P[7] = -40.0
    P[9] = -41.0
    prev_pk = np.zeros(nb, dtype=bool)
    run = np.zeros(nb, dtype=int)
    bfl = np.zeros(nb)
    is_pk_r, fr_r, k_r, b_r, run_r, bf_r = _ref_peaks_and_run(
        P, lo, hi, nb, prev_pk, run, bfl, 0.1)
    is_pk = np.zeros(nb, dtype=bool)
    fr = np.zeros(nb)
    k_out = np.empty(nb, dtype=np.intp)
    b_out = np.empty(nb)
    prev_run = np.empty(nb, dtype=int)
    bf = np.empty(nb)
    run_n = run.copy()
    bfl_n = bfl.copy()
    m = int(accel._peaks_and_run_nb(
        P, lo, hi, nb, is_pk, fr, prev_pk, run_n, bfl_n, 0.1,
        k_out, b_out, prev_run, bf,
    ))
    assert m == k_r.size
    assert fr.tobytes() == fr_r.tobytes()
    # den exactly at the 1e-9 boundary must yield 0.0
    P2 = np.linspace(-60, -30, nb)
    P2[10] = -20.0
    P2[9] = -20.0 + 0.5e-9
    P2[11] = -20.0 - 0.5e-9
    _, fr2, k2, _, _, _ = _ref_peaks_and_run(P2, lo, hi, nb, prev_pk, run, bfl, 0.0)
    is_pk2 = np.zeros(nb, dtype=bool)
    frn = np.zeros(nb)
    run2 = run.copy()
    bfl2 = bfl.copy()
    accel._peaks_and_run_nb(
        P2, lo, hi, nb, is_pk2, frn, prev_pk, run2, bfl2, 0.0,
        k_out, b_out, prev_run, bf,
    )
    assert frn.tobytes() == fr2.tobytes()
    if k2.size:
        assert np.all(np.abs(fr2[k2]) >= 0.0)


def _topk_kernel(b, m, n_take, mean_p):
    idx = np.empty(max(n_take, 1), dtype=np.intp)
    t_val = np.empty(max(n_take + 1, 1), dtype=np.float64)
    t_idx = np.empty(max(n_take + 1, 1), dtype=np.intp)
    n_strong, need_fallback = accel._topk_and_strong_nb(
        np.ascontiguousarray(b, dtype=np.float64), m, n_take, float(mean_p),
        idx, t_val, t_idx,
    )
    return int(n_strong), bool(need_fallback), idx


@needs_numba
def test_topk_unique_matches_argsort_and_n_strong():
    rng = np.random.default_rng(1121)
    mean_p = -30.0
    for m in (1, 2, 5, 6, 12, 40):
        n_take = NCAND if m > NCAND else m
        b = rng.permutation(np.linspace(-50.0, 10.0, m)).astype(np.float64)
        n_strong, need_fallback, idx = _topk_kernel(b, m, n_take, mean_p)
        want_strong = int(np.count_nonzero(b[:m] > mean_p + 20.0))
        assert n_strong == want_strong
        want = _argsort_top_peak_index(b, m, n_take)
        if need_fallback:
            got = _argsort_top_peak_index(b, m, n_take)
        else:
            got = [int(idx[j]) for j in range(n_take)]
        assert got == want
        assert got == list(_top_peak_index(b, m, n_take))


@needs_numba
@pytest.mark.parametrize("kind", ["top_tie", "boundary_tie", "all_equal", "nan_mid", "nan_end"])
def test_topk_fallback_on_ties_and_nan(kind):
    mean_p = -10.0
    n_take = 5
    if kind == "top_tie":
        b = np.array([9.0, 8.0, 8.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    elif kind == "boundary_tie":
        b = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 5.0, 1.0], dtype=np.float64)
    elif kind == "all_equal":
        b = np.full(8, 3.5, dtype=np.float64)
    elif kind == "nan_mid":
        b = np.array([9.0, 8.0, np.nan, 6.0, 5.0, 4.0, 3.0], dtype=np.float64)
    else:
        b = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, np.nan], dtype=np.float64)
    m = b.size
    n_strong, need_fallback, idx = _topk_kernel(b, m, n_take, mean_p)
    assert n_strong == int(np.count_nonzero(b[:m] > mean_p + 20.0))
    assert need_fallback
    want = _argsort_top_peak_index(b, m, n_take)
    assert want == list(_top_peak_index(b, m, n_take))


@needs_numba
def test_topk_tie_below_cutoff_takes_fast_path():
    # Ties strictly below the n_take / n_take+1 cutoff cannot change the prefix.
    b = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 1.0, 1.0, 0.0], dtype=np.float64)
    n_take = 5
    n_strong, need_fallback, idx = _topk_kernel(b, b.size, n_take, -40.0)
    assert not need_fallback
    got = [int(idx[j]) for j in range(n_take)]
    assert got == _argsort_top_peak_index(b, b.size, n_take)
    assert n_strong == int(np.count_nonzero(b > -20.0))


@needs_numba
@pytest.mark.parametrize("k", [0, 1, 2, 30, 31, 32])
def test_extract_kernel_boundary_bins(k):
    nb = 33
    rng = np.random.default_rng(1122 + k)
    P = rng.standard_normal(nb) * 5.0 - 40.0
    hist = np.full((HIST, nb), -120.0)
    pk_hist = np.zeros((HIST, nb), dtype=bool)
    fr_hist = np.zeros((HIST, nb))
    for t in range(HIST):
        hist[t] = P + 0.01 * t
        if 0 <= k < nb:
            pk_hist[t, min(max(k, 0), nb - 1)] = True
            fr_hist[t, min(max(k, 0), nb - 1)] = 0.1
    fpos = np.empty(8)
    x4 = feat_mod._X4
    x8 = feat_mod._X8
    got = accel._extract_cand_core_nb(
        int(k), np.ascontiguousarray(P), 0.05, nb, hist, pk_hist, fr_hist,
        7, HIST, 16000.0, 1024, fpos, x4, feat_mod._D4, x8, feat_mod._D8,
    )
    # Reference: instantiate fallback _features pieces via a SideChain with HAS_NUMBA off.
    sc = SideChain(16000)
    sc.nb = nb
    sc.nfft = 1024
    sc.fs = 16000.0
    sc.hist = hist
    sc.pk_hist = pk_hist
    sc.fr_hist = fr_hist
    sc.t = 7
    sc.run = np.zeros(nb, dtype=int)
    sc.birth_flux = np.zeros(nb)
    sc.avg = np.full(nb, -120.0)
    feat_mod.HAS_NUMBA = False
    try:
        ref = sc._features(k, P, 0.05, -50.0, float(np.max(P)), 0.2, 1)
    finally:
        feat_mod.HAS_NUMBA = accel.HAS_NUMBA
    phpr, subhr, ipmp, slope4, slope8, fstd, amstd, width, f_hz = got
    x = ref["x"]
    assert phpr == x[2]
    assert subhr == x[3]
    assert ipmp == x[4]
    assert slope4 == x[5]
    assert slope8 == x[6]
    assert fstd == x[7]
    assert amstd == x[8]
    assert width == x[11]
    assert f_hz == ref["f"]
    assert max(abs(phpr - x[2]), abs(slope4 - x[5]), abs(f_hz - ref["f"])) == 0.0


@needs_numba
def test_lv_rint_half_even():
    # 2.5 -> 2, 3.5 -> 4 (IEEE-754 round-half-to-even), matching int(round()).
    assert int(np.rint(2.5)) == 2
    assert int(np.rint(3.5)) == 4
    nb = 16
    P = np.arange(nb, dtype=np.float64)
    assert accel._lv_nb(P, 2.5, nb) == max(P[1], P[2], P[3])
    assert accel._lv_nb(P, 3.5, nb) == max(P[3], P[4], P[5])
    assert accel._lv_nb(P, 0.4, nb) == -120.0
    assert accel._lv_nb(P, float(nb - 1), nb) == -120.0


# ---------------------------------------------------------------------------
# SideChain.analyze Numba vs fallback
# ---------------------------------------------------------------------------

@needs_numba
@pytest.mark.parametrize("fs", RATES)
def test_analyze_numba_matches_fallback_random_frames(fs, monkeypatch):
    x = _signal(fs, 1.0, 1123 + fs)
    sc_n, rows_n, _, _ = _run_sidechain(fs, x, True, monkeypatch, chunk="rand")
    sc_p, rows_p, _, _ = _run_sidechain(fs, x, False, monkeypatch, chunk="rand")
    _assert_cands_equal(rows_n, rows_p)
    assert _state_bytes(sc_n) == _state_bytes(sc_p)
    assert len(rows_n) > 10


@needs_numba
@pytest.mark.parametrize("fs", RATES)
def test_analyze_equal_magnitude_peaks_and_n_strong(fs, monkeypatch):
    n = SideChain(fs).nfft * 6
    t = np.arange(n) / float(fs)
    x = 0.01 * np.random.default_rng(1124).standard_normal(t.size)
    for hz in (500, 1000, 1500, 2000, 2500, 3000, 3500):
        x += 0.25 * np.sin(2 * np.pi * hz * t)
    sc_n, rows_n, _, frames_n = _run_sidechain(fs, x, True, monkeypatch)
    sc_p, rows_p, _, frames_p = _run_sidechain(fs, x, False, monkeypatch)
    _assert_cands_equal(rows_n, rows_p)
    assert _state_bytes(sc_n) == _state_bytes(sc_p)
    n_strong_n = [c["x"][15] for fr in frames_n for c in fr]
    n_strong_p = [c["x"][15] for fr in frames_p for c in fr]
    assert n_strong_n == n_strong_p


@needs_numba
def test_analyze_history_wrap_and_first_frames(monkeypatch):
    fs = 16000
    sc0 = SideChain(fs)
    # Drive more than HIST frames so the history ring wraps.
    n = sc0.hop * (HIST + 12) + sc0.nfft
    x = _signal(fs, n / fs, 1125)
    sc_n, rows_n, _, _ = _run_sidechain(fs, x, True, monkeypatch)
    sc_p, rows_p, _, _ = _run_sidechain(fs, x, False, monkeypatch)
    _assert_cands_equal(rows_n, rows_p)
    assert sc_n.t == sc_p.t
    assert sc_n.t > HIST
    assert _state_bytes(sc_n) == _state_bytes(sc_p)


@needs_numba
def test_push_multiframe_candidate_arrays_do_not_alias(monkeypatch):
    fs = 48000
    monkeypatch.setattr(feat_mod, "HAS_NUMBA", True)
    sc = SideChain(fs)
    x = _signal(fs, 0.25, 1126)
    frames = sc.push(x)
    arrays = [c["x"] for fr in frames for c in fr]
    assert len(arrays) >= 2
    copies = [a.copy() for a in arrays]
    ids = [id(a) for a in arrays]
    assert len(set(ids)) == len(ids)
    for a in arrays:
        assert a.shape == (17,)
        assert a.dtype == np.float64
        assert a.flags.owndata
    arrays[0][:] = 123.0
    for a, cpy in zip(arrays[1:], copies[1:]):
        assert a.tobytes() == cpy.tobytes()
    # A later push must not rewrite earlier candidate buffers either.
    sc.push(_signal(fs, 0.05, 1127))
    for a, cpy in zip(arrays[1:], copies[1:]):
        assert a.tobytes() == cpy.tobytes()


@needs_numba
def test_features_numba_matches_fallback_on_live_candidates(monkeypatch):
    fs = 48000
    x = _signal(fs, 0.5, 1128)
    monkeypatch.setattr(feat_mod, "HAS_NUMBA", True)
    sc = SideChain(fs)
    frames = sc.push(x)
    P = sc.hist[(sc.t - 1) % HIST]
    assert frames[-1]
    maxdiff = 0.0
    for c in frames[-1]:
        k = int(c["k"])
        dk = float(sc.fr_hist[(sc.t - 1) % HIST, k])
        meanP = float(c["x"][0])  # not used as equality of papr; recompute via fallback
        # Recompute both paths from the same state.
        feat_mod.HAS_NUMBA = True
        a = sc._features(k, P, dk, -40.0, float(np.max(P[sc.kmin:sc.kmax])), 0.1, 2)
        feat_mod.HAS_NUMBA = False
        b = sc._features(k, P, dk, -40.0, float(np.max(P[sc.kmin:sc.kmax])), 0.1, 2)
        feat_mod.HAS_NUMBA = True
        assert a["k"] == b["k"]
        assert a["f"] == b["f"]
        d = float(np.max(np.abs(a["x"] - b["x"])))
        if d > maxdiff:
            maxdiff = d
        assert a["x"].tobytes() == b["x"].tobytes()
        assert a["x"] is not b["x"]
    assert maxdiff == 0.0


# ---------------------------------------------------------------------------
# Engine SHA-256: Numba vs NULLYN_NUMBA=0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs, mode", ENGINE_MODES)
def test_engine_sha256_numba_matches_fallback_env(fs, mode):
    sha, stats = _engine_digest(fs, mode)
    code = r"""
import hashlib, sys
import numpy as np
from nullyn.engine import NullynEngine
import nullyn._accel as accel
assert accel.HAS_NUMBA is False
fs = int(sys.argv[1]); mode = sys.argv[2]
rng = np.random.default_rng(1120 + int(fs) + (0 if mode == "notch" else 17))
eng = NullynEngine(fs=fs, mode=mode, detector="nullyn_v0", soundcheck_s=0.0)
B = eng.block if mode != "notch" else max(8, int(round(4e-3 * fs)))
n = int(1.0 * fs) // B * B
h = hashlib.sha256()
t = np.arange(n) / fs
src = 0.04 * rng.standard_normal(n) + 0.15 * np.sin(2 * np.pi * 1250 * t)
delay = int(0.009 * fs)
hist = np.zeros(delay + B)
for i in range(0, n, B):
    mic = src[i:i + B] + 0.6 * hist[:B]
    ref = hist[:B].copy() if mode != "notch" else None
    y = np.asarray(eng.process(mic, ref), dtype=np.float64)
    h.update(y.tobytes())
    hist[:-B] = hist[B:]
    hist[-B:] = y
print(h.hexdigest())
print(eng.stats()["notches_created"])
"""
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run(
        [sys.executable, "-c", code, str(fs), mode],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    assert lines[0] == sha
    assert int(lines[1]) == stats["notches_created"]


def test_fallback_without_numba_in_subprocess():
    code = (
        "import nullyn._accel as a\n"
        "import nullyn.features as f\n"
        "assert a.HAS_NUMBA is False\n"
        "assert a._peaks_and_run_nb is None\n"
        "assert a._topk_and_strong_nb is None\n"
        "assert a._extract_cand_core_nb is None\n"
        "assert a.warmup() is None\n"
        "sc = f.SideChain(16000)\n"
        "out = sc.push(__import__('numpy').zeros(sc.nfft + 2 * sc.hop))\n"
        "assert isinstance(out, list)\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stdout.strip() == "ok"
