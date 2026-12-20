"""Scratch buffers in SideChain._features and the peak interpolation (issue #96).

The reference is _features and the parabolic interpolation from 0.4.23, which
used fancy indexing, np.concatenate and fresh arrays for every candidate. The
scratch-buffer version must give the same candidates and state, bit for bit.
"""
import math
import tracemalloc

import numpy as np
import pytest

import nullyn.features as feat_mod
from nullyn.features import HIST, NCAND, SideChain
from test_analyze_inplace import _cands_bytes, _legacy_analyze, _signal


def _legacy_std(x):
    n = x.shape[0]
    d = x - x.sum() / n
    return math.sqrt((d * d).sum() / n)


def _legacy_features(self, k, P, dk, meanP, maxP, flux, n_strong):
    nb = self.nb

    def lv(j):
        j = int(round(j))
        if j < 1 or j >= nb - 1:
            return -120.0
        return P[j - 1:j + 2].max()

    neigh = np.concatenate((P[max(k - 8, 0):max(k - 3, 0)], P[k + 4:k + 9]))
    pnpr = P[k] - 10 * np.log10(np.mean(10 ** (neigh / 10)) + 1e-12)
    kf = k + dk
    phpr = P[k] - max(lv(2 * kf), lv(3 * kf), lv(4 * kf))
    subhr = P[k] - lv(0.5 * kf)
    idx = (self.t - feat_mod._J8) % HIST
    lo, hi = max(k - 1, 0), k + 2
    loc = self.hist[idx, lo:hi].max(axis=1)
    pk_rows = self.pk_hist[idx[:6], lo:hi]
    has_pk = pk_rows.any(axis=1)
    ipmp = np.count_nonzero(has_pk[:5]) / 5.0
    slope4 = float(feat_mod._X4 @ loc[3::-1]) / feat_mod._D4
    slope8 = float(feat_mod._X8 @ loc[::-1]) / feat_mod._D8
    if has_pk.any():
        rows = np.nonzero(has_pk)[0]
        j = lo + np.argmax(pk_rows[rows], axis=1)
        fpos = j + self.fr_hist[idx[rows], j]
    else:
        fpos = ()
    fstd = _legacy_std(fpos) if len(fpos) > 1 else 1.0
    amstd = _legacy_std(loc)
    thr = P[k] - 6
    l = k
    while l > 1 and P[l - 1] > thr and k - l < 10:
        l -= 1
    r = k
    while r < nb - 2 and P[r + 1] > thr and r - k < 10:
        r += 1
    width = float(r - l + 1)
    f_hz = kf * self.fs / self.nfft
    return dict(k=k, f=f_hz, x=np.array([
        P[k] - meanP, pnpr, phpr, subhr, ipmp, slope4, slope8, fstd, amstd,
        min(self.run[k], HIST), self.birth_flux[k], width, np.log2(f_hz / 1000),
        P[k] - self.avg[k], flux, n_strong, P[k] - maxP,
    ]))


class _LegacySideChain(SideChain):
    analyze = _legacy_analyze
    _features = _legacy_features


@pytest.mark.parametrize("fs", [16000, 44100, 48000])
@pytest.mark.parametrize("seed", [0, 1])
def test_scratch_features_match_legacy(fs, seed):
    new, old = SideChain(fs), _LegacySideChain(fs)
    x = _signal(fs, 2.5, seed)
    rng = np.random.default_rng(seed + 20)
    i = 0
    n_cands = 0
    while i < x.size:
        step = int(rng.integers(1, 3 * new.hop))
        fa, fb = new.push(x[i:i + step]), old.push(x[i:i + step])
        assert _cands_bytes(fa) == _cands_bytes(fb)
        n_cands += sum(len(f) for f in fa)
        i += step
    assert n_cands > 100
    # the history ring wrapped (HIST frames) at least once
    assert new.t > HIST
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()


@pytest.mark.parametrize("newest", range(HIST))
def test_history_window_matches_fancy_indexing_for_every_ring_position(newest):
    """Issue #104 replaced _gather8 with a scalar scan; the 8-row window is the same."""
    sc = SideChain(16000)
    rng = np.random.default_rng(newest)
    sc.hist[:] = rng.standard_normal(sc.hist.shape)
    sc.fr_hist[:] = rng.standard_normal(sc.fr_hist.shape)
    sc.pk_hist[:] = rng.random(sc.pk_hist.shape) < 0.3
    sc.t = newest
    idx = (newest - np.arange(8)) % HIST
    P = rng.standard_normal(sc.nb)
    for k in (0, 1, 5, sc.nb - 3, sc.nb - 2, sc.nb - 1):
        lo, hi = max(k - 1, 0), min(k + 2, sc.nb)
        loc = sc.hist[idx, lo:hi].max(axis=1)
        pk_rows = sc.pk_hist[idx[:6], lo:hi]
        has_pk = pk_rows.any(axis=1)
        got = sc._features(k, P, 0.0, float(P.mean()), float(P.max()), 0.1, 1)
        assert got["x"][4] == np.count_nonzero(has_pk[:5]) / 5.0
        # slope8 / amstd are functions of loc; rebuild them the 0.4.27 way
        slope8 = float(feat_mod._X8 @ loc[::-1]) / feat_mod._D8
        assert got["x"][6] == slope8
        nfp_pos = []
        if has_pk.any():
            rows = np.nonzero(has_pk)[0]
            j = lo + np.argmax(pk_rows[rows], axis=1)
            nfp_pos = j + sc.fr_hist[idx[rows], j]
        fstd = _legacy_std(nfp_pos) if len(nfp_pos) > 1 else 1.0
        amstd = _legacy_std(loc)
        assert got["x"][7] == fstd
        assert got["x"][8] == amstd


@pytest.mark.skipif(not feat_mod._FFT_OUT, reason="numpy.fft out= needs NumPy 2.0")
@pytest.mark.parametrize("fs", [16000, 48000])
def test_analyze_peak_allocation_is_below_0423(fs):
    sc = SideChain(fs)
    sc.push(_signal(fs, 1.0, 5))
    sc.analyze()  # warm
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    sc.analyze()
    peak = (tracemalloc.get_traced_memory()[1] - base) / 1024
    tracemalloc.stop()
    # 0.4.23: about 14.5 KiB per call; now about 10 KiB.
    assert peak < 13, peak
