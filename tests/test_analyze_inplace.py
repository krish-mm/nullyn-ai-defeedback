"""In-place peak mask, run, birth_flux and avg updates in SideChain.analyze (issue #94).

The reference below is SideChain.analyze from 0.4.22, which rebuilt these
arrays with np.where and fresh expressions on every frame. The in-place
version must give the same candidates and the same state, bit for bit.
"""
import tracemalloc

import numpy as np
import pytest

import nullyn.features as feat_mod
from nullyn.features import HIST, NCAND, SideChain


def _legacy_analyze(self):
    np.multiply(self.buf, self.win, out=self._wbuf)
    X = np.fft.rfft(self._wbuf)
    P = self._Pbuf
    np.abs(X, out=P)
    np.square(P, out=P)
    P += 1e-12
    np.log10(P, out=P)
    P *= 10
    prev = self.hist[(self.t - 1) % HIST]
    tmp = self._tmp
    np.subtract(P, prev, out=tmp)
    np.maximum(tmp, 0, out=tmp)
    flux = float(np.mean(tmp[self.kmin:self.kmax]))
    i = self.t % HIST
    self.hist[i] = P
    self.flux_hist[i] = flux
    lo, hi = self.kmin, self.kmax
    seg = P[lo - 1:hi + 2]
    is_pk = self.pk_hist[i]
    is_pk[:] = False
    is_pk[lo:hi + 1] = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])
    d = self.fr_hist[i]
    d[:] = 0.0
    k = np.nonzero(is_pk)[0]
    if len(k):
        a, b, c = P[k - 1], P[k], P[k + 1]
        den = a - 2 * b + c
        d[k] = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    prev_pk = self.pk_hist[(self.t - 1) % HIST]
    near_prev = self._neighbors_or(prev_pk)
    prev_run = self._neighbors_max(self.run, self._pad_int, self._prev_run)
    newrun = np.where(is_pk & near_prev, prev_run + 1, np.where(is_pk, 1, 0))
    born = is_pk & (newrun == 1)
    cont = is_pk & ~born
    bf = self._neighbors_max(self.birth_flux, self._pad_f, self._bf)
    self.birth_flux = np.where(born, flux, np.where(cont, bf, 0.0))
    self.run = newrun
    pw = tmp[:hi - lo]
    np.divide(P[lo:hi], 10, out=pw)
    np.power(10, pw, out=pw)
    meanP = 10 * np.log10(np.mean(pw) + 1e-12)
    maxP = np.max(P[lo:hi])
    cands = []
    if len(k):
        order = k[np.argsort(P[k])[::-1]][:NCAND]
        n_strong = int(np.sum(P[k] > meanP + 20))
        for kk in order:
            if P[kk] < meanP + 6:
                continue
            cands.append(self._features(kk, P, d[kk], meanP, maxP, flux, n_strong))
    self.avg = 0.94 * self.avg + 0.06 * P if self.t else P.copy()
    self.t += 1
    return cands


class _LegacySideChain(SideChain):
    analyze = _legacy_analyze


def _signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    # A growing tone that starts mid-way, a steady tone that drifts, a burst
    # and noise: peaks are born, continue, move by one bin and die.
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.4, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    x[n // 3:n // 3 + fs // 10] += 0.5 * rng.standard_normal(fs // 10)
    return x


def _cands_bytes(frames):
    return [[{key: np.asarray(v).tobytes() for key, v in c.items()} for c in fr]
            for fr in frames]


@pytest.mark.parametrize("fs", [16000, 44100, 48000])
@pytest.mark.parametrize("seed", [0, 1])
def test_inplace_matches_legacy_expressions(fs, seed):
    new, old = SideChain(fs), _LegacySideChain(fs)
    x = _signal(fs, 2.0, seed)
    rng = np.random.default_rng(seed + 10)
    i = 0
    n_frames = n_cands = 0
    while i < x.size:
        step = int(rng.integers(1, 3 * new.hop))
        fa, fb = new.push(x[i:i + step]), old.push(x[i:i + step])
        assert _cands_bytes(fa) == _cands_bytes(fb)
        n_frames += len(fa)
        n_cands += sum(len(f) for f in fa)
        i += step
        assert new.run.tobytes() == old.run.tobytes()
        assert new.birth_flux.tobytes() == old.birth_flux.tobytes()
        assert new.avg.tobytes() == old.avg.tobytes()
    assert new.pk_hist.tobytes() == old.pk_hist.tobytes()
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()
    assert n_frames > 30 and n_cands > 30
    assert new.run.max() > 10  # long-lived peaks were tracked


def test_state_arrays_are_updated_in_place():
    sc = SideChain(48000)
    run, bfl, avg = sc.run, sc.birth_flux, sc.avg
    sc.push(_signal(48000, 0.5, 3))
    assert sc.run is run and sc.birth_flux is bfl and sc.avg is avg
    assert sc.run.dtype == np.zeros(1, dtype=int).dtype
    sc.reset()
    assert sc.run is run and not sc.run.any() and (sc.avg == -120.0).all()


def test_reset_then_first_frame_copies_spectrum_into_avg():
    sc = SideChain(16000)
    sc.push(_signal(16000, 0.5, 4))
    sc.reset()
    sc.push(np.zeros(sc.hop - 1))
    assert sc.t == 0
    sc.push(0.1 * np.ones(1))
    assert sc.t == 1
    assert sc.avg.tobytes() == sc.hist[0].tobytes()


@pytest.mark.skipif(not feat_mod._FFT_OUT, reason="numpy.fft out= needs NumPy 2.0")
@pytest.mark.parametrize("fs", [16000, 48000])
def test_analyze_peak_allocation(fs):
    sc = SideChain(fs)
    x = _signal(fs, 1.0, 5)
    sc.push(x)
    sc.analyze()  # warm
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    sc.analyze()
    peak = (tracemalloc.get_traced_memory()[1] - base) / 1024
    tracemalloc.stop()
    # 0.4.22: about 73 KiB at 48 kHz and 31 KiB at 16 kHz; now about 15 KiB
    # (per-candidate feature arrays remain).
    assert peak < 30, peak
