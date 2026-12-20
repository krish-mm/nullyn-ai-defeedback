"""Issue #104: SideChain._features scalar scan and analyze scratch / top-NCAND.

Compared bit for bit with the verbatim 0.4.27 methods. Allocation checks
compare against that baseline instead of pinning whole-call KiB ceilings,
so they stay valid on NumPy 1.24 / 2.2 / 2.5+ and under ``coverage run``.
"""
import hashlib
import math
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

import nullyn.features as feat_mod
import nullyn.notch as notch_mod
from nullyn.engine import NullynEngine
from nullyn.features import HIST, NCAND, SideChain

RATES = [16000, 44100, 48000]


def _legacy_std(x):
    n = x.shape[0]
    d = x - x.sum() / n
    np.multiply(d, d, out=d)
    return math.sqrt(d.sum() / n)


def _legacy_gather8(self, src, buf, newest, lo, hi):
    hi = min(hi, src.shape[1])
    out = buf[:, :hi - lo]
    n0 = min(newest + 1, 8)
    out[:n0] = src[newest::-1][:n0, lo:hi]
    if n0 < 8:
        out[n0:] = src[:HIST - (8 - n0) - 1:-1, lo:hi]
    return out


def _legacy_features(self, k, P, dk, meanP, maxP, flux, n_strong):
    """Verbatim 0.4.27 ``SideChain._features``."""
    nb = self.nb

    def lv(j):
        j = int(round(j))
        if j < 1 or j >= nb - 1:
            return -120.0
        return max(P[j - 1], P[j], P[j + 1])

    lo_n, hi_n = P[max(k - 8, 0):max(k - 3, 0)], P[k + 4:k + 9]
    n1 = lo_n.shape[0]
    neigh = self._neigh[:n1 + hi_n.shape[0]]
    neigh[:n1] = lo_n
    neigh[n1:] = hi_n
    np.divide(neigh, 10, out=neigh)
    np.power(10, neigh, out=neigh)
    pnpr = P[k] - 10 * np.log10(np.mean(neigh) + 1e-12)
    kf = k + dk
    phpr = P[k] - max(lv(2 * kf), lv(3 * kf), lv(4 * kf))
    subhr = P[k] - lv(0.5 * kf)
    lo, hi = max(k - 1, 0), k + 2
    newest = self.t % HIST
    loc_rows = _legacy_gather8(self, self.hist, self._h8, newest, lo, hi)
    pk_rows = _legacy_gather8(self, self.pk_hist, self._p8, newest, lo, hi)[:6]
    loc = loc_rows.max(axis=1)
    has_pk = pk_rows.any(axis=1)
    ipmp = np.count_nonzero(has_pk[:5]) / 5.0
    slope4 = float(feat_mod._X4 @ loc[3::-1]) / feat_mod._D4
    slope8 = float(feat_mod._X8 @ loc[::-1]) / feat_mod._D8
    nfp = 0
    if has_pk.any():
        fr_rows = _legacy_gather8(self, self.fr_hist, self._f8, newest, lo, hi)
        fpos = self._fpos
        for r in np.flatnonzero(has_pk).tolist():
            c = int(pk_rows[r].argmax())
            fpos[nfp] = (lo + c) + fr_rows[r, c]
            nfp += 1
    fpos = self._fpos[:nfp]
    fstd = _legacy_std(fpos) if nfp > 1 else 1.0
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


def _legacy_analyze(self):
    """Verbatim 0.4.27 ``SideChain.analyze``."""
    np.multiply(self.buf, self.win, out=self._wbuf)
    if feat_mod._FFT_OUT:
        X = np.fft.rfft(self._wbuf, out=self._Xbuf)
    else:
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
    mid = is_pk[lo:hi + 1]
    ge = self._ge[:mid.size]
    np.greater(seg[1:-1], seg[:-2], out=mid)
    np.greater_equal(seg[1:-1], seg[2:], out=ge)
    np.logical_and(mid, ge, out=mid)
    d = self.fr_hist[i]
    d[:] = 0.0
    k = np.nonzero(is_pk)[0]
    if len(k):
        m = len(k)
        a, b, c = P[k - 1], P[k], P[k + 1]
        den = self._s1[:m]
        np.multiply(b, 2, out=den)
        np.subtract(a, den, out=den)
        np.add(den, c, out=den)
        np.subtract(a, c, out=a)
        np.multiply(a, 0.5, out=a)
        np.divide(a, den, out=a)
        small = self._sb[:m]
        np.abs(den, out=den)
        np.greater(den, 1e-9, out=small)
        np.logical_not(small, out=small)
        np.putmask(a, small, 0.0)
        d[k] = a
        del a, c
    prev_pk = self.pk_hist[(self.t - 1) % HIST]
    near_prev = self._neighbors_or(prev_pk)
    prev_run = self._neighbors_max(self.run, self._pad_int, self._prev_run)
    bf = self._neighbors_max(self.birth_flux, self._pad_f, self._bf)
    run = self.run
    cont_prev = self._cont_prev
    np.logical_and(is_pk, near_prev, out=cont_prev)
    run.fill(0)
    np.copyto(run, 1, where=is_pk)
    np.add(prev_run, 1, out=run, where=cont_prev)
    born = self._born
    np.equal(run, 1, out=born)
    np.logical_and(born, is_pk, out=born)
    cont = self._cont
    np.logical_not(born, out=cont)
    np.logical_and(cont, is_pk, out=cont)
    bfl = self.birth_flux
    bfl.fill(0.0)
    np.copyto(bfl, bf, where=cont)
    np.copyto(bfl, flux, where=born)
    pw = tmp[:hi - lo]
    np.divide(P[lo:hi], 10, out=pw)
    np.power(10, pw, out=pw)
    meanP = 10 * np.log10(np.mean(pw) + 1e-12)
    maxP = np.max(P[lo:hi])
    cands = []
    if len(k):
        order = k[np.argsort(b)[::-1]][:NCAND]
        n_strong = int(np.sum(b > meanP + 20))
        for kk in order:
            if P[kk] < meanP + 6:
                continue
            cands.append(self._features(kk, P, d[kk], meanP, maxP, flux, n_strong))
    if self.t:
        self.avg *= 0.94
        np.multiply(P, 0.06, out=tmp)
        self.avg += tmp
    else:
        np.copyto(self.avg, P)
    self.t += 1
    return cands


class Legacy0427(SideChain):
    """``analyze`` and ``_features`` copied from 0.4.27."""

    def __init__(self, fs=16000, fmax=None):
        super().__init__(fs, fmax)
        self._h8 = np.empty((8, 3))
        self._f8 = np.empty((8, 3))
        self._p8 = np.empty((8, 3), dtype=bool)

    analyze = _legacy_analyze
    _features = _legacy_features


def _signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.4, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    x[n // 3:n // 3 + fs // 10] += 0.5 * rng.standard_normal(fs // 10)
    return x


def _cands_bytes(frames):
    return [[{key: np.asarray(v).tobytes() for key, v in c.items()} for c in fr]
            for fr in frames]


def _assert_feat(a, b):
    assert a["k"] == b["k"]
    assert np.float64(a["f"]).tobytes() == np.float64(b["f"]).tobytes()
    assert a["x"].tobytes() == b["x"].tobytes()


def _peak_bytes(fn, n=8):
    fn()
    peaks = []
    tracemalloc.start()
    try:
        for _ in range(n):
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            fn()
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    return peaks


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("seed", [0, 1])
def test_analyze_and_features_match_v0427(fs, seed):
    new, old = SideChain(fs), Legacy0427(fs)
    x = _signal(fs, 2.5, seed)
    rng = np.random.default_rng(seed + 40)
    i = 0
    n_cands = 0
    while i < x.size:
        step = int(rng.integers(1, 3 * new.hop))
        fa, fb = new.push(x[i:i + step]), old.push(x[i:i + step])
        assert _cands_bytes(fa) == _cands_bytes(fb)
        n_cands += sum(len(f) for f in fa)
        i += step
        assert new.run.tobytes() == old.run.tobytes()
        assert new.birth_flux.tobytes() == old.birth_flux.tobytes()
        assert new.avg.tobytes() == old.avg.tobytes()
    assert n_cands > 100
    assert new.t > HIST
    assert new.hist.tobytes() == old.hist.tobytes()
    assert new.pk_hist.tobytes() == old.pk_hist.tobytes()
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()
    assert new.flux_hist.tobytes() == old.flux_hist.tobytes()


@pytest.mark.parametrize("fs", [16000, 48000])
@pytest.mark.parametrize("t", [0, 1, 3, 7, 8, 63, 64, 65, 127])
def test_features_match_v0427_at_boundary_bins_and_wrap(fs, t):
    new, old = SideChain(fs), Legacy0427(fs)
    x = _signal(fs, 1.2, fs + t)
    new.push(x)
    old.push(x)
    P = new.hist[(new.t - 1) % HIST].copy()
    new.t = old.t = t
    meanP = float(np.mean(P[new.kmin:new.kmax]))
    maxP = float(np.max(P[new.kmin:new.kmax]))
    ks = [0, 1, 2, new.kmin, new.kmin + 1, new.kmax, new.nb - 3, new.nb - 2, new.nb - 1]
    for k in ks:
        for dk in (0.0, 0.25, -0.4, 1.5):
            a = new._features(k, P, dk, meanP, maxP, 0.3, 2)
            b = old._features(k, P, dk, meanP, maxP, 0.3, 2)
            _assert_feat(a, b)


@pytest.mark.parametrize("nfp_rows", [(), (0,), (0, 2), (1, 3, 5), (0, 1, 2, 3, 4, 5)])
def test_features_match_v0427_nfp_cases(nfp_rows):
    new, old = SideChain(16000), Legacy0427(16000)
    rng = np.random.default_rng(1040 + len(nfp_rows))
    new.hist[:] = old.hist[:] = -90.0 + rng.random(new.hist.shape) * 40.0
    new.fr_hist[:] = old.fr_hist[:] = rng.uniform(-0.4, 0.4, new.fr_hist.shape)
    new.pk_hist[:] = old.pk_hist[:] = False
    new.t = old.t = 20
    k = 40
    newest = new.t % HIST
    for r in nfp_rows:
        ii = (newest - r) % HIST
        new.pk_hist[ii, k] = old.pk_hist[ii, k] = True
    P = rng.standard_normal(new.nb)
    a = new._features(k, P, 0.1, -40.0, -5.0, 0.2, 1)
    b = old._features(k, P, 0.1, -40.0, -5.0, 0.2, 1)
    _assert_feat(a, b)
    if len(nfp_rows) <= 1:
        assert a["x"][7] == 1.0
    else:
        assert a["x"][7] != 1.0


def test_features_argmax_picks_first_true_neighbour():
    new, old = SideChain(16000), Legacy0427(16000)
    rng = np.random.default_rng(1041)
    new.hist[:] = old.hist[:] = rng.standard_normal(new.hist.shape)
    new.fr_hist[:] = old.fr_hist[:] = rng.uniform(-0.5, 0.5, new.fr_hist.shape)
    new.pk_hist[:] = old.pk_hist[:] = False
    new.t = old.t = 9
    k = 50
    newest = new.t % HIST
    # Two True bins in the 3-bin window: argmax must take the left one.
    new.pk_hist[newest, k - 1] = old.pk_hist[newest, k - 1] = True
    new.pk_hist[newest, k + 1] = old.pk_hist[newest, k + 1] = True
    P = rng.standard_normal(new.nb)
    _assert_feat(new._features(k, P, 0.0, -30.0, 0.0, 0.1, 0),
                 old._features(k, P, 0.0, -30.0, 0.0, 0.1, 0))


def test_top_ncand_order_matches_argsort_reverse_with_ties():
    rng = np.random.default_rng(1042)
    mismatches = 0
    for trial in range(400):
        m = int(rng.integers(1, 90))
        b = rng.standard_normal(m)
        if trial % 2 == 0:
            b[rng.integers(0, m, size=min(12, m))] = 1.25
        k = np.arange(20, 20 + m, dtype=np.intp)
        want = k[np.argsort(b)[::-1]][:NCAND]
        order = np.argsort(b)
        n_take = NCAND if m > NCAND else m
        got = np.array([k[order[m - 1 - t]] for t in range(n_take)], dtype=k.dtype)
        if want.tobytes() != got.tobytes():
            mismatches += 1
    assert mismatches == 0


def test_analyze_equal_magnitude_peaks_keep_v0427_candidate_order():
    """Drive analyze with a flat spectrum so many peaks share a magnitude."""
    new, old = SideChain(16000), Legacy0427(16000)
    n = new.nfft
    # Equal-amplitude bin-centred tones plus a floor: several peaks tie.
    t = np.arange(4 * n) / 16000.0
    x = 0.01 * np.random.default_rng(1043).standard_normal(t.size)
    for hz in (500, 1000, 1500, 2000, 2500, 3000, 3500):
        x += 0.2 * np.sin(2 * np.pi * hz * t)
    fa, fb = new.push(x), old.push(x)
    assert _cands_bytes(fa) == _cands_bytes(fb)
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()


def _engine_digest(fs, mode, seconds=1.0, seed=1044):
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
        y = eng.process(mic, ref)
        h.update(np.asarray(y, dtype=np.float64).tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest(), eng.stats()


@pytest.mark.parametrize("fs, mode", [
    (48000, "closedloop"),
    (16000, "closedloop"),
    (48000, "notch"),
])
def test_engine_sha256_matches_v0427(fs, mode, monkeypatch):
    monkeypatch.setattr(notch_mod, "SideChain", Legacy0427)
    old_sha, old_stats = _engine_digest(fs, mode)
    monkeypatch.setattr(notch_mod, "SideChain", SideChain)
    new_sha, new_stats = _engine_digest(fs, mode)
    assert new_sha == old_sha
    assert new_stats["notches_created"] == old_stats["notches_created"]


def _bench_digest(fs, mode, scenario, seconds=2.0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_latency as bl
    walking, gain_db, delay_ms, rt60 = bl.SCENARIOS[scenario]
    rng = np.random.default_rng(bl.SEED + sum(map(ord, scenario)))
    eng = NullynEngine(fs=fs, mode=mode, detector="nullyn_v0", soundcheck_s=0.0)
    B = eng.block if mode != "notch" else max(8, int(round(4e-3 * fs)))
    n = int(seconds * fs) // B * B
    src = bl._speechlike(n, fs, rng)
    h0 = bl._room_ir(fs, rng, delay_ms, rt60)
    h1 = bl._room_ir(fs, rng, delay_ms * 0.6, rt60) * (2.0 if walking else 1.0)
    K = 10 ** ((bl._msg0_db(h0) + gain_db) / 20)
    L = len(h0)
    spk = np.zeros(n + L)
    h = hashlib.sha256()
    for i in range(0, n, B):
        a = min(1.0, i / n * 2) if walking else 0.0
        seg = spk[max(0, i - L + 1):i + B]
        fb0 = np.convolve(seg, h0, "full")[len(seg) - B:len(seg)] if len(seg) >= B else np.zeros(B)
        if walking:
            fb1 = np.convolve(seg, h1, "full")[len(seg) - B:len(seg)] if len(seg) >= B else np.zeros(B)
            fb = (1 - a) * fb0 + a * fb1
        else:
            fb = fb0
        mic = src[i:i + B] + fb
        ref = spk[i - B:i] if (mode != "notch" and i >= B) else (np.zeros(B) if mode != "notch" else None)
        y = eng.process(mic, ref)
        h.update(np.asarray(y, dtype=np.float64).tobytes())
        m = K * y
        spk[i:i + B] = 4.0 * np.tanh(m / 4.0)
    return h.hexdigest()


@pytest.mark.parametrize("fs, mode", [
    (48000, "closedloop"),
    (16000, "closedloop"),
    (48000, "notch"),
])
@pytest.mark.parametrize("scenario", ["static_low", "static_hi", "walking_low", "walking_hi"])
def test_bench_latency_sha256_matches_v0427(fs, mode, scenario, monkeypatch):
    monkeypatch.setattr(notch_mod, "SideChain", Legacy0427)
    old_sha = _bench_digest(fs, mode, scenario, seconds=2.0)
    monkeypatch.setattr(notch_mod, "SideChain", SideChain)
    new_sha = _bench_digest(fs, mode, scenario, seconds=2.0)
    assert new_sha == old_sha


def test_unused_gather_scratch_is_gone():
    sc = SideChain(16000)
    assert not hasattr(sc, "_h8")
    assert not hasattr(sc, "_f8")
    assert not hasattr(sc, "_p8")
    assert not hasattr(sc, "_gather8")
    assert sc._pb.shape == (sc.nb,)
    assert sc._km1.dtype == np.intp


@pytest.mark.parametrize("fs", [16000, 48000])
def test_features_allocation_below_v0427(fs):
    new, old = SideChain(fs), Legacy0427(fs)
    x = _signal(fs, 1.0, 5)
    frames_n = new.push(x)
    old.push(x)
    P = new.hist[(new.t - 1) % HIST]
    k = frames_n[-1][0]["k"]
    meanP = float(np.mean(P[new.kmin:new.kmax]))
    maxP = float(np.max(P[new.kmin:new.kmax]))

    def run_new():
        new._features(k, P, 0.0, meanP, maxP, 0.1, 1)

    def run_old():
        old._features(k, P, 0.0, meanP, maxP, 0.1, 1)

    new_peaks = _peak_bytes(run_new, n=12)
    old_peaks = _peak_bytes(run_old, n=12)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    assert np.median(new_peaks) < np.median(old_peaks), shown


@pytest.mark.parametrize("fs", [16000, 48000])
def test_analyze_allocation_below_v0427(fs):
    new, old = SideChain(fs), Legacy0427(fs)
    x = _signal(fs, 1.0, 6)
    new.push(x)
    old.push(x)
    hop = new.hop

    def run_new():
        new.push(x[:hop])
        new.analyze()

    def run_old():
        old.push(x[:hop])
        old.analyze()

    new_peaks = _peak_bytes(run_new, n=10)
    old_peaks = _peak_bytes(run_old, n=10)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    # NumPy 1.x still allocates the rfft output, which is the peak for both
    # paths; the scratch interpolation still has to stay at or under 0.4.27.
    if feat_mod._FFT_OUT:
        assert np.median(new_peaks) < np.median(old_peaks), shown
    else:
        assert np.median(new_peaks) <= np.median(old_peaks), shown
