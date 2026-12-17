"""Issue #98: in-place residual history and smaller ``_update_lpc`` temporaries.

Everything here is compared bit for bit with the 0.4.24 expressions.
"""
import tracemalloc

import numpy as np
import pytest
import scipy.fft as _sfft

import nullyn.closedloop.afc as afc_mod
from nullyn.closedloop.afc import _CASCADE_MIN_LAG, ClosedLoopAFC, levinson


def _afc(fs, **kw):
    base = dict(fs=fs, fallback=False, P=8, mu=0.02, soundcheck_s=0.0)
    base.update(kw)
    return ClosedLoopAFC(**base)


class Legacy0424(ClosedLoopAFC):
    """``_correlate_valid`` and ``_update_lpc`` copied verbatim from 0.4.24."""

    def _correlate_valid(self, seg, cur):
        if not self._ltp_use_fft:
            return np.correlate(seg, cur, "valid")
        nf = self._ltp_fft_n
        cur_rev = np.empty(len(cur), dtype=np.float64)  # 0.4.24: self._ltp_cur_rev (corr_len)
        np.copyto(cur_rev, cur[::-1])
        y = _sfft.irfft(_sfft.rfft(seg, nf) * _sfft.rfft(cur_rev, nf), nf)
        return y[len(cur) - 1:len(seg)]

    def _update_lpc(self):
        w = np.multiply(self.eh, self.lpc_win, out=self._lpc_w)
        n = len(w)
        rr = np.array([np.dot(w[:n - k], w[k:]) for k in range(self.ord + 1)])
        if rr[0] > 1e-12:
            rr = rr * self._lag_win
            rr[0] *= 1.0001
            try:
                a = levinson(rr)
                self.A = np.r_[1.0, a]
            except Exception:
                pass
            Af = self.A
            casc = None
            if self.ltp:
                res = np.convolve(self.eh, self.A, "valid")
                cur = res[-self.corr_len:]
                left = self.corr_len + self.lag_max
                right = self.lag_min
                if len(res) > left:
                    seg = res[-left:-right]
                    c = self._correlate_valid(seg, cur)[::-1]
                    sq = self._ltp_sq
                    np.cumsum(np.square(seg, out=self._ltp_sq2), out=sq[1:])
                    den = np.subtract(sq[self.corr_len:], sq[:-self.corr_len],
                                      out=self._ltp_den)[::-1]
                    den += 1e-12
                    n = min(len(c), len(den))
                    c, den = c[:n], den[:n]
                    sc_ = np.where(c > 0, c * c / den, 0.0)
                    j = int(np.argmax(sc_))
                    best = float(sc_[j])
                    T = self.lag_min + j
                    bt = float(c[j] / den[j])
                    if T and best / (np.dot(cur, cur) + 1e-12) > 0.2:
                        lt = np.zeros(T + 1)
                        lt[0] = 1.0
                        lt[T] = -min(bt, 1.0)
                        Af = np.convolve(self.A, lt)
                        if T >= _CASCADE_MIN_LAG:
                            casc = (self.A, T, -lt[T])
            self.Af = Af
            self._casc = casc


def _voiced(n, fs, rng, f0=180.0):
    """Pulse train (pitch f0) through a resonance, plus noise.

    The LPC residual keeps the pitch pulses, so the long-term predictor
    finds a lag and the LTP branch of ``_update_lpc`` runs.
    """
    x = np.zeros(n)
    period = fs / f0
    x[(np.arange(0.0, n, period)).astype(int)] = 1.0
    r, th = 0.97, 2 * np.pi * 700.0 / fs
    y = np.zeros(n)
    for i in range(n):
        y[i] = x[i] + (2 * r * np.cos(th) * y[i - 1] if i >= 1 else 0.0) - (r * r * y[i - 2] if i >= 2 else 0.0)
    y /= np.max(np.abs(y))
    return 0.05 * y + 1e-5 * rng.standard_normal(n)


@pytest.mark.parametrize("fs", [16000, 44100, 48000, 96000])
def test_eh_is_shifted_in_place(fs):
    afc = _afc(fs)
    B, win = afc.B, afc.win
    eh0 = afc.eh
    ref = afc.eh.copy()
    rng = np.random.default_rng(98)
    for k in range(3 * win // B + 5):
        afc.push_ref(rng.standard_normal(B) * 0.05)
        y = afc.process(rng.standard_normal(B) * 0.01)  # fallback=False: y == e
        ref = np.concatenate([ref[B:], y])
        assert afc.eh is eh0
        np.testing.assert_array_equal(afc.eh, ref)


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_correlate_valid_matches_0424_bit_for_bit(fs):
    afc = _afc(fs)
    assert afc._ltp_use_fft
    leg = Legacy0424(fs=fs, fallback=False, P=8, soundcheck_s=0.0)
    rng = np.random.default_rng(980)
    ns = afc.corr_len + afc.lag_max - afc.lag_min
    # Shorter and full-length segments in turn: the padding must be reset.
    for n in [ns, ns - 37, ns, afc.corr_len, ns]:
        seg = rng.standard_normal(n)
        cur = rng.standard_normal(afc.corr_len)
        got = afc._correlate_valid(seg, cur)
        assert got.tobytes() == leg._correlate_valid(seg, cur).tobytes()
        np.testing.assert_allclose(got, np.correlate(seg, cur, "valid"), rtol=0, atol=1e-11)
    np.testing.assert_array_equal(afc._ltp_seg_pad[ns:], 0.0)
    np.testing.assert_array_equal(afc._ltp_cur_pad[afc.corr_len:], 0.0)


def test_correlate_valid_other_shapes_use_0424_expression():
    afc = _afc(48000)
    leg = Legacy0424(fs=48000, fallback=False, P=8, soundcheck_s=0.0)
    rng = np.random.default_rng(981)
    for ns, nc in [(afc._ltp_fft_n + 5, afc.corr_len), (900, 300)]:
        seg = rng.standard_normal(ns)
        cur = rng.standard_normal(nc)
        assert afc._correlate_valid(seg, cur).tobytes() == leg._correlate_valid(seg, cur).tobytes()


@pytest.mark.parametrize("fs", [16000, 44100, 48000, 96000])
def test_update_lpc_matches_0424_bit_for_bit(fs):
    afc = _afc(fs)
    leg = Legacy0424(fs=fs, fallback=False, P=8, mu=0.02, soundcheck_s=0.0)
    rng = np.random.default_rng(982)
    n_casc = n_af = 0
    for k in range(40):
        eh = _voiced(afc.win, fs, rng, f0=120.0 + 7 * k) if k % 3 else rng.standard_normal(afc.win)
        afc.eh = eh.copy()
        leg.eh = eh.copy()
        afc._update_lpc()
        leg._update_lpc()
        assert afc.A.tobytes() == leg.A.tobytes()
        assert afc.Af.tobytes() == leg.Af.tobytes()
        if leg._casc is None:
            assert afc._casc is None
        else:
            assert afc._casc[0].tobytes() == leg._casc[0].tobytes()
            assert afc._casc[1:] == leg._casc[1:]
            n_casc += 1
        n_af += len(leg.Af) > len(leg.A)
    assert n_af > 0  # the long-term predictor was exercised
    if fs >= 44100:
        assert n_casc > 0  # and the sparse cascade (lag >= _CASCADE_MIN_LAG)


def test_update_lpc_short_window_keeps_full_convolution():
    # win - ord <= corr_len + lag_max: no LTP search, same as 0.4.24.
    afc = _afc(16000, lpc_win=256)
    leg = Legacy0424(fs=16000, fallback=False, P=8, soundcheck_s=0.0, lpc_win=256)
    assert len(afc.eh) - afc.ord <= afc.corr_len + afc.lag_max
    eh = _voiced(afc.win, 16000, np.random.default_rng(983))
    afc.eh, leg.eh = eh.copy(), eh.copy()
    afc._update_lpc()
    leg._update_lpc()
    assert afc.A.tobytes() == leg.A.tobytes() and afc.Af.tobytes() == leg.Af.tobytes()
    assert afc._casc is None and leg._casc is None


@pytest.mark.parametrize("fs", [16000, 48000])
@pytest.mark.parametrize("tracking", [False, True])
def test_whole_canceller_matches_0424(fs, tracking):
    kw = dict(fs=fs, fallback=True, P=8, mu=0.02, soundcheck_s=0.0, tracking=tracking)
    afc, leg = ClosedLoopAFC(**kw), Legacy0424(**kw)
    rng = np.random.default_rng(984)
    B = afc.B
    for k in range(120):
        r = _voiced(B, fs, rng)
        m = 0.5 * r + 0.01 * rng.standard_normal(B)
        afc.push_ref(r)
        leg.push_ref(r)
        assert afc.process(m).tobytes() == leg.process(m).tobytes()
    assert afc.eh.tobytes() == leg.eh.tobytes()


def test_update_lpc_allocation_bound_48k():
    afc = _afc(48000)
    eh = _voiced(afc.win, 48000, np.random.default_rng(985))
    afc.eh = eh
    for _ in range(3):  # warm-up (scipy.fft plan cache)
        afc._update_lpc()
    tracemalloc.start()
    try:
        peaks = []
        for _ in range(5):
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            afc._update_lpc()
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    # 0.4.24: ~82 KiB (two padded rfft copies, product, full residual).
    assert min(peaks) < 64 * 1024, peaks


@pytest.mark.skipif(not afc_mod._FFT_OUT, reason="numpy.fft out= needs NumPy 2.0: "
                    "with NumPy 1.x the adaptive filter's FFTs allocate ~100 KiB per block")
@pytest.mark.parametrize("fs, bound_kib", [(48000, 80), (16000, 24)])
def test_process_block_allocation_bound(fs, bound_kib):
    # Whole-block allocation peak, LPC blocks included (every 4th block).
    # This loop on 0.4.24: max 95.5 KiB at 48 kHz, 26.8 KiB at 16 kHz;
    # 0.4.25: 66.5 / 20.8 KiB (numpy 2.5.5, scipy 1.18.1).
    afc = _afc(fs, fallback=True)
    B = afc.B
    rng = np.random.default_rng(986)
    blocks = [(_voiced(B, fs, rng), 0.01 * rng.standard_normal(B)) for _ in range(48)]
    for r, n in blocks[:16]:  # warm-up (FFT plan caches, first LPC)
        afc.push_ref(r)
        afc.process(0.5 * r + n)
    peaks = []
    tracemalloc.start()
    try:
        for r, n in blocks[16:]:
            m = 0.5 * r + n
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            afc.push_ref(r)
            afc.process(m)
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    assert max(peaks) < bound_kib * 1024, [round(p / 1024, 1) for p in peaks]


def test_reset_keeps_padded_buffers_zero():
    afc = _afc(48000)
    afc._correlate_valid(np.ones(afc._ltp_fft_n - afc.corr_len), np.ones(afc.corr_len))
    afc.reset()
    np.testing.assert_array_equal(afc._ltp_seg_pad, 0.0)
    np.testing.assert_array_equal(afc._ltp_cur_pad, 0.0)
    assert afc._ltp_cur_rev.base is afc._ltp_cur_pad
    assert _afc(16000)._ltp_seg_pad is None
    assert afc_mod.ClosedLoopAFC is ClosedLoopAFC
