"""Scratch buffers in SideChain.analyze and ClosedLoopAFC._update_lpc (issue #82)."""
import tracemalloc

import numpy as np
import pytest

from nullyn.closedloop import ClosedLoopAFC
from nullyn.features import HIST, SideChain
import nullyn.features as feat_mod


def feat_flag():
    return feat_mod._FFT_OUT


def _peak_kib(fn):
    fn()  # warm
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    fn()
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return peak / 1024


@pytest.mark.parametrize("fs", [16000, 48000])
def test_analyze_spectrum_matches_reference_formula(fs):
    sc = SideChain(fs)
    rng = np.random.default_rng(5)
    n = fs
    t = np.arange(n) / fs
    x = 0.05 * rng.standard_normal(n) + 0.2 * np.sin(2 * np.pi * 1500 * t) * (t > 0.5)
    frames = 0
    for i in range(0, n - sc.hop, sc.hop):
        out = sc.push(x[i:i + sc.hop])
        if not out:
            continue
        frames += 1
        # buf still holds the window of the latest analysed frame
        X = np.fft.rfft(sc.buf * sc.win)
        ref = 10 * np.log10(np.abs(X) ** 2 + 1e-12)
        assert sc.hist[(sc.t - 1) % HIST].tobytes() == ref.tobytes()
    assert frames > 4


@pytest.mark.skipif(not feat_flag(), reason="numpy.fft out= needs NumPy 2.0")
def test_analyze_allocates_little():
    sc = SideChain(48000)
    rng = np.random.default_rng(1)
    for i in range(60):
        sc.push(0.05 * rng.standard_normal(768))
    peak = _peak_kib(sc.analyze)
    # about 111 KiB before issue #82
    # now about 74 (peak candidates and neighbour arrays remain)
    assert peak < 90, peak


@pytest.mark.parametrize("fs", [16000, 48000])
def test_lpc_ltp_buffers_match_reference_formulas(fs):
    afc = ClosedLoopAFC(fs=fs, detector=None, fallback=False)
    rng = np.random.default_rng(3)
    B = afc.B
    for _ in range(200):
        afc.process(0.05 * rng.standard_normal(B))
        afc.push_ref(0.05 * rng.standard_normal(B))
    w = np.multiply(afc.eh, afc.lpc_win, out=afc._lpc_w)
    assert w.tobytes() == (afc.eh * afc.lpc_win).tobytes()
    L = afc.corr_len + afc.lag_max - afc.lag_min
    seg = rng.standard_normal(L)
    sq_ref = np.concatenate([[0.0], np.cumsum(seg ** 2)])
    den_ref = (sq_ref[afc.corr_len:] - sq_ref[:-afc.corr_len])[::-1] + 1e-12
    sq = afc._ltp_sq
    np.cumsum(np.square(seg, out=afc._ltp_sq2), out=sq[1:])
    den = np.subtract(sq[afc.corr_len:], sq[:-afc.corr_len], out=afc._ltp_den)[::-1]
    den += 1e-12
    assert sq.tobytes() == sq_ref.tobytes()
    assert den.tobytes() == den_ref.tobytes()


def test_update_lpc_allocates_little():
    afc = ClosedLoopAFC(fs=48000, detector=None, fallback=False)
    rng = np.random.default_rng(4)
    B = afc.B
    for _ in range(200):
        afc.process(0.05 * rng.standard_normal(B))
        afc.push_ref(0.05 * rng.standard_normal(B))
    peak = _peak_kib(afc._update_lpc)
    # about 106 KiB before issue #82
    # now about 82 (the scipy.fft correlation temporary remains)
    assert peak < 95, peak
