"""Persistent FFT buffers in the canceller give identical values (issue #75)."""
import numpy as np
import pytest

import nullyn.closedloop.afc as afc_mod
from nullyn.closedloop import ClosedLoopAFC

needs_out = pytest.mark.skipif(
    not afc_mod._FFT_OUT, reason="numpy.fft out= needs NumPy 2.0")


def _make(fs, flag, monkeypatch, **kw):
    monkeypatch.setattr(afc_mod, "_FFT_OUT", flag)
    return ClosedLoopAFC(fs=fs, detector=None, fallback=False, **kw)


def _stream(fs, blocks, seed=0):
    rng = np.random.default_rng(seed)
    B = afc_mod.afc_block_size(fs)
    mic = 0.05 * rng.standard_normal((blocks, B))
    # a delayed, filtered copy of the reference leaks into the mic so the
    # filters really adapt (and the fast filter, LPC and LTP paths run)
    ref = 0.05 * rng.standard_normal((blocks, B))
    mic[2:] += 0.5 * ref[:-2]
    return mic, ref


@needs_out
@pytest.mark.parametrize("fs,tracking", [(16000, True), (16000, False), (48000, True)])
def test_buffered_path_is_bit_identical_to_allocating_path(fs, tracking, monkeypatch):
    new = _make(fs, True, monkeypatch, tracking=tracking, soundcheck_s=0.2)
    old = _make(fs, False, monkeypatch, tracking=tracking, soundcheck_s=0.2)
    assert new._fft_out and not old._fft_out
    mic, ref = _stream(fs, 260)
    for i in range(len(mic)):
        a = new.process(mic[i])
        b = old.process(mic[i])
        assert a.tobytes() == b.tobytes(), f"output differs at block {i}"
        new.push_ref(ref[i])
        old.push_ref(ref[i])
    assert new.W.tobytes() == old.W.tobytes()
    assert new.W_fast.tobytes() == old.W_fast.tobytes()


@needs_out
def test_yhat_matches_the_reference_formula(monkeypatch):
    afc = _make(16000, True, monkeypatch)
    mic, ref = _stream(16000, 80, seed=4)
    for i in range(80):
        afc.process(mic[i])
        afc.push_ref(ref[i])
    B = afc.B
    for W in (afc.W, afc.W_fast):
        want = np.fft.irfft(np.sum(afc.X * W, axis=0), n=2 * B)[B:]
        assert afc._yhat(W).tobytes() == want.tobytes()


@needs_out
def test_adapt_leaves_no_large_temporaries():
    import tracemalloc
    afc = ClosedLoopAFC(fs=48000, detector=None, fallback=False)
    rng = np.random.default_rng(1)
    B = afc.B
    for _ in range(130):
        afc.process(0.05 * rng.standard_normal(B))
        afc.push_ref(0.05 * rng.standard_normal(B))
    tracemalloc.start()
    peaks = []
    for _ in range(12):
        x = 0.05 * rng.standard_normal(B)
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        afc.process(x)
        peaks.append(tracemalloc.get_traced_memory()[1] - base)
        afc.push_ref(0.05 * rng.standard_normal(B))
    tracemalloc.stop()
    # Measured 158 KiB with the persistent buffers, 414 KiB before (#75).
    assert max(peaks) < 300 * 1024, [p // 1024 for p in peaks]


def test_reset_keeps_buffers_usable(monkeypatch):
    afc = _make(16000, afc_mod._FFT_OUT, monkeypatch)
    mic, ref = _stream(16000, 40)
    for i in range(40):
        afc.process(mic[i])
        afc.push_ref(ref[i])
    afc.reset()
    afc2 = _make(16000, afc_mod._FFT_OUT, monkeypatch)
    for i in range(40):
        a = afc.process(mic[i]); afc.push_ref(ref[i])
        b = afc2.process(mic[i]); afc2.push_ref(ref[i])
        assert a.tobytes() == b.tobytes()


@needs_out
def test_adapt_broadcast_multiply_matches_reference_and_allocates_little():
    """``vt[0:1]`` broadcast gives the same G as ``(E / nrm)[None, :]`` (issue #114)."""
    import tracemalloc
    afc = ClosedLoopAFC(fs=48000, detector=None, fallback=False)
    rng = np.random.default_rng(2)
    B = afc.B
    for _ in range(130):
        afc.process(0.05 * rng.standard_normal(B))
        afc.push_ref(0.05 * rng.standard_normal(B))
    cXs, nrm = afc._adapt_shared()
    E = np.fft.rfft(np.r_[np.zeros(B), 0.05 * rng.standard_normal(B)])
    want = np.multiply(cXs, (E / nrm)[None, :])
    vt = afc._vt
    np.divide(E, nrm, out=vt[0])
    assert np.multiply(cXs, vt[0:1]).tobytes() == want.tobytes()
    e = 0.05 * rng.standard_normal(B)
    afc._adapt(afc.W, afc.mu, e, afc.eh_w, (cXs, nrm))  # warm
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    afc._adapt(afc.W, afc.mu, e, afc.eh_w, (cXs, nrm))
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    # Broadcast iterator is ~128 KiB at 48 kHz (issue #114); 0.4.32 tiled path was ~14 KiB.
    assert peak < 160 * 1024, peak // 1024
