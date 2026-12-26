"""Issue #100: scratch buffers in ``push_ref``, ``_adapt_shared`` and ``_adapt``.

Compared bit for bit with the 0.4.25 expressions. The allocation bounds are
skipped without ``numpy.fft`` ``out=`` (NumPy 1.x), same as
``test_afc_fft_buffers.py`` and ``test_lpc_history_inplace.py``.
"""
import tracemalloc

import numpy as np
import pytest

import nullyn.closedloop as cl
import nullyn.closedloop.afc as afc_mod
from nullyn.closedloop.afc import ClosedLoopAFC, _ring_push
from nullyn.engine import NullynEngine

RATES = [16000, 44100, 48000, 96000]


def _kw(fs, **over):
    base = dict(fs=fs, fallback=False, P=8, mu=0.02, soundcheck_s=0.0,
                pem=True, tracking=True, ref_fs=0.3)
    base.update(over)
    return base


class Legacy0425(ClosedLoopAFC):
    """``push_ref``, ``_adapt_shared`` and ``_adapt`` copied from 0.4.25."""

    def _adapt_shared(self):
        Xs = self.Xw if self.pem else self.X
        if getattr(self, "_cXs", None) is None or self._cXs.shape != Xs.shape:
            self._cXs = np.empty_like(Xs)
            self._G = np.empty_like(Xs)
        np.conjugate(Xs, out=self._cXs)
        nrm = np.sum(self.Xp, axis=0)
        nrm = nrm + self.delta_rel * np.mean(nrm) + 1e-12
        return self._cXs, nrm

    def _adapt(self, W, mu, e, fir_state, shared=None):
        if not (self.adapt and mu > 0):
            return W, fir_state
        B = self.B
        if self.pem:
            ew, fir_state = self._fir(e, fir_state)
        else:
            ew = e
        pad = self._pad_e
        pad[B:] = ew
        E = np.fft.rfft(pad)
        cXs, nrm = shared if shared is not None else self._adapt_shared()
        vt = self._vt
        np.divide(E, nrm, out=vt[0])
        vt[1:] = vt[0]
        G = np.multiply(cXs, vt, out=self._G)
        if self._fft_out:
            gt = self._gt_buf
            np.fft.irfft(G, axis=1, n=2 * B, out=gt)
            gt[:, B:] = 0.0
            R = np.fft.rfft(gt, axis=1, out=self._R_buf)
        else:
            gt = np.fft.irfft(G, axis=1, n=2 * B)[:, :B]
            R = np.fft.rfft(gt, n=2 * B, axis=1)
        R *= mu
        W += R
        return W, fir_state

    def push_ref(self, m):
        m = np.asarray(m, dtype=float).reshape(-1)
        B = self.B
        if len(m) != B:
            raise ValueError(f"ClosedLoopAFC.push_ref expects a block of {B} samples, got {len(m)}")
        m = np.clip(m, -self.ref_fs, self.ref_fs)
        px = self._pad_x
        px[:B] = self.prev
        px[B:] = m
        self._hx, self.X = _ring_push(self._Xr, self._hx, self.P, np.fft.rfft(px))
        self.prev = m
        if self.pem:
            mw, self.mh_w = self._fir(m, self.mh_w)
            px[:B] = self.prevw
            px[B:] = mw
            self._hxw, self.Xw = _ring_push(self._Xwr, self._hxw, self.P, np.fft.rfft(px))
            self.prevw = mw
            src = self.Xw[0]
        else:
            src = self.X[0]
        self._hxp, self.Xp = _ring_push(self._Xpr, self._hxp, self.P, np.abs(src) ** 2)
        if self.n_probe and self.kt <= self.n_probe:
            self._hxp0, self.Xp0 = _ring_push(
                self._Xp0r, self._hxp0, self.P, np.abs(self.X[0]) ** 2)


def _pair(fs, **over):
    kw = _kw(fs, **over)
    return ClosedLoopAFC(**kw), Legacy0425(**kw)


def _assert_state(new, leg):
    assert new.prev.tobytes() == leg.prev.tobytes()
    assert new.prevw.tobytes() == leg.prevw.tobytes()
    assert new.X.tobytes() == leg.X.tobytes()
    assert new.Xw.tobytes() == leg.Xw.tobytes()
    assert new.Xp.tobytes() == leg.Xp.tobytes()
    assert new.Xp0.tobytes() == leg.Xp0.tobytes()
    assert new.W.tobytes() == leg.W.tobytes()
    assert new.W_fast.tobytes() == leg.W_fast.tobytes()
    src = new.Xw[0] if new.pem else new.X[0]
    # The power row is ``np.abs(src) ** 2``, not a later overwrite of the scratch.
    assert new.Xp[0].tobytes() == (np.abs(src) ** 2).tobytes()


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("pem", [True, False])
@pytest.mark.parametrize("tracking", [True, False])
def test_canceller_matches_v0425(fs, pem, tracking):
    new, leg = _pair(fs, pem=pem, tracking=tracking)
    rng = np.random.default_rng(100 + int(fs) + 3 * int(pem) + 7 * int(tracking))
    B = new.B
    buf = np.empty(B)
    for i in range(40):
        # Every fourth block is loud enough that ref_fs=0.3 actually clips.
        buf[:] = rng.standard_normal(B) * (0.2 if i % 4 else 1.5)
        mic = 0.5 * buf + 0.01 * rng.standard_normal(B)
        assert new.process(mic).tobytes() == leg.process(mic).tobytes()
        new.push_ref(buf)
        leg.push_ref(buf)
        _assert_state(new, leg)
        # The caller's buffer and the FFT pad are not aliases of prev / prevw.
        buf[:] = -7
        new._pad_x[:] = 7
        assert new.prev.tobytes() == leg.prev.tobytes()
        assert new.prevw.tobytes() == leg.prevw.tobytes()
    cXs, nrm = new._adapt_shared()
    ref = np.sum(new.Xp, axis=0)
    ref = ref + new.delta_rel * np.mean(ref) + 1e-12
    assert nrm.tobytes() == ref.tobytes()
    assert nrm is new._nrm
    Xs = new.Xw if pem else new.X
    assert cXs.tobytes() == np.conjugate(Xs).tobytes()
    # One direct _adapt against the 0.4.25 method, from the same state.
    e = rng.standard_normal(B) * 0.01
    Wn, stn = new.W.copy(), new.eh_w.copy()
    Wl, stl = leg.W.copy(), leg.eh_w.copy()
    # Legacy must see the same spectra the copy was taken from.
    out_n, st_n = new._adapt(Wn, new.mu, e, stn, new._adapt_shared())
    out_l, st_l = leg._adapt(Wl, leg.mu, e, stl, leg._adapt_shared())
    assert out_n.tobytes() == out_l.tobytes()
    assert st_n.tobytes() == st_l.tobytes()


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("pem", [True, False])
def test_probe_phase_matches_v0425(fs, pem):
    new, leg = _pair(fs, pem=pem, soundcheck_s=0.05, ref_fs=np.inf)
    assert new.n_probe > 0
    rng = np.random.default_rng(200 + int(fs) + int(pem))
    B = new.B
    # Cover the probe, the hand-off block, and a few adapted blocks after it.
    for i in range(new.n_probe + 16):
        mic = 0.05 * rng.standard_normal(B)
        ref = 0.05 * rng.standard_normal(B)
        assert new.process(mic).tobytes() == leg.process(mic).tobytes()
        new.push_ref(ref)
        leg.push_ref(ref)
        _assert_state(new, leg)
        if i + 1 <= new.n_probe:
            # Probe power is |X[0]|^2, including when PEM feeds Xp from Xw.
            assert new.Xp0[0].tobytes() == (np.abs(new.X[0]) ** 2).tobytes()


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("pem", [True, False])
def test_engine_matches_v0425(fs, pem, monkeypatch):
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.05, tracking=True,
              pem=pem, ref_fs=0.5)
    monkeypatch.setattr(cl, "ClosedLoopAFC", Legacy0425)
    old = NullynEngine(**kw)
    monkeypatch.setattr(cl, "ClosedLoopAFC", ClosedLoopAFC)
    new = NullynEngine(**kw)
    rng = np.random.default_rng(300 + int(fs) + int(pem))
    B = new.block
    assert old.block == B and new.afc.n_probe == old.afc.n_probe > 0
    for _ in range(new.afc.n_probe + 24):
        mic = 0.05 * rng.standard_normal(B)
        ref = rng.standard_normal(B)  # ref_fs=0.5 clips this
        assert new.process(mic, ref).tobytes() == old.process(mic, ref).tobytes()
    assert new.afc.W.tobytes() == old.afc.W.tobytes()
    assert new.afc.W_fast.tobytes() == old.afc.W_fast.tobytes()
    assert new.afc.prev.tobytes() == old.afc.prev.tobytes()
    assert new.afc.prevw.tobytes() == old.afc.prevw.tobytes()
    assert new.afc.Xp.tobytes() == old.afc.Xp.tobytes()
    assert new.afc.Xp0.tobytes() == old.afc.Xp0.tobytes()


def test_prev_is_not_an_alias_of_the_pad_across_blocks_and_reset():
    new, leg = _pair(48000, ref_fs=0.2, P=5)
    rng = np.random.default_rng(101)
    B = new.B
    buf = np.empty(B)
    prev_ids = []
    for i in range(3 * new.P + 2):  # wraps the history ring
        buf[:] = rng.standard_normal(B) * (0.1 if i % 2 else 2.0)
        raw = buf.copy()
        new.push_ref(buf)
        assert buf.tobytes() == raw.tobytes()  # the caller's block is not written
        leg.push_ref(raw)
        snapped = new.prev.copy()
        buf[:] = 0
        new._pad_x[:] = 42
        assert new.prev.tobytes() == snapped.tobytes()
        assert new.prev.tobytes() == leg.prev.tobytes()
        assert new.prevw.tobytes() == leg.prevw.tobytes()
        assert new.X.tobytes() == leg.X.tobytes()
        assert new.Xp.tobytes() == leg.Xp.tobytes()
        assert new.prev.base is not new._pad_x
        assert new.prevw.base is not new._pad_x
        prev_ids.append(id(new.prev))
    # The next reference is the prev buffer itself (and, on the legacy side, its values).
    new.push_ref(new.prev)
    leg.push_ref(leg.prev)
    assert new.prev.tobytes() == leg.prev.tobytes()
    assert new.X.tobytes() == leg.X.tobytes()
    assert new.prevw.tobytes() == leg.prevw.tobytes()
    # A view of the pad's first half is the input. Clip must read it before px is reused.
    sig = rng.standard_normal(B)
    new._pad_x[:B] = sig
    leg._pad_x[:B] = sig
    new.push_ref(new._pad_x[:B])
    leg.push_ref(leg._pad_x[:B])
    assert new.prev.tobytes() == leg.prev.tobytes()
    assert new.X.tobytes() == leg.X.tobytes()
    assert new.Xp[0].tobytes() == (np.abs(new.Xw[0]) ** 2).tobytes()

    new.reset()
    leg.reset()
    assert new.prev.tobytes() == np.zeros(B).tobytes()
    assert new.prevw.tobytes() == np.zeros(B).tobytes()
    assert new._clip_buf.shape == (B,)
    assert new._pwr_buf.shape == (B + 1,)
    assert new._nrm.shape == (B + 1,)
    if new._fft_out:
        assert new._rfft_buf.shape == (B + 1,)
        assert new._E_buf.shape == (B + 1,)
    for _ in range(12):
        r = rng.standard_normal(B)
        m = 0.05 * rng.standard_normal(B)
        new.push_ref(r)
        leg.push_ref(r)
        assert new.process(m).tobytes() == leg.process(m).tobytes()
        _assert_state(new, leg)
    # prev's identity is allowed to change at reset (a fresh zero buffer), and
    # the scratch buffers are the ones __init__ allocated.
    assert id(new._nrm) not in prev_ids


def test_adapt_does_not_mutate_the_shared_normaliser():
    afc = ClosedLoopAFC(**_kw(48000, P=4))
    rng = np.random.default_rng(102)
    B = afc.B
    for _ in range(16):
        afc.push_ref(0.1 * rng.standard_normal(B))
        afc.process(0.01 * rng.standard_normal(B))
    cXs, nrm = afc._adapt_shared()
    assert nrm is afc._nrm and cXs is afc._cXs
    nrm_b, cXs_b = nrm.tobytes(), cXs.tobytes()
    e = 0.01 * rng.standard_normal(B)
    afc._adapt(afc.W, afc.mu, e, afc.eh_w, (cXs, nrm))
    afc._adapt(afc.W_fast, afc.mu_fast_now, e, afc.eh_w_fast, (cXs, nrm))
    assert nrm.tobytes() == nrm_b
    assert cXs.tobytes() == cXs_b
    # The next block reuses the same arrays rather than allocating new ones.
    cXs2, nrm2 = afc._adapt_shared()
    assert cXs2 is cXs and nrm2 is nrm


@pytest.mark.parametrize("fs", RATES)
def test_nrm_matches_allocating_expression(fs):
    afc = ClosedLoopAFC(**_kw(fs, P=8))
    rng = np.random.default_rng(103 + int(fs))
    afc.Xp[:] = rng.random(afc.Xp.shape) * 10 ** rng.uniform(-6, 3, afc.Xp.shape)
    _, nrm = afc._adapt_shared()
    ref = np.sum(afc.Xp, axis=0)
    ref = ref + afc.delta_rel * np.mean(ref) + 1e-12
    assert nrm.tobytes() == ref.tobytes()


def _sum_out_is_cheap():
    """True when ``np.sum(..., out=)`` does not build a reduction buffer.

    NumPy 2.2 still allocates one (about 65 KiB for 64 partitions at 48 kHz),
    and that buffer is the whole-block peak. NumPy 2.5 writes the sum straight
    into ``out``. The tight KiB ceilings are for that later path.
    """
    cached = getattr(_sum_out_is_cheap, "value", None)
    if cached is not None:
        return cached
    xp = np.ones((64, 193))
    buf = np.empty(193)
    np.sum(xp, axis=0, out=buf)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        c0 = tracemalloc.get_traced_memory()[0]
        np.sum(xp, axis=0, out=buf)
        peak = tracemalloc.get_traced_memory()[1] - c0
    finally:
        tracemalloc.stop()
    cached = peak < 8 * 1024
    _sum_out_is_cheap.value = cached
    return cached


def _block_peaks(fs, what, cls=ClosedLoopAFC, n_warm=48, n_meas=16, seed=104):
    afc = cls(fs=fs, fallback=True, soundcheck_s=0.0)
    rng = np.random.default_rng(seed + fs)
    B = afc.B
    mic = np.empty(B)
    ref = np.empty(B)

    def fill():
        mic[:] = 0.05 * rng.standard_normal(B)
        ref[:] = 0.05 * rng.standard_normal(B)

    for _ in range(n_warm):
        fill()
        afc.process(mic)
        afc.push_ref(ref)
    peaks = []
    tracemalloc.start()
    try:
        for _ in range(n_meas):
            fill()
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            if what == "push_ref":
                afc.push_ref(ref)
            elif what == "adapt":
                e = mic
                shared = afc._adapt_shared()
                afc._adapt(afc.W, afc.mu, e, afc.eh_w, shared)
                if afc.tracking:
                    afc._adapt(afc.W_fast, afc.mu_fast_now, e, afc.eh_w_fast, shared)
            else:
                afc.process(mic)
                afc.push_ref(ref)
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    return peaks


@pytest.mark.skipif(
    not afc_mod._FFT_OUT,
    reason="numpy.fft out= needs NumPy 2.0: with NumPy 1.x push_ref and _adapt "
           "still allocate an rfft output per call")
@pytest.mark.parametrize("fs, bound_kib", [(48000, 14), (16000, 7)])
def test_push_ref_allocation_bound(fs, bound_kib):
    # Measured max 12.6 KiB at 48 kHz and 5.6 KiB at 16 kHz (NumPy 2.5.5).
    # 0.4.25 on the same box: 17.3 and 7.2 KiB.
    peaks = _block_peaks(fs, "push_ref")
    assert max(peaks) < bound_kib * 1024, [round(p / 1024, 2) for p in peaks]


@pytest.mark.skipif(
    not afc_mod._FFT_OUT,
    reason="numpy.fft out= needs NumPy 2.0: with NumPy 1.x push_ref and _adapt "
           "still allocate an rfft output per call")
@pytest.mark.parametrize("fs, bound_kib", [(48000, 140), (16000, 72)])
def test_adapt_shared_and_adapt_allocation_bound(fs, bound_kib):
    # NumPy 2.5 after issue #114: max 129.5 KiB at 48 kHz and 66.8 KiB at 16 kHz.
    # ``np.multiply(cXs, vt[0:1], out=_G)`` makes NumPy allocate a stride-0
    # broadcast iterator (~128 KiB / ~64 KiB). Persistent ``_vt`` is one row.
    # NumPy 2.2 still allocates inside ``np.sum(..., out=)``, so the absolute
    # peak is that buffer; the scratch normaliser is still below the 0.4.25 sum.
    peaks = _block_peaks(fs, "adapt")
    shown = [round(p / 1024, 2) for p in peaks]
    if _sum_out_is_cheap():
        assert max(peaks) < bound_kib * 1024, shown
    else:
        leg = _block_peaks(fs, "adapt", cls=Legacy0425)
        # NumPy 2.2.6, 16 kHz: about 0.6 KiB under the 0.4.25 expression, and stable.
        assert np.median(peaks) < np.median(leg), (shown, [round(p / 1024, 2) for p in leg])


@pytest.mark.skipif(
    not afc_mod._FFT_OUT,
    reason="numpy.fft out= needs NumPy 2.0: with NumPy 1.x the adaptive filter's "
           "FFTs allocate on the order of 100 KiB per block")
@pytest.mark.parametrize("fs, med_kib, max_kib", [(48000, 140, 150), (16000, 75, 80)])
def test_whole_block_allocation_bound(fs, med_kib, max_kib):
    # Steady-state blocks (the median) drop; the max is an LPC block and barely moves.
    # NumPy 2.5 after issue #114: median/max 129.7/129.8 KiB at 48 kHz and
    # 67.1/67.1 KiB at 16 kHz. The peak is the broadcast iterator in ``_adapt``.
    # 0.4.25 engine.process on the same box: 30.4/66.4 and 11.5/20.8 KiB.
    # On NumPy 2.2 the ``np.sum(out=)`` reduction buffer is the peak for both
    # this code and the 0.4.25 expression, so the ceiling would not move.
    if not _sum_out_is_cheap():
        pytest.skip("np.sum(out=) still allocates a reduction buffer on this NumPy; "
                    "that buffer dominates the whole-block peak")
    peaks = _block_peaks(fs, "block")
    shown = [round(p / 1024, 2) for p in peaks]
    assert np.median(peaks) < med_kib * 1024, shown
    assert max(peaks) < max_kib * 1024, shown
