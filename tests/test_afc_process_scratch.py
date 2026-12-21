"""Issue #106: scratch buffers in ``_yhat``, ``process`` and ``_adapt_shared``.

Compared bit for bit with the 0.4.28 expressions. Allocation checks compare
against that baseline instead of pinning whole-block KiB ceilings, so they
stay valid on NumPy 1.24 / 2.2 / 2.5+ (same pattern as
``test_afc_block_scratch.py`` and ``test_afc_fir_lpc_scratch.py``).
"""
import math
import tracemalloc

import numpy as np
import pytest

import nullyn.closedloop as cl
import nullyn.closedloop.afc as afc_mod
from nullyn.closedloop.afc import ClosedLoopAFC
from nullyn.engine import NullynEngine

RATES = [16000, 48000]


def _kw(fs, **over):
    base = dict(fs=fs, fallback=False, P=8, mu=0.02, soundcheck_s=0.0,
                pem=True, tracking=True)
    base.update(over)
    return base


def _legacy_yhat(self, W, out=None):
    """Verbatim 0.4.28 ``_yhat`` (``out`` did not exist)."""
    B = self.B
    if self._fft_out:
        np.multiply(self.X, W, out=self._prod)
        np.add.reduce(self._prod, axis=0, out=self._yacc)
        return np.fft.irfft(self._yacc, n=2 * B)[B:]
    return np.fft.irfft(np.sum(self.X * W, axis=0), n=2 * B)[B:]


def _legacy_adapt_shared(self):
    """Verbatim 0.4.28 ``_adapt_shared``."""
    Xs = self.Xw if self.pem else self.X
    if getattr(self, "_cXs", None) is None or self._cXs.shape != Xs.shape:
        self._cXs = np.empty_like(Xs)
        self._G = np.empty_like(Xs)
    np.conjugate(Xs, out=self._cXs)
    np.sum(self.Xp, axis=0, out=self._nrm)
    self._nrm += self.delta_rel * np.mean(self._nrm)
    self._nrm += 1e-12
    return self._cXs, self._nrm


def _legacy_process(self, x):
    """Verbatim 0.4.28 ``process``."""
    x = np.asarray(x, dtype=float).reshape(-1)
    B = self.B
    if len(x) != B:
        raise ValueError(f"ClosedLoopAFC.process expects a block of {B} samples, got {len(x)}")
    self.kt += 1
    if self.kt <= self.n_probe:
        return self._probe_step(x)
    if self.kt == self.n_probe + 1 and self.n_probe:
        self.Xp[:] = 0.0
        self.Xw[:] = 0.0
        if self.tracking:
            self.W_fast = self.W.copy()

    yhat_slow = self._yhat(self.W)
    e_slow = x - yhat_slow
    pe_slow = float(np.mean(e_slow * e_slow))
    px = float(np.mean(x * x)) + 1e-16

    if self.tracking:
        yhat_fast = self._yhat(self.W_fast)
        e_fast = x - yhat_fast
        pe_fast = float(np.mean(e_fast * e_fast))
    else:
        yhat_fast = None
        e_fast = None
        pe_fast = pe_slow

    erle_slow = 10.0 * np.log10(px / (pe_slow + 1e-16))
    erle_fast = 10.0 * np.log10(px / (pe_fast + 1e-16)) if self.tracking else erle_slow

    if self.pe_avg <= 0.0:
        self.pe_avg = pe_slow
        self.px_avg = px
    erle_avg = 10.0 * np.log10((self.px_avg + 1e-16) / (self.pe_avg + 1e-16))
    jump = pe_slow > self.pe_avg * self._db_ratio("erle_drop_db")
    dropped = (erle_avg - erle_slow) >= self.erle_drop_db
    erle_floor = 3.0
    had_good = erle_avg >= 6.0
    path_change = (self.tracking and self.kt > self.n_probe + 8
                   and had_good
                   and (jump or dropped or pe_slow > px)
                   and erle_slow < erle_floor)
    if path_change:
        self.change_timer = self.change_hang
        self.mu_fast_now = min(0.2, max(self.mu_fast, 4.0 * self.mu))
        if 0.0 < self.leak_on_change < 1.0:
            self.W_fast *= self.leak_on_change
        self.n_path_changes += 1

    if self.tracking:
        fast_better = pe_fast * self._db_ratio("prefer_slow_db") < pe_slow
        if fast_better and erle_slow < 6.0:
            self.fast_wins += 1
        else:
            self.fast_wins = 0
        if self.change_timer > 0 and erle_slow < 6.0:
            self.use_fast = True
        elif self.fast_wins >= 4:
            self.use_fast = True
        elif erle_slow >= 3.0 or pe_slow <= pe_fast:
            self.use_fast = False
        yhat = yhat_fast if self.use_fast else yhat_slow
        pe_sel = pe_fast if self.use_fast else pe_slow
    else:
        yhat = yhat_slow
        pe_sel = pe_slow

    if self.change_timer > 0 and not path_change:
        self.change_timer -= 1
        if self.change_timer == 0:
            self.mu_fast_now = self.mu_fast
    self.pe_avg = 0.9 * self.pe_avg + 0.1 * pe_slow
    self.px_avg = 0.9 * self.px_avg + 0.1 * px
    self.n_blocks += 1
    if self.use_fast:
        self.n_fast_blocks += 1

    if self.tracking and pe_sel > px:
        self.hurt_run += 1
    else:
        self.hurt_run = 0
    if self.hurt_run >= 3:
        target = px / (pe_sel + 1e-16)
        self.gamma = 0.8 * self.gamma + 0.2 * float(np.clip(target, 0.0, 1.0))
    else:
        self.gamma = 0.8 * self.gamma + 0.2 * 1.0
    e = x - self.gamma * yhat

    unreliable = self.tracking and (self.change_timer > 0 or self.gamma < 0.7)
    self._set_notch_mode(unreliable)

    if self.adapt and self.mu > 0:
        shared = self._adapt_shared()
        self.W, self.eh_w = self._adapt(self.W, self.mu, e_slow, self.eh_w, shared)
        if self.tracking:
            self.W_fast, self.eh_w_fast = self._adapt(
                self.W_fast, self.mu_fast_now, e_fast, self.eh_w_fast, shared
            )
            if self.fast_wins >= self.copy_fast_after and pe_fast < px:
                self.W = self.W_fast.copy()
                self.eh_w = self.eh_w_fast.copy()
                self.fast_wins = 0
        eh = self.eh
        if self.win >= B and len(eh) == self.win:
            eh[:-B] = eh[B:]
            eh[-B:] = e
        else:
            self.eh = np.concatenate([eh[B:], e]) if self.win >= B else e[-self.win:]
        if len(self.eh) > self.win:
            self.eh = self.eh[-self.win:]
        if len(self.eh) < self.win:
            self.eh = np.concatenate([np.zeros(self.win - len(self.eh)), self.eh])
        self.k += 1
        every = 1 if (self.tracking and self.change_timer > 0) else self.every
        if self.pem and self.k % every == 0:
            self._update_lpc()

    out = self.inner.process(e) if self.inner is not None else e
    return np.clip(out, -self.out_fs, self.out_fs)


class Legacy0428(ClosedLoopAFC):
    """``_yhat``, ``process`` and ``_adapt_shared`` copied from 0.4.28."""

    _yhat = _legacy_yhat
    _adapt_shared = _legacy_adapt_shared
    process = _legacy_process


def _pair(fs, **over):
    kw = _kw(fs, **over)
    return ClosedLoopAFC(**kw), Legacy0428(**kw)


def _assert_state(new, leg):
    assert new.W.tobytes() == leg.W.tobytes()
    assert new.W_fast.tobytes() == leg.W_fast.tobytes()
    assert new.eh.tobytes() == leg.eh.tobytes()
    assert new.eh_w.tobytes() == leg.eh_w.tobytes()
    assert new.eh_w_fast.tobytes() == leg.eh_w_fast.tobytes()
    assert new.gamma == leg.gamma
    assert new.use_fast == leg.use_fast
    assert new.hurt_run == leg.hurt_run
    assert new.n_path_changes == leg.n_path_changes
    assert new.change_timer == leg.change_timer
    assert new.pe_avg == leg.pe_avg
    assert new.px_avg == leg.px_avg


def _drive(new, leg, n, rng, scale=0.05):
    B = new.B
    maxdiff = 0.0
    for _ in range(n):
        ref = scale * rng.standard_normal(B)
        mic = 0.5 * ref + 0.2 * scale * rng.standard_normal(B)
        yn = new.process(mic)
        yl = leg.process(mic)
        assert yn.tobytes() == yl.tobytes()
        maxdiff = max(maxdiff, float(np.max(np.abs(yn - yl))) if yn.size else 0.0)
        new.push_ref(ref)
        leg.push_ref(ref)
        _assert_state(new, leg)
    assert maxdiff == 0.0
    return maxdiff


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("tracking", [True, False])
@pytest.mark.parametrize("pem", [True, False])
@pytest.mark.parametrize("fallback", [True, False])
def test_canceller_matches_v0428(fs, tracking, pem, fallback):
    new, leg = _pair(fs, tracking=tracking, pem=pem, fallback=fallback)
    rng = np.random.default_rng(
        1060 + int(fs) + 3 * int(tracking) + 7 * int(pem) + 11 * int(fallback))
    _drive(new, leg, 48, rng)


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("pem", [True, False])
def test_probe_phase_matches_v0428(fs, pem):
    new, leg = _pair(fs, pem=pem, fallback=True, soundcheck_s=0.05)
    assert new.n_probe > 0
    rng = np.random.default_rng(2060 + int(fs) + int(pem))
    B = new.B
    for i in range(new.n_probe + 16):
        mic = 0.05 * rng.standard_normal(B)
        ref = 0.05 * rng.standard_normal(B)
        assert new.process(mic).tobytes() == leg.process(mic).tobytes()
        new.push_ref(ref)
        leg.push_ref(ref)
        _assert_state(new, leg)
        if i + 1 <= new.n_probe:
            assert new.W.tobytes() == leg.W.tobytes()


@pytest.mark.parametrize("fs", RATES)
def test_path_change_matches_v0428(fs):
    new, leg = _pair(fs, fallback=False, tracking=True)
    rng = np.random.default_rng(3060 + int(fs))
    B = new.B
    for _ in range(12):
        ref = 0.05 * rng.standard_normal(B)
        mic = 0.02 * rng.standard_normal(B)
        new.push_ref(ref)
        leg.push_ref(ref)
        assert new.process(mic).tobytes() == leg.process(mic).tobytes()
    for afc in (new, leg):
        afc.pe_avg = 1e-6
        afc.px_avg = 1e-2
        afc.change_timer = 0
        afc.kt = max(afc.kt, afc.n_probe + 9)
    burst = rng.standard_normal(B) * 1.0
    yn = new.process(burst)
    yl = leg.process(burst)
    assert yn.tobytes() == yl.tobytes()
    assert new.n_path_changes == leg.n_path_changes >= 1
    _assert_state(new, leg)
    _drive(new, leg, 16, rng)


@pytest.mark.parametrize("fs", RATES)
def test_safety_gate_matches_v0428(fs):
    new, leg = _pair(fs, fallback=False, tracking=True, adapt=False, mu=0.0)
    B = new.B
    for afc in (new, leg):
        afc.W[:] = 3.0 + 0.0j
        afc.X[0] = np.fft.rfft(np.concatenate([np.zeros(B), np.ones(B) * 0.5]))
    quiet = np.zeros(B)
    saw_gate = False
    for _ in range(10):
        yn = new.process(quiet)
        yl = leg.process(quiet)
        assert yn.tobytes() == yl.tobytes()
        assert new.gamma == leg.gamma
        assert new.hurt_run == leg.hurt_run
        if new.hurt_run >= 3:
            saw_gate = True
            assert new.gamma < 1.0
    assert saw_gate
    _assert_state(new, leg)


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("pem", [True, False])
def test_engine_matches_v0428(fs, pem, monkeypatch):
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.05, tracking=True, pem=pem)
    monkeypatch.setattr(cl, "ClosedLoopAFC", Legacy0428)
    old = NullynEngine(**kw)
    monkeypatch.setattr(cl, "ClosedLoopAFC", ClosedLoopAFC)
    new = NullynEngine(**kw)
    rng = np.random.default_rng(4060 + int(fs) + int(pem))
    B = new.block
    assert old.block == B and new.afc.n_probe == old.afc.n_probe > 0
    for _ in range(new.afc.n_probe + 24):
        mic = 0.05 * rng.standard_normal(B)
        ref = 0.05 * rng.standard_normal(B)
        yn = new.process(mic, ref)
        yo = old.process(mic, ref)
        assert yn.tobytes() == yo.tobytes()
    assert new.afc.W.tobytes() == old.afc.W.tobytes()
    assert new.afc.gamma == old.afc.gamma


def test_mean_reduce_matches_np_mean_and_adapt_shared():
    rng = np.random.default_rng(1061)
    for B in (64, 192):
        v = rng.standard_normal(B)
        sq = v * v
        assert float(np.mean(sq)) == float(np.add.reduce(sq) / B)
        assert float(np.mean(v * v)) == float(np.add.reduce(np.multiply(v, v)) / B)
    afc = ClosedLoopAFC(**_kw(48000, P=8))
    afc.Xp[:] = rng.random(afc.Xp.shape) * 10 ** rng.uniform(-6, 3, afc.Xp.shape)
    _, nrm = afc._adapt_shared()
    ref = np.sum(afc.Xp, axis=0)
    ref = ref + afc.delta_rel * np.mean(ref) + 1e-12
    assert nrm.tobytes() == ref.tobytes()
    mean_new = float(np.add.reduce(np.sum(afc.Xp, axis=0))) / (afc.B + 1)
    assert mean_new == float(np.mean(np.sum(afc.Xp, axis=0)))


def test_scalar_log10_and_clamp_agree_on_process_thresholds():
    rng = np.random.default_rng(1062)
    for _ in range(2000):
        px = float(rng.random() * 10 ** rng.uniform(-6, 0)) + 1e-16
        pe = float(rng.random() * 10 ** rng.uniform(-10, 0))
        a = 10.0 * np.log10(px / (pe + 1e-16))
        b = 10.0 * math.log10(px / (pe + 1e-16))
        # Decisions used by process(); values may differ by a few ulps.
        assert (a < 3.0) == (b < 3.0)
        assert (a < 6.0) == (b < 6.0)
        assert (a >= 3.0) == (b >= 3.0)
        assert (a >= 6.0) == (b >= 6.0)
        target = float(rng.standard_normal())
        clipped_np = float(np.clip(target, 0.0, 1.0))
        clipped = 0.0 if target < 0.0 else (1.0 if target > 1.0 else target)
        assert clipped_np == clipped


@pytest.mark.parametrize("fs", RATES)
def test_yhat_default_does_not_alias_scratch(fs):
    afc = ClosedLoopAFC(**_kw(fs, fallback=False))
    rng = np.random.default_rng(1063 + int(fs))
    B = afc.B
    for _ in range(12):
        afc.push_ref(0.05 * rng.standard_normal(B))
        afc.process(0.05 * rng.standard_normal(B))
    y_slow = afc._yhat(afc.W)
    y_fast = afc._yhat(afc.W_fast)
    want_slow = np.fft.irfft(np.sum(afc.X * afc.W, axis=0), n=2 * B)[B:]
    want_fast = np.fft.irfft(np.sum(afc.X * afc.W_fast, axis=0), n=2 * B)[B:]
    assert y_slow.tobytes() == want_slow.tobytes()
    assert y_fast.tobytes() == want_fast.tobytes()
    assert not np.shares_memory(y_slow, afc._yhat_slow_buf)
    assert not np.shares_memory(y_slow, afc._yhat_fast_buf)
    assert not np.shares_memory(y_fast, afc._yhat_slow_buf)
    assert not np.shares_memory(y_fast, afc._yhat_fast_buf)
    snap_slow, snap_fast = y_slow.copy(), y_fast.copy()
    afc._yhat_slow_buf[:] = 99.0
    afc._yhat_fast_buf[:] = -99.0
    assert y_slow.tobytes() == snap_slow.tobytes()
    assert y_fast.tobytes() == snap_fast.tobytes()
    if afc._fft_out:
        out = np.empty(2 * B)
        view = afc._yhat(afc.W, out=out)
        assert np.shares_memory(view, out)
        # Restore spectra after the scratch overwrite above: recompute from W.
        afc.push_ref(0.05 * rng.standard_normal(B))
        afc.process(0.05 * rng.standard_normal(B))
        view = afc._yhat(afc.W, out=afc._yhat_slow_buf)
        assert np.shares_memory(view, afc._yhat_slow_buf)
        assert view.tobytes() == afc._yhat(afc.W).tobytes()


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("fallback", [True, False])
def test_process_outputs_are_distinct_and_do_not_alias_scratch(fs, fallback):
    afc = ClosedLoopAFC(**_kw(fs, fallback=fallback))
    rng = np.random.default_rng(1064 + int(fs) + int(fallback))
    B = afc.B
    held = []
    snaps = []
    for i in range(16):
        mic = 0.05 * rng.standard_normal(B)
        y = afc.process(mic)
        held.append(y)
        snaps.append(y.copy())
        assert y is not afc._e_buf
        assert not np.shares_memory(y, afc._e_buf)
        assert not np.shares_memory(y, afc._e_slow_buf)
        assert not np.shares_memory(y, afc._e_fast_buf)
        assert not np.shares_memory(y, afc._yhat_slow_buf)
        assert not np.shares_memory(y, afc._yhat_fast_buf)
        if i:
            assert y is not held[i - 1]
            assert not np.shares_memory(y, held[i - 1])
        afc.push_ref(0.05 * rng.standard_normal(B))
    for y, snap in zip(held, snaps):
        assert y.tobytes() == snap.tobytes()
    # inner.process must not keep a live reference to the residual: the next
    # block overwrites _e_buf, and earlier outputs stay put.
    e_before = afc._e_buf.copy()
    afc.process(0.05 * rng.standard_normal(B))
    if fallback:
        # Notch path copies into its own output; residual scratch may change.
        pass
    for y, snap in zip(held, snaps):
        assert y.tobytes() == snap.tobytes()
    assert e_before.shape == (B,)


@pytest.mark.parametrize("fs", RATES)
def test_reset_reinitializes_scratch_buffers(fs):
    afc = ClosedLoopAFC(**_kw(fs, fallback=True, soundcheck_s=0.0))
    rng = np.random.default_rng(1065 + int(fs))
    B = afc.B
    for _ in range(20):
        afc.process(0.05 * rng.standard_normal(B))
        afc.push_ref(0.05 * rng.standard_normal(B))
    afc._yhat_slow_buf[:] = 1.0
    afc._e_buf[:] = 2.0
    afc.reset()
    assert afc._yhat_slow_buf.shape == (2 * B,)
    assert afc._yhat_fast_buf.shape == (2 * B,)
    assert afc._e_slow_buf.shape == (B,)
    assert afc._e_fast_buf.shape == (B,)
    assert afc._e_buf.shape == (B,)
    assert afc._sq_buf.shape == (B,)
    assert afc._yhat_slow_buf.dtype == float
    assert afc._e_buf.dtype == float
    fresh = ClosedLoopAFC(**_kw(fs, fallback=True, soundcheck_s=0.0))
    for _ in range(16):
        mic = 0.05 * rng.standard_normal(B)
        ref = 0.05 * rng.standard_normal(B)
        assert afc.process(mic).tobytes() == fresh.process(mic).tobytes()
        afc.push_ref(ref)
        fresh.push_ref(ref)
    assert afc.W.tobytes() == fresh.W.tobytes()


def _block_peaks(fs, cls=ClosedLoopAFC, n_warm=48, n_meas=16, seed=1066):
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
            afc.process(mic)
            afc.push_ref(ref)
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    return peaks


def _sum_out_is_cheap():
    """True when ``np.sum(..., out=)`` does not build a reduction buffer.

    NumPy 2.2 still allocates one, and that buffer is the whole-block peak.
    The comparison against 0.4.28 is the check that stays valid there.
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


@pytest.mark.skipif(
    not afc_mod._FFT_OUT,
    reason="numpy.fft out= needs NumPy 2.0: with NumPy 1.x _yhat still "
           "allocates the irfft output, and the adaptive-filter FFTs dominate")
@pytest.mark.parametrize("fs", RATES)
def test_process_allocation_below_v0428(fs):
    new_peaks = _block_peaks(fs, cls=ClosedLoopAFC)
    leg_peaks = _block_peaks(fs, cls=Legacy0428)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in leg_peaks])
    # Non-LPC blocks (the median) drop once yhat / residual temporaries go
    # away. On NumPy 2.2 the np.sum(out=) reduction buffer can dominate the
    # peak for both versions; the median still has to fall.
    assert np.median(new_peaks) < np.median(leg_peaks), shown
    if _sum_out_is_cheap():
        assert max(new_peaks) <= max(leg_peaks), shown
