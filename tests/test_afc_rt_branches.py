"""Issue #92: rt.py process hints and closed-loop canceller branches.

Neither the 16 kHz quality-gate replay nor the earlier unit tests ran these
paths: the real GC / priority helpers (the CLI tests stub them), and a few
canceller branches (the NumPy version probe, the no-adapt and no-PEM update,
the fast-filter leak and copy, the end of the change hang, the history
repair, a Levinson failure and push_ref argument checks). Tests only; no
library code changes.
"""
import gc

import numpy as np
import pytest

import nullyn.closedloop.afc as afc_mod
import nullyn.rt as rt
from nullyn.closedloop import ClosedLoopAFC


FS = 16000


def _afc(**kw):
    base = dict(fs=FS, fallback=False, P=8, mu=0.02, soundcheck_s=0.0)
    base.update(kw)
    return ClosedLoopAFC(**base)


def _prime_refs(afc, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        afc.push_ref(rng.standard_normal(afc.B) * 0.1)


# --------------------------------------------------------------------------
# rt.py helpers
# --------------------------------------------------------------------------

def test_apply_gc_freeze_collects_then_freezes(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append("collect") or 0)
    monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
    assert rt.apply_gc_freeze() is None
    assert calls == ["collect", "freeze"]


def test_apply_gc_freeze_really_freezes():
    before = gc.get_freeze_count()
    try:
        rt.apply_gc_freeze()
        assert gc.get_freeze_count() >= before
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
    assert gc.get_freeze_count() == 0


def test_thread_priority_hint_accepted(monkeypatch):
    seen = []
    monkeypatch.setattr(rt.os, "nice", lambda inc: seen.append(inc) or 0, raising=False)
    assert rt.apply_thread_priority_hint() is True
    assert seen == [-10]


@pytest.mark.parametrize("exc", [PermissionError, OSError])
def test_thread_priority_hint_refused(monkeypatch, exc):
    def refuse(inc):
        raise exc("not allowed")
    monkeypatch.setattr(rt.os, "nice", refuse, raising=False)
    assert rt.apply_thread_priority_hint() is False


def test_thread_priority_hint_without_os_nice(monkeypatch):
    # Windows has no os.nice: AttributeError is caught too.
    monkeypatch.delattr(rt.os, "nice", raising=False)
    assert rt.apply_thread_priority_hint() is False


# --------------------------------------------------------------------------
# afc.py: NumPy version probe
# --------------------------------------------------------------------------

@pytest.mark.parametrize("version, expected", [
    ("2.1.3", True), ("3.0.0", True), ("1.26.4", False),
    ("dev", False), ("", False),
])
def test_numpy_has_fft_out_parses_version(monkeypatch, version, expected):
    monkeypatch.setattr(afc_mod.np, "__version__", version)
    assert afc_mod._numpy_has_fft_out() is expected


# --------------------------------------------------------------------------
# afc.py: the filter update
# --------------------------------------------------------------------------

def _reference_update(W, mu, ew, cXs, nrm, B):
    """W + mu * rfft([irfft(conj(Xs) * E / nrm)[:, :B], 0]), written out."""
    E = np.fft.rfft(np.concatenate([np.zeros(B), ew]))
    g = np.fft.irfft(cXs * (E / nrm)[None, :], axis=1, n=2 * B)[:, :B]
    return W + mu * np.fft.rfft(np.concatenate([g, np.zeros_like(g)], axis=1), axis=1)


@pytest.mark.parametrize("kw, mu", [(dict(adapt=False), 0.02), (dict(), 0.0)])
def test_adapt_is_a_no_op_without_adaptation(kw, mu):
    afc = _afc(**kw)
    _prime_refs(afc, 10, seed=0)
    W = np.full_like(afc.W, 0.5 + 0.25j)
    st = np.arange(afc.SMAX, dtype=float)
    W0, st0 = W.copy(), st.copy()
    e = np.random.default_rng(1).standard_normal(afc.B)
    W_out, st_out = afc._adapt(W, mu, e, st)
    assert W_out is W and st_out is st
    np.testing.assert_array_equal(W, W0)
    np.testing.assert_array_equal(st, st0)


def test_adapt_without_pem_matches_written_out_update():
    afc = _afc(pem=False)
    _prime_refs(afc, 12, seed=2)
    rng = np.random.default_rng(3)
    W = (rng.standard_normal(afc.W.shape) + 1j * rng.standard_normal(afc.W.shape)) * 0.01
    e = rng.standard_normal(afc.B) * 0.05
    st = np.zeros(afc.SMAX)
    cXs, nrm = afc._adapt_shared()
    np.testing.assert_array_equal(cXs, np.conj(afc.X))  # pem=False uses X, not Xw
    expect = _reference_update(W.copy(), 0.02, e, np.conj(afc.X), nrm, afc.B)
    W_out, st_out = afc._adapt(W, 0.02, e, st)
    assert st_out is st  # no prewhitening state is touched
    np.testing.assert_allclose(W_out, expect, rtol=0, atol=1e-12)


def test_adapt_without_pem_equals_pem_with_identity_prewhitener():
    plain = _afc(pem=False)
    pem = _afc(pem=True)
    for a in (plain, pem):
        _prime_refs(a, 12, seed=4)
    pem.Af = np.array([1.0])  # identity FIR: prewhitened residual == residual
    pem._casc = None
    rng = np.random.default_rng(5)
    W = (rng.standard_normal(plain.W.shape) + 1j * rng.standard_normal(plain.W.shape)) * 0.01
    e = rng.standard_normal(plain.B) * 0.05
    pem._adapt_shared()  # allocate pem's scratch buffers
    shared = plain._adapt_shared()  # same X-based terms for both
    shared = (shared[0].copy(), shared[1].copy())
    W1, _ = plain._adapt(W.copy(), 0.03, e, np.zeros(plain.SMAX), shared)
    W2, _ = pem._adapt(W.copy(), 0.03, e, np.zeros(pem.SMAX), shared)
    np.testing.assert_array_equal(W1, W2)


def test_push_ref_without_pem_feeds_power_from_raw_reference():
    afc = _afc(pem=False)
    _prime_refs(afc, 5, seed=6)
    np.testing.assert_array_equal(afc.Xp[0], np.abs(afc.X[0]) ** 2)
    assert not np.any(afc.Xw)  # prewhitened history unused without PEM


@pytest.mark.parametrize("n", [0, 63, 65, 128])
def test_push_ref_rejects_wrong_block_length(n):
    afc = _afc()
    assert afc.B == 64
    with pytest.raises(ValueError, match="push_ref expects a block of 64"):
        afc.push_ref(np.zeros(n))


# --------------------------------------------------------------------------
# afc.py: tracking state machine
# --------------------------------------------------------------------------

def _force_path_change(afc, rng):
    afc.pe_avg = 1e-6
    afc.px_avg = 1e-2  # ~40 dB average ERLE: a previously good slow model
    afc.change_timer = 0
    afc.kt = max(afc.kt, afc.n_probe + 9)
    return afc.process(rng.standard_normal(afc.B) * 1.0)


def test_path_change_leaks_only_the_fast_filter():
    afc = _afc(adapt=False, leak_on_change=0.5)
    _prime_refs(afc, 10, seed=7)
    rng = np.random.default_rng(8)
    afc.W_fast[:] = 1.0 + 1.0j
    afc.W[:] = 0.25 - 0.5j
    W_slow0 = afc.W.copy()
    _force_path_change(afc, rng)
    assert afc.n_path_changes == 1
    np.testing.assert_array_equal(afc.W_fast, np.full_like(afc.W_fast, 0.5 + 0.5j))
    np.testing.assert_array_equal(afc.W, W_slow0)


@pytest.mark.parametrize("leak", [1.0, 0.0])
def test_path_change_leak_outside_open_interval_is_ignored(leak):
    afc = _afc(adapt=False, leak_on_change=leak)
    _prime_refs(afc, 10, seed=9)
    afc.W_fast[:] = 1.0 + 1.0j
    _force_path_change(afc, np.random.default_rng(10))
    assert afc.n_path_changes == 1
    np.testing.assert_array_equal(afc.W_fast, np.full_like(afc.W_fast, 1.0 + 1.0j))


def test_change_hang_end_restores_fast_step_size():
    afc = _afc(mu_fast=0.05)
    _prime_refs(afc, 10, seed=11)
    rng = np.random.default_rng(12)
    afc.change_timer = 2
    afc.mu_fast_now = 0.2
    afc.process(rng.standard_normal(afc.B) * 0.01)  # kt <= 8: no new path change
    assert afc.change_timer == 1 and afc.mu_fast_now == 0.2
    afc.process(rng.standard_normal(afc.B) * 0.01)
    assert afc.change_timer == 0
    assert afc.mu_fast_now == 0.05


def test_fast_filter_is_copied_into_slow_filter_after_enough_wins():
    afc = _afc(copy_fast_after=1)
    _prime_refs(afc, 12, seed=13)
    rng = np.random.default_rng(14)
    W_true = (rng.standard_normal(afc.W.shape) + 1j * rng.standard_normal(afc.W.shape)) * 0.02
    mic = afc._yhat(W_true)  # mic == feedback the fast filter predicts exactly
    afc.W[:] = 0.0
    afc.W_fast[:] = W_true
    afc.process(mic)
    assert afc.fast_wins == 0  # reset by the copy
    np.testing.assert_array_equal(afc.W, afc.W_fast)
    assert not np.shares_memory(afc.W, afc.W_fast)
    np.testing.assert_array_equal(afc.eh_w, afc.eh_w_fast)
    assert not np.shares_memory(afc.eh_w, afc.eh_w_fast)


def test_no_copy_before_enough_wins():
    afc = _afc(copy_fast_after=3)
    _prime_refs(afc, 12, seed=13)
    rng = np.random.default_rng(14)
    W_true = (rng.standard_normal(afc.W.shape) + 1j * rng.standard_normal(afc.W.shape)) * 0.02
    mic = afc._yhat(W_true)
    afc.W[:] = 0.0
    afc.W_fast[:] = W_true
    afc.process(mic)
    assert afc.fast_wins == 1
    assert not np.array_equal(afc.W, afc.W_fast)


# --------------------------------------------------------------------------
# afc.py: residual history repair and LPC failure
# --------------------------------------------------------------------------

@pytest.mark.parametrize("delta", [-10, 10])
def test_residual_history_is_repaired_to_window_length(delta):
    afc = _afc(lpc_every=10 ** 6)  # keep _update_lpc out of the way
    B, win = afc.B, afc.win
    assert win >= B
    _prime_refs(afc, 4, seed=15)
    rng = np.random.default_rng(16)
    old = rng.standard_normal(win + delta)
    afc.eh = old.copy()
    y = afc.process(rng.standard_normal(B) * 0.01)
    assert afc.eh.shape == (win,)
    np.testing.assert_array_equal(afc.eh[-B:], y)  # fallback=False: output == e
    if delta < 0:   # too short: zero-padded at the front
        np.testing.assert_array_equal(afc.eh[:-delta], 0.0)
        np.testing.assert_array_equal(afc.eh[-delta:win - B], old[B:])
    else:           # too long: oldest samples dropped
        np.testing.assert_array_equal(afc.eh[:win - B], old[B + delta:])


def test_levinson_failure_keeps_previous_lpc(monkeypatch):
    afc = _afc(ltp=False)
    afc.eh = np.random.default_rng(17).standard_normal(afc.win)
    A0 = np.r_[1.0, np.linspace(-0.1, 0.1, afc.ord)]
    afc.A = A0.copy()

    def boom(rr):
        raise np.linalg.LinAlgError("singular")
    monkeypatch.setattr(afc_mod, "levinson", boom)
    afc._update_lpc()
    np.testing.assert_array_equal(afc.A, A0)
    np.testing.assert_array_equal(afc.Af, A0)  # prewhitener uses the kept A
    assert afc._casc is None


def test_levinson_success_replaces_lpc():
    afc = _afc(ltp=False)
    afc.eh = np.random.default_rng(17).standard_normal(afc.win)
    afc._update_lpc()
    assert afc.A[0] == 1.0 and afc.A.shape == (afc.ord + 1,)
    assert np.any(afc.A[1:] != 0.0)
