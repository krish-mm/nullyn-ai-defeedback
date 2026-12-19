"""Issue #102: scratch buffers in ``_fir`` and ``_update_lpc``.

Compared bit for bit with the verbatim 0.4.26 expressions. Allocation checks
compare against that baseline instead of pinning whole-block KiB ceilings,
so they stay valid on NumPy 1.24 / 2.2 / 2.5+ and under ``coverage run``.
"""
import tracemalloc

import numpy as np
import pytest

from nullyn.closedloop.afc import _CASCADE_MIN_LAG, ClosedLoopAFC, levinson
from nullyn.engine import NullynEngine

RATES = [16000, 48000]


def _kw(fs, **over):
    base = dict(fs=fs, fallback=False, P=8, mu=0.02, soundcheck_s=0.0,
                pem=True, tracking=True)
    base.update(over)
    return base


def _voiced(n, fs, rng, f0=180.0):
    """Pulse train through a resonance, plus noise: LTP (and cascade) fire."""
    x = np.zeros(n)
    period = fs / f0
    x[(np.arange(0.0, n, period)).astype(int)] = 1.0
    r, th = 0.97, 2 * np.pi * 700.0 / fs
    y = np.zeros(n)
    for i in range(n):
        y[i] = x[i] + (2 * r * np.cos(th) * y[i - 1] if i >= 1 else 0.0) - (
            r * r * y[i - 2] if i >= 2 else 0.0)
    y /= np.max(np.abs(y))
    return 0.05 * y + 1e-5 * rng.standard_normal(n)


def _legacy_fir(self, x, st):
    """Verbatim 0.4.26 ``_fir``."""
    z = np.concatenate([st, x])
    n = len(self.Af) - 1
    casc = self._casc
    if casc is not None:
        A, T, b = casc
        r = np.convolve(z[len(st) - n:], A, "valid")
        y = r[T:] - b * r[:len(x)]
    else:
        y = np.convolve(z[len(st) - n:], self.Af, "valid")
    return y, z[-len(st):]


def _legacy_update_lpc(self):
    """Verbatim 0.4.26 ``_update_lpc``."""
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
            left = self.corr_len + self.lag_max
            right = self.lag_min
            n_full = len(self.eh) - len(self.A) + 1
            if n_full > left:
                res = np.convolve(self.eh[-(left + len(self.A) - 1):], self.A, "valid")
            else:
                res = np.convolve(self.eh, self.A, "valid")
            cur = res[-self.corr_len:]
            if n_full > left:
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


class Legacy0426(ClosedLoopAFC):
    """``_fir`` and ``_update_lpc`` copied from 0.4.26."""

    _fir = _legacy_fir
    _update_lpc = _legacy_update_lpc


def _pair(fs, **over):
    kw = _kw(fs, **over)
    return ClosedLoopAFC(**kw), Legacy0426(**kw)


def _assert_lpc_equal(new, leg):
    assert new.A.tobytes() == leg.A.tobytes()
    assert new.Af.tobytes() == leg.Af.tobytes()
    if leg._casc is None:
        assert new._casc is None
    else:
        assert new._casc is not None
        assert new._casc[0].tobytes() == leg._casc[0].tobytes()
        assert new._casc[1:] == leg._casc[1:]


def _force_cascade(afc, T=None, b=0.4):
    T = int(T if T is not None else max(_CASCADE_MIN_LAG, afc.lag_min + 8))
    afc._casc = (afc.A.copy(), T, b)
    afc.Af = np.convolve(afc.A, np.r_[1.0, np.zeros(T - 1), -b])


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
@pytest.mark.parametrize("tracking", [True, False])
@pytest.mark.parametrize("cascade", [False, True])
def test_fir_matches_v0426_dense_and_cascade(fs, tracking, cascade):
    new, leg = _pair(fs, tracking=tracking)
    rng = np.random.default_rng(1020 + int(fs) + 3 * int(tracking) + 7 * int(cascade))
    B = new.B
    if cascade:
        if fs < 44100:
            pytest.skip("16 kHz lags never reach the cascade threshold")
        _force_cascade(new)
        _force_cascade(leg)
        assert new._casc is not None and leg._casc is not None
    states_new = {
        "mh": new.mh_w.copy(),
        "eh": new.eh_w.copy(),
        "ehf": new.eh_w_fast.copy(),
    }
    states_leg = {k: v.copy() for k, v in states_new.items()}
    for i in range(24):
        x = rng.standard_normal(B) * 0.05
        for key in states_new:
            st_n = states_new[key]
            st_l = states_leg[key]
            y_n, out_n = new._fir(x, st_n)
            y_l, out_l = leg._fir(x, st_l)
            assert y_n.tobytes() == y_l.tobytes(), (key, i)
            assert out_n.tobytes() == out_l.tobytes(), (key, i)
            # Standard shape: state is shifted in place and returned.
            assert out_n is st_n
            states_leg[key] = out_l
            # Returned 0.4.26 state is a view of concatenate, not of st.
            assert out_l is not st_l


@pytest.mark.parametrize("fs", RATES)
def test_fir_fallback_nonstandard_shapes(fs):
    new, leg = _pair(fs)
    rng = np.random.default_rng(1021 + int(fs))
    B, L = new.B, new._fir_st_len
    cases = [
        (rng.standard_normal(L), rng.standard_normal(B + 3)),          # long x
        (rng.standard_normal(L), rng.standard_normal(max(1, B // 2))),  # short x
        (rng.standard_normal(L + 5), rng.standard_normal(B)),          # long st
        (rng.standard_normal(max(B + 1, L - 7)), rng.standard_normal(B)),  # short st
        (rng.standard_normal(max(1, B - 1)), rng.standard_normal(B)),  # len(st) < B
        (rng.standard_normal(B), rng.standard_normal(B)),              # len(st) == B < SMAX
    ]
    for st, x in cases:
        y_n, out_n = new._fir(x, st.copy())
        y_l, out_l = leg._fir(x, st.copy())
        assert y_n.tobytes() == y_l.tobytes()
        assert out_n.tobytes() == out_l.tobytes()
        assert len(out_n) == len(st)


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("ltp", [True, False])
def test_update_lpc_matches_v0426(fs, ltp):
    new, leg = _pair(fs, ltp=ltp)
    rng = np.random.default_rng(1022 + int(fs) + int(ltp))
    n_ltp = n_casc = 0
    for k in range(36):
        if k % 3:
            eh = _voiced(new.win, fs, rng, f0=90.0 + 5 * k)
        else:
            eh = rng.standard_normal(new.win) * 0.05
        new.eh = eh.copy()
        leg.eh = eh.copy()
        new._update_lpc()
        leg._update_lpc()
        _assert_lpc_equal(new, leg)
        n_ltp += len(leg.Af) > len(leg.A)
        n_casc += leg._casc is not None
    if ltp:
        assert n_ltp > 0
        if fs >= 44100:
            assert n_casc > 0
    else:
        assert n_ltp == 0 and n_casc == 0
        assert new._ltp_sc is None and new._ltp_lt is None


def test_update_lpc_quiet_frame_skips_levinson():
    new, leg = _pair(48000)
    new.eh[:] = 0.0
    leg.eh[:] = 0.0
    A0 = new.A.copy()
    new._update_lpc()
    leg._update_lpc()
    assert new.A.tobytes() == A0.tobytes()
    _assert_lpc_equal(new, leg)


def test_update_lpc_scratch_fallbacks_match_where_and_zeros():
    new, leg = _pair(48000)
    rng = np.random.default_rng(1023)
    eh = _voiced(new.win, 48000, rng, f0=80.0)
    # Force the allocating fallbacks: undersized score / mask / pitch buffers.
    new._ltp_sc = np.empty(1, dtype=np.float64)
    new._ltp_le = np.empty(1, dtype=bool)
    new._ltp_lt = np.empty(1, dtype=np.float64)
    new.eh = eh.copy()
    leg.eh = eh.copy()
    new._update_lpc()
    leg._update_lpc()
    _assert_lpc_equal(new, leg)
    assert len(leg.Af) > len(leg.A)


def test_sc_where_matches_multiply_divide_mask():
    rng = np.random.default_rng(1024)
    c = rng.standard_normal(64)
    c[::5] = 0.0
    c[1::5] *= -1.0
    den = rng.random(64) + 0.1
    ref = np.where(c > 0, c * c / den, 0.0)
    sc = np.empty_like(c)
    np.multiply(c, c, out=sc)
    np.divide(sc, den, out=sc)
    le = np.empty(len(c), dtype=bool)
    np.less_equal(c, 0.0, out=le)
    sc[le] = 0.0
    assert sc.tobytes() == ref.tobytes()


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("tracking", [True, False])
def test_whole_canceller_matches_v0426(fs, tracking):
    new, leg = _pair(fs, tracking=tracking, fallback=True)
    rng = np.random.default_rng(1025 + int(fs) + int(tracking))
    B = new.B
    for k in range(80):
        ref = _voiced(B, fs, rng, f0=100.0 + (k % 7))
        mic = 0.5 * ref + 0.01 * rng.standard_normal(B)
        new.push_ref(ref)
        leg.push_ref(ref)
        assert new.process(mic).tobytes() == leg.process(mic).tobytes()
        assert new.mh_w.tobytes() == leg.mh_w.tobytes()
        assert new.eh_w.tobytes() == leg.eh_w.tobytes()
        if tracking:
            assert new.eh_w_fast.tobytes() == leg.eh_w_fast.tobytes()
        _assert_lpc_equal(new, leg)


@pytest.mark.parametrize("fs", RATES)
def test_engine_matches_v0426(fs, monkeypatch):
    import nullyn.closedloop as cl
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.05, tracking=True, pem=True)
    monkeypatch.setattr(cl, "ClosedLoopAFC", Legacy0426)
    old = NullynEngine(**kw)
    monkeypatch.setattr(cl, "ClosedLoopAFC", ClosedLoopAFC)
    new = NullynEngine(**kw)
    rng = np.random.default_rng(1026 + int(fs))
    B = new.block
    for _ in range(new.afc.n_probe + 32):
        mic = 0.05 * rng.standard_normal(B)
        ref = 0.05 * rng.standard_normal(B)
        assert new.process(mic, ref).tobytes() == old.process(mic, ref).tobytes()
    assert new.afc.W.tobytes() == old.afc.W.tobytes()
    assert new.afc.mh_w.tobytes() == old.afc.mh_w.tobytes()
    assert new.afc.eh_w.tobytes() == old.afc.eh_w.tobytes()


def _assert_fir_states_independent(afc):
    names = ("mh_w", "eh_w", "eh_w_fast")
    arrays = [getattr(afc, n) for n in names]
    for i, a in enumerate(arrays):
        assert a.flags.writeable
        assert not np.shares_memory(a, afc._fir_z)
        for b in arrays[i + 1:]:
            assert a is not b
            assert not np.shares_memory(a, b)


@pytest.mark.parametrize("fs", RATES)
def test_fir_states_stay_independent_across_blocks_copy_and_reset(fs):
    afc = ClosedLoopAFC(**_kw(fs, copy_fast_after=1, fallback=False))
    rng = np.random.default_rng(1027 + int(fs))
    B = afc.B
    _assert_fir_states_independent(afc)
    ids = {n: id(getattr(afc, n)) for n in ("mh_w", "eh_w", "eh_w_fast")}
    fir_z_id = id(afc._fir_z)
    for i in range(48):
        ref = 0.05 * rng.standard_normal(B)
        mic = 0.05 * rng.standard_normal(B)
        afc.push_ref(ref)
        afc.process(mic)
        _assert_fir_states_independent(afc)
        # In-place _fir keeps the same state objects until copy_fast_after.
        assert id(afc.mh_w) == ids["mh_w"]
        if id(afc.eh_w) != ids["eh_w"]:
            ids["eh_w"] = id(afc.eh_w)
            np.testing.assert_array_equal(afc.eh_w, afc.eh_w_fast)
        # Distinct histories: overwrite one and the others stay put.
        snap_eh, snap_ehf, snap_mh = afc.eh_w.copy(), afc.eh_w_fast.copy(), afc.mh_w.copy()
        afc.mh_w[-1] = 123.0
        assert afc.eh_w.tobytes() == snap_eh.tobytes()
        assert afc.eh_w_fast.tobytes() == snap_ehf.tobytes()
        afc.mh_w[:] = snap_mh
        afc.eh_w[-1] = -99.0
        assert afc.eh_w_fast.tobytes() == snap_ehf.tobytes()
        assert afc.mh_w.tobytes() == snap_mh.tobytes()
        afc.eh_w[:] = snap_eh
    # Force the fast-to-slow copy even if the detector never preferred fast.
    afc.W[:] = 0.0
    W_true = (rng.standard_normal(afc.W.shape) + 1j * rng.standard_normal(afc.W.shape)) * 0.02
    afc.W_fast[:] = W_true
    afc.eh_w_fast[:] = rng.standard_normal(afc.SMAX)
    afc.eh_w[:] = 0.0
    mic = afc._yhat(W_true)
    afc.copy_fast_after = 1
    afc.fast_wins = 0
    afc.process(mic)
    if afc.fast_wins == 0:
        np.testing.assert_array_equal(afc.eh_w, afc.eh_w_fast)
    _assert_fir_states_independent(afc)
    afc.reset()
    _assert_fir_states_independent(afc)
    assert id(afc._fir_z) == fir_z_id
    assert afc._fir_z.shape == (afc._fir_st_len + afc.B,)
    assert afc.mh_w.tobytes() == np.zeros(afc.SMAX).tobytes()
    # After reset the scratch path still matches 0.4.26.
    leg = Legacy0426(**_kw(fs, copy_fast_after=1, fallback=False))
    for _ in range(12):
        ref = 0.05 * rng.standard_normal(B)
        mic = 0.05 * rng.standard_normal(B)
        afc.push_ref(ref)
        leg.push_ref(ref)
        assert afc.process(mic).tobytes() == leg.process(mic).tobytes()
        _assert_fir_states_independent(afc)


def test_copy_fast_after_keeps_eh_w_independent():
    afc = ClosedLoopAFC(**_kw(16000, copy_fast_after=1))
    rng = np.random.default_rng(1028)
    B = afc.B
    for _ in range(12):
        afc.push_ref(0.05 * rng.standard_normal(B))
        afc.process(0.05 * rng.standard_normal(B))
    W_true = (rng.standard_normal(afc.W.shape) + 1j * rng.standard_normal(afc.W.shape)) * 0.02
    afc.W[:] = 0.0
    afc.W_fast[:] = W_true
    afc.process(afc._yhat(W_true))
    assert afc.fast_wins == 0
    np.testing.assert_array_equal(afc.eh_w, afc.eh_w_fast)
    assert not np.shares_memory(afc.eh_w, afc.eh_w_fast)
    _assert_fir_states_independent(afc)
    # A later _fir on the slow state must not move the fast state.
    before = afc.eh_w_fast.copy()
    afc._fir(rng.standard_normal(B), afc.eh_w)
    assert afc.eh_w_fast.tobytes() == before.tobytes()


def test_reset_rebuilds_independent_fir_states():
    afc = ClosedLoopAFC(**_kw(48000))
    afc.mh_w[:] = 1.0
    afc.eh_w[:] = 2.0
    afc.eh_w_fast[:] = 3.0
    z_id = id(afc._fir_z)
    rr_id = id(afc._lpc_rr)
    afc.reset()
    assert afc.mh_w.tobytes() == np.zeros(afc.SMAX).tobytes()
    assert afc.eh_w.tobytes() == np.zeros(afc.SMAX).tobytes()
    assert afc.eh_w_fast.tobytes() == np.zeros(afc.SMAX).tobytes()
    _assert_fir_states_independent(afc)
    assert id(afc._fir_z) == z_id
    assert id(afc._lpc_rr) == rr_id
    assert afc._fir_st_len == len(afc.mh_w)


@pytest.mark.parametrize("fs", RATES)
def test_fir_allocation_below_v0426(fs):
    new, leg = _pair(fs)
    rng = np.random.default_rng(1029 + int(fs))
    B = new.B
    x = 0.05 * rng.standard_normal(B)
    st_n = new.mh_w
    st_l = leg.mh_w.copy()

    def run_new():
        new._fir(x, st_n)

    def run_leg():
        nonlocal st_l
        _, st_l = leg._fir(x, st_l)

    new_peaks = _peak_bytes(run_new, n=10)
    leg_peaks = _peak_bytes(run_leg, n=10)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in leg_peaks])
    # concatenate + a live view was ~14.5 KiB at 48 kHz and ~4.9 KiB at 16 kHz.
    assert np.median(new_peaks) < np.median(leg_peaks), shown
    assert max(new_peaks) < max(leg_peaks), shown


@pytest.mark.parametrize("fs", RATES)
def test_update_lpc_allocation_below_v0426(fs):
    new, leg = _pair(fs)
    rng = np.random.default_rng(1030 + int(fs))
    eh = _voiced(new.win, fs, rng, f0=80.0)

    new.eh[:] = eh
    leg.eh[:] = eh

    def run_new():
        new._update_lpc()

    def run_leg():
        leg._update_lpc()

    new_peaks = _peak_bytes(run_new, n=6)
    leg_peaks = _peak_bytes(run_leg, n=6)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in leg_peaks])
    assert np.median(new_peaks) < np.median(leg_peaks), shown
    _assert_lpc_equal(new, leg)


def test_lpc_rr_is_the_persistent_buffer():
    afc = ClosedLoopAFC(**_kw(16000, ltp=False))
    rng = np.random.default_rng(1031)
    afc.eh = rng.standard_normal(afc.win) * 0.1
    afc._update_lpc()
    w = afc._lpc_w
    n = len(w)
    ref = np.array([np.dot(w[:n - k], w[k:]) for k in range(afc.ord + 1)])
    ref = ref * afc._lag_win
    ref[0] *= 1.0001
    assert afc._lpc_rr.tobytes() == ref.tobytes()
    assert afc._lpc_rr.shape == (afc.ord + 1,)
