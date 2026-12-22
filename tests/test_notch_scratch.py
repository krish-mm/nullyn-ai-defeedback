"""Issue #108: notch-path scratch buffers and low-allocation side-chain selection.

Compared bit for bit with the 0.4.29 expressions. Allocation checks compare
against that baseline instead of pinning whole-block KiB ceilings, so they
stay valid on NumPy 1.24 / 2.2 / 2.5+ (same pattern as
``test_afc_block_scratch.py`` and ``test_afc_process_scratch.py``).
"""
import hashlib
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from scipy import signal

import nullyn._accel as accel
import nullyn.features as feat_mod
import nullyn.notch as notch_mod
from nullyn._accel import sosfilt, sosfilt_into, sosfilt_scipy
from nullyn.engine import NullynEngine
from nullyn.features import HIST, NCAND, SideChain, _top_peak_index
from nullyn.filters import NotchBank, peaking_eq
from nullyn.models import load_detector_params
from nullyn.notch import ClassicNotch, NullynV0, TinyMLP

RATES = [16000, 48000]


def _sos(k, fs=48000.0):
    if k == 0:
        return np.zeros((0, 6), dtype=np.float64)
    return np.array(
        [np.r_[peaking_eq(800 + 250 * i, -9.0, 20.0, fs)] for i in range(k)],
        dtype=np.float64,
    )


def _legacy_mlp_call(self, X):
    """Verbatim 0.4.29 ``TinyMLP.__call__``."""
    h = (X - self.mu) / self.sd
    for i, (W, b) in enumerate(zip(self.W, self.b)):
        h = h @ W + b
        if i < len(self.W) - 1:
            h = np.maximum(h, 0)
    return 1 / (1 + np.exp(-h[:, 0]))


def _legacy_bank_process(self, x):
    """Verbatim 0.4.29 ``NotchBank.process``."""
    x = np.asarray(x, dtype=float).reshape(-1)
    n = self._n
    if self.dirty:
        self._rebuild_dirty()
        self.dirty = False
    if n == 0:
        return x
    y, zf = sosfilt(self._sos[:n], x, zi=self._zi[:n])
    self._zi[:n] = zf
    return y


def _legacy_consume(self, chunk):
    """Verbatim 0.4.29 ``NotchSuppressor._consume``."""
    y = self.bank.process(chunk)
    for cands in self.sc.push(chunk):
        self.now += self.sc.hop / self.sc.fs
        self.bank.tick(self.now, self.sc.hop / self.sc.fs)
        for f, s in self.decide(cands):
            self.bank.hit(f, self.now, s)
            self.log.append((self.now, f))
    return y


def _legacy_suppressor_process(self, x):
    """Verbatim 0.4.29 ``NotchSuppressor.process``."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size == 0:
        return x
    out = np.empty(x.size, dtype=float)
    i = 0
    while i < len(x):
        until_frame = self.sc.hop - self.sc.pending
        if until_frame <= 0:
            until_frame = self.sc.hop
        n = min(len(x) - i, until_frame)
        out[i:i + n] = self._consume(x[i:i + n])
        i += n
    return out


def _legacy_v0_decide(self, cands):
    """Verbatim 0.4.29 ``NullynV0.decide``."""
    if not cands:
        self._persistent([], self.need)
        return []
    X = np.array([c["x"] for c in cands])
    p = self.model(X)
    fl = [c["f"] for c, pi in zip(cands, p) if pi >= self.thr]
    return [(f, 1.0) for f in self._persistent(fl, self.need)]


def _legacy_analyze(self):
    """0.4.29 ``SideChain.analyze`` (argsort + allocating n_strong)."""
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
        km1 = self._km1[:m]
        kp1 = self._kp1[:m]
        a = self._pa[:m]
        b = self._pb[:m]
        c = self._pc[:m]
        np.subtract(k, 1, out=km1)
        np.add(k, 1, out=kp1)
        np.take(P, km1, out=a)
        np.take(P, k, out=b)
        np.take(P, kp1, out=c)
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
        m = len(k)
        b = self._pb[:m]
        order = np.argsort(b)
        n_strong = int(np.sum(b > meanP + 20))
        n_take = NCAND if m > NCAND else m
        for t in range(n_take):
            kk = k[order[m - 1 - t]]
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


class LegacyBank0429(NotchBank):
    process = _legacy_bank_process


class LegacySideChain0429(SideChain):
    analyze = _legacy_analyze


def _install_legacy_bank(proc):
    bank = proc.bank
    proc.bank = LegacyBank0429(
        fs=bank.fs, max_notches=bank.max, q=bank.q, first_db=bank.first,
        step_db=bank.step, min_db=bank.min, hold_s=bank.hold,
        release_db_per_s=bank.rel,
    )
    return proc


class LegacyClassic0429(ClassicNotch):
    _consume = _legacy_consume
    process = _legacy_suppressor_process

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        _install_legacy_bank(self)
        self.sc = LegacySideChain0429(self.fs)

    def reset(self):
        super().reset()
        _install_legacy_bank(self)
        self.sc = LegacySideChain0429(self.fs)


class LegacyV00429(NullynV0):
    _consume = _legacy_consume
    process = _legacy_suppressor_process
    decide = _legacy_v0_decide

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        _install_legacy_bank(self)
        self.sc = LegacySideChain0429(self.fs)

    def reset(self):
        super().reset()
        _install_legacy_bank(self)
        self.sc = LegacySideChain0429(self.fs)


def _cands_bytes(frames):
    return [[{key: np.asarray(v).tobytes() for key, v in c.items()} for c in fr]
            for fr in frames]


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


def _signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.4, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    x[n // 3:n // 3 + fs // 10] += 0.5 * rng.standard_normal(fs // 10)
    return x


def _engine_digest(fs, mode, detector="nullyn_v0", seconds=1.0, seed=1080):
    rng = np.random.default_rng(seed + int(fs) + sum(map(ord, mode + detector)))
    eng = NullynEngine(fs=fs, mode=mode, detector=detector, soundcheck_s=0.0)
    B = eng.block if mode != "notch" else max(8, int(round(4e-3 * fs)))
    n = int(seconds * fs) // B * B
    h = hashlib.sha256()
    t = np.arange(n) / fs
    src = 0.04 * rng.standard_normal(n) + 0.15 * np.sin(2 * np.pi * 1250 * t)
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    ymax = 0.0
    for i in range(0, n, B):
        mic = src[i:i + B] + 0.6 * hist[:B]
        ref = hist[:B].copy() if mode != "notch" else None
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        h.update(y.tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
        ymax = max(ymax, float(np.max(np.abs(y))) if y.size else 0.0)
    return h.hexdigest(), eng.stats(), ymax


# ---------------------------------------------------------------------------
# sosfilt_into
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 1, 4, 12, 24])
@pytest.mark.parametrize("n", [0, 1, 64, 192])
def test_sosfilt_into_matches_sosfilt(k, n):
    rng = np.random.default_rng(108 + k * 10 + n)
    sos = _sos(k)
    x = rng.standard_normal(n)
    zi0 = rng.standard_normal((k, 2)) * 0.01 if k else np.zeros((0, 2))
    out = np.empty(n, dtype=np.float64)
    zi = zi0.copy()
    if n == 0 or k == 0:
        # SciPy sosfilt rejects empty blocks and empty cascades; the
        # in-place helper copies ``x`` (or leaves an empty ``out``) and
        # keeps ``zi``.
        got = sosfilt_into(sos, x, out, zi)
        assert got is out
        if n:
            assert out.tobytes() == np.asarray(x, dtype=np.float64).tobytes()
        assert zi.tobytes() == np.asarray(zi0, dtype=np.float64).tobytes()
        if accel.HAS_NUMBA:
            y_ref, z_ref = sosfilt(sos, x, zi=zi0.copy())
            if n:
                assert out.tobytes() == np.asarray(y_ref, dtype=np.float64).reshape(-1).tobytes()
            assert zi.tobytes() == np.asarray(z_ref, dtype=np.float64).tobytes()
        return
    y_ref, z_ref = sosfilt(sos, x, zi=zi0.copy())
    got = sosfilt_into(sos, x, out, zi)
    assert got is out
    assert out.tobytes() == np.asarray(y_ref, dtype=np.float64).reshape(-1).tobytes()
    assert zi.tobytes() == np.asarray(z_ref, dtype=np.float64).tobytes()


@pytest.mark.skipif(not accel.HAS_NUMBA,
                    reason="SciPy sosfilt requires a0 == 1; the fallback matches SciPy")
@pytest.mark.parametrize("k", [1, 3, 8])
def test_sosfilt_into_normalises_a0(k):
    rng = np.random.default_rng(3 + k)
    sos = _sos(k)
    x = rng.standard_normal(96)
    zi0 = rng.standard_normal((k, 2)) * 0.01
    scaled = sos.copy()
    scaled[:, :] *= 2.0
    y_ref, z_ref = sosfilt(scaled, x, zi=zi0.copy())
    out = np.empty_like(x)
    zi = zi0.copy()
    sosfilt_into(scaled, x, out, zi)
    assert out.tobytes() == np.asarray(y_ref).tobytes()
    assert zi.tobytes() == np.asarray(z_ref).tobytes()
    y_n, z_n = sosfilt(_sos(k), x, zi=zi0.copy())
    np.testing.assert_allclose(out, y_n, rtol=0, atol=1e-12)
    np.testing.assert_allclose(zi, z_n, rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 4])
def test_sosfilt_into_out_aliases_x(k):
    rng = np.random.default_rng(11 + k)
    sos = _sos(k)
    x = rng.standard_normal(80)
    zi0 = rng.standard_normal((k, 2)) * 0.01
    y_ref, z_ref = sosfilt(sos, x, zi=zi0.copy())
    buf = x.copy()
    zi = zi0.copy()
    sosfilt_into(sos, buf, buf, zi)
    assert buf.tobytes() == np.asarray(y_ref).tobytes()
    assert zi.tobytes() == np.asarray(z_ref).tobytes()


@pytest.mark.parametrize("k", [2, 6])
def test_sosfilt_into_noncontiguous_input(k):
    rng = np.random.default_rng(19 + k)
    sos = _sos(k)
    base = rng.standard_normal(128)
    x = base[::2]
    assert not x.flags.c_contiguous
    zi0 = rng.standard_normal((k, 2)) * 0.01
    y_ref, z_ref = sosfilt(sos, x, zi=zi0.copy())
    out = np.empty(x.size, dtype=np.float64)
    zi = zi0.copy()
    sosfilt_into(sos, x, out, zi)
    assert out.tobytes() == np.asarray(y_ref).reshape(-1).tobytes()
    assert zi.tobytes() == np.asarray(z_ref).tobytes()


def test_sosfilt_into_updates_zi_in_place():
    rng = np.random.default_rng(21)
    sos = _sos(4)
    x = rng.standard_normal(64)
    zi = rng.standard_normal((4, 2)) * 0.01
    zi_id = id(zi)
    out = np.empty(64)
    sosfilt_into(sos, x, out, zi)
    assert id(zi) == zi_id
    y2, z2 = sosfilt(sos, rng.standard_normal(64), zi=zi)
    # second block continues from the updated state
    out2 = np.empty(64)
    x2 = rng.standard_normal(64)
    zi_b = zi.copy()
    y_ref, z_ref = sosfilt(sos, x2, zi=zi.copy())
    sosfilt_into(sos, x2, out2, zi_b)
    assert out2.tobytes() == np.asarray(y_ref).tobytes()
    assert zi_b.tobytes() == np.asarray(z_ref).tobytes()
    assert y2.shape == (64,)
    assert z2.shape == (4, 2)


def test_sosfilt_still_does_not_modify_callers_state():
    sos = _sos(2)
    zi = np.array([[0.1, -0.2], [0.3, 0.4]])
    zi0 = zi.copy()
    y, z = sosfilt(sos, np.linspace(-1, 1, 64), zi)
    assert np.array_equal(zi, zi0)
    assert not np.array_equal(z, zi0)
    assert y.shape == (64,)


@pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba is not installed")
def test_sosfilt_inplace_kernel_matches_allocating_kernel():
    rng = np.random.default_rng(1081)
    sos = np.ascontiguousarray(_sos(5))
    x = np.ascontiguousarray(rng.standard_normal(192))
    zi_a = np.ascontiguousarray(rng.standard_normal((5, 2)) * 0.01)
    zi_b = zi_a.copy()
    y = accel._sosfilt_nb(sos, x, zi_a)
    out = np.empty_like(x)
    accel._sosfilt_inplace_nb(sos, x, out, zi_b)
    assert out.tobytes() == y.tobytes()
    assert zi_b.tobytes() == zi_a.tobytes()
    # py_func path, including a0 != 1
    scaled = sos.copy()
    scaled *= 2.0
    zi_c = zi_a.copy()
    zi_d = zi_a.copy()
    y2 = accel._sosfilt_nb.py_func(scaled, x, zi_c)
    out2 = np.empty_like(x)
    accel._sosfilt_inplace_nb.py_func(scaled, x, out2, zi_d)
    assert out2.tobytes() == np.asarray(y2).tobytes()
    assert zi_d.tobytes() == zi_c.tobytes()


@pytest.mark.skipif(not accel.HAS_NUMBA, reason="numba is not installed")
def test_warmup_compiles_inplace_kernel():
    accel.warmup()
    assert accel._sosfilt_inplace_nb.nopython_signatures


def test_sosfilt_into_scipy_fallback_in_subprocess():
    """NULLYN_NUMBA=0 still writes SciPy's result into out and zi."""
    code = (
        "import numpy as np\n"
        "from nullyn.filters import peaking_eq\n"
        "import nullyn._accel as a\n"
        "assert a.HAS_NUMBA is False\n"
        "sos = np.array([np.r_[peaking_eq(800 + 250 * i, -9.0, 20.0, 48000.0)]"
        " for i in range(4)], dtype=np.float64)\n"
        "x = np.linspace(-1, 1, 96)\n"
        "zi0 = np.zeros((4, 2))\n"
        "y, z = a.sosfilt(sos, x, zi=zi0)\n"
        "out = np.empty_like(x)\n"
        "zi = zi0.copy()\n"
        "a.sosfilt_into(sos, x, out, zi)\n"
        "assert out.tobytes() == np.asarray(y).tobytes()\n"
        "assert zi.tobytes() == np.asarray(z).tobytes()\n"
        "buf = x.copy(); zi = zi0.copy()\n"
        "a.sosfilt_into(sos, buf, buf, zi)\n"
        "assert buf.tobytes() == np.asarray(y).tobytes()\n"
        "xnc = np.repeat(x, 2)[::2]\n"
        "out = np.empty_like(x); zi = zi0.copy()\n"
        "a.sosfilt_into(sos, xnc, out, zi)\n"
        "assert out.tobytes() == np.asarray(y).tobytes()\n"
        "empty = np.zeros((0, 6)); zi = np.zeros((0, 2)); out = np.empty_like(x)\n"
        "a.sosfilt_into(empty, x, out, zi)\n"
        "assert out.tobytes() == np.asarray(x, dtype=np.float64).tobytes()\n"
        "print('ok')\n"
    )
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# NotchBank / NotchSuppressor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs", RATES)
def test_notch_bank_process_out_matches_v0429(fs):
    new = NotchBank(fs=fs)
    old = LegacyBank0429(fs=fs)
    rng = np.random.default_rng(1082 + int(fs))
    B = max(8, int(round(4e-3 * fs)))
    into = NotchBank(fs=fs)
    for i, f0 in enumerate((400.0, 900.0, 1600.0, 2500.0, 3700.0)):
        new.hit(f0, now=0.01 * i)
        old.hit(f0, now=0.01 * i)
        into.hit(f0, now=0.01 * i)
        x = rng.standard_normal(B)
        y_old = old.process(x)
        y_new = new.process(x)
        out = np.empty(B)
        y_into = into.process(x, out=out)
        assert y_new.tobytes() == y_old.tobytes()
        assert y_into is out
        assert y_into.tobytes() == y_old.tobytes()
        assert new.zi.tobytes() == old.zi.tobytes()
        assert into.zi.tobytes() == old.zi.tobytes()


@pytest.mark.parametrize("fs", RATES)
def test_notch_bank_zero_notches_out_copies(fs):
    bank = NotchBank(fs=fs)
    x = np.linspace(-0.2, 0.3, 32)
    y = bank.process(x)
    np.testing.assert_array_equal(y, x)
    out = np.empty(32)
    got = bank.process(x, out=out)
    assert got is out
    np.testing.assert_array_equal(out, x)


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("cls, legacy", [
    (ClassicNotch, LegacyClassic0429),
    (NullynV0, LegacyV00429),
])
def test_suppressor_process_matches_v0429(fs, cls, legacy):
    new, old = cls(fs=fs), legacy(fs=fs)
    x = _signal(fs, 1.2, 1083 + int(fs))
    B = max(8, int(round(4e-3 * fs)))
    i = 0
    while i < x.size:
        n = min(B, x.size - i)
        ya = new.process(x[i:i + n])
        yb = old.process(x[i:i + n])
        assert ya.tobytes() == yb.tobytes()
        i += n
    assert new.bank.n_created == old.bank.n_created
    assert [(n["f"], n["g"]) for n in new.bank.notches] == [
        (n["f"], n["g"]) for n in old.bank.notches
    ]
    assert new.log == old.log


def test_consume_into_matches_consume():
    a, b = NullynV0(fs=16000), LegacyV00429(fs=16000)
    rng = np.random.default_rng(1084)
    hop = a.sc.hop
    for _ in range(12):
        chunk = 0.2 * rng.standard_normal(hop)
        dst = np.empty(hop)
        a._consume_into(chunk, dst)
        yb = b._consume(chunk)
        assert dst.tobytes() == yb.tobytes()
    assert a.bank.n_created == b.bank.n_created


# ---------------------------------------------------------------------------
# TinyMLP / NullynV0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 2, 3, NCAND, NCAND + 1, NCAND + 4, 16])
def test_tinymlp_call_matches_v0429_and_does_not_alias(m):
    params = load_detector_params("v0")
    model = TinyMLP(params)
    rng = np.random.default_rng(1085 + m)
    X = rng.standard_normal((m, 17))
    got = model(X)
    ref = _legacy_mlp_call(model, X)
    assert got.tobytes() == ref.tobytes()
    assert got.shape == (m,)
    assert not np.shares_memory(got, model._out)
    assert not np.shares_memory(got, model._X)
    held = got.copy()
    X2 = rng.standard_normal((min(m, NCAND) or 1, 17))
    _ = model(X2)
    if m <= NCAND:
        np.copyto(model._X[:m], X)
        model._predict_inplace(m)
    assert got.tobytes() == held.tobytes()


@pytest.mark.parametrize("m", [1, 2, NCAND])
def test_tinymlp_predict_inplace_matches_call(m):
    params = load_detector_params("v0")
    model = TinyMLP(params)
    rng = np.random.default_rng(1086 + m)
    X = rng.standard_normal((m, 17))
    ref = _legacy_mlp_call(model, X)
    np.copyto(model._X[:m], X)
    got = model._predict_inplace(m)
    assert got.tobytes() == ref.tobytes()
    # matmul / sigmoid identities used by the scratch path
    h = (X - model.mu) / model.sd
    W = model.W[0]
    y1 = h @ W
    y2 = np.empty((m, W.shape[1]))
    np.matmul(h, W, out=y2)
    assert y1.tobytes() == y2.tobytes()
    z = rng.standard_normal(m)
    p1 = 1 / (1 + np.exp(-z))
    p2 = np.empty(m)
    np.negative(z, out=p2)
    np.exp(p2, out=p2)
    p2 += 1.0
    np.divide(1.0, p2, out=p2)
    assert p1.tobytes() == p2.tobytes()


def test_tinymlp_scratch_sized_for_ncand():
    model = TinyMLP(load_detector_params("v0"))
    assert model._X.shape[0] == NCAND
    assert model._out.shape == (NCAND,)
    assert model._X.dtype == np.float64
    assert model._h.dtype == np.float64
    assert model._out.dtype == np.float64


@pytest.mark.parametrize("m", [0, 1, 3, NCAND, NCAND + 2])
def test_nullyn_v0_decide_matches_v0429(m):
    new, old = NullynV0(fs=16000), LegacyV00429(fs=16000)
    rng = np.random.default_rng(1087 + m)
    if m == 0:
        cands = []
    else:
        cands = [dict(f=400.0 + 80.0 * i, x=rng.standard_normal(17), k=10 + i)
                 for i in range(m)]
        # howl-like rows so the classifier can fire
        for c in cands:
            c["x"][:] = np.array([
                25.0, 20.0, 25.0, 20.0, 1.0, 2.0, 2.0, 0.05, 0.2,
                20.0, 1.0, 2.0, 0.0, 15.0, 1.0, 1.0, 0.0,
            ])
            c["x"] += 0.01 * rng.standard_normal(17)
    for _ in range(3):
        a = new.decide(cands)
        b = old.decide(cands)
        assert a == b
    assert new.persist == old.persist


# ---------------------------------------------------------------------------
# SideChain.analyze
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 2, 5, 8, 20, 40, 80])
def test_top_peak_index_matches_argsort(m):
    rng = np.random.default_rng(1088 + m)
    n_take = NCAND if m > NCAND else m
    for trial in range(40):
        b = rng.standard_normal(m)
        if trial % 2 == 0 and m > 1:
            b[rng.integers(0, m, size=min(8, m))] = 1.25
        want = list(np.argsort(b)[::-1][:n_take])
        got = list(_top_peak_index(b, m, n_take))
        assert got == want


def test_n_strong_count_nonzero_matches_sum():
    rng = np.random.default_rng(1089)
    for m in (1, 7, 40, 90):
        b = rng.uniform(-10, 40, size=m)
        meanP = 5.0
        sb = np.empty(m, dtype=bool)
        np.greater(b, meanP + 20, out=sb)
        assert int(np.count_nonzero(sb)) == int(np.sum(b > meanP + 20))


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("seed", [0, 1])
def test_analyze_matches_v0429(fs, seed):
    new, old = SideChain(fs), LegacySideChain0429(fs)
    x = _signal(fs, 2.0, seed)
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
    assert n_cands > 50
    assert new.hist.tobytes() == old.hist.tobytes()
    assert new.pk_hist.tobytes() == old.pk_hist.tobytes()
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()


def test_analyze_equal_magnitude_peaks_keep_v0429_candidate_order():
    new, old = SideChain(16000), LegacySideChain0429(16000)
    n = new.nfft
    t = np.arange(4 * n) / 16000.0
    x = 0.01 * np.random.default_rng(1043).standard_normal(t.size)
    for hz in (500, 1000, 1500, 2000, 2500, 3000, 3500):
        x += 0.2 * np.sin(2 * np.pi * hz * t)
    fa, fb = new.push(x), old.push(x)
    assert _cands_bytes(fa) == _cands_bytes(fb)
    assert new.fr_hist.tobytes() == old.fr_hist.tobytes()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("mode, detector", [
    ("notch", "nullyn_v0"),
    ("notch", "classic"),
    ("closedloop", "nullyn_v0"),
    ("closedloop", "classic"),
])
def test_engine_matches_v0429(fs, mode, detector, monkeypatch):
    monkeypatch.setattr(notch_mod, "SideChain", LegacySideChain0429)
    if detector == "classic":
        monkeypatch.setattr(notch_mod, "ClassicNotch", LegacyClassic0429)
        monkeypatch.setattr("nullyn.engine.ClassicNotch", LegacyClassic0429)
    else:
        monkeypatch.setattr(notch_mod, "NullynV0", LegacyV00429)
        monkeypatch.setattr("nullyn.engine.NullynV0", LegacyV00429)
    old_sha, old_stats, _ = _engine_digest(fs, mode, detector)
    monkeypatch.undo()
    new_sha, new_stats, _ = _engine_digest(fs, mode, detector)
    assert new_sha == old_sha
    assert new_stats["notches_created"] == old_stats["notches_created"]


# ---------------------------------------------------------------------------
# Allocations (relative to 0.4.29, not a fixed KiB ceiling)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs", RATES)
def test_analyze_allocation_below_v0429(fs):
    new, old = SideChain(fs), LegacySideChain0429(fs)
    x = _signal(fs, 1.0, 6)
    new.push(x)
    old.push(x)
    hop = new.hop

    def run_new():
        new.analyze()
        new.push(x[:hop])

    def run_old():
        old.analyze()
        old.push(x[:hop])

    new_peaks = _peak_bytes(run_new, n=10)
    old_peaks = _peak_bytes(run_old, n=10)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    assert np.median(new_peaks) < np.median(old_peaks), shown


def _engine_block_peaks(fs, detector_cls, n_warm=40, n_meas=40, seed=1090):
    eng = NullynEngine(fs=fs, mode="notch", detector="nullyn_v0", soundcheck_s=0.0)
    # Rebuild the notch processor with the requested class so a legacy
    # suppressor can sit behind the same engine wrapper.
    eng.notch = detector_cls(fs=fs)
    # Plant notches so every measured block runs the cascade, not the
    # n == 0 pass-through (whose allocation does not change).
    for f0 in (800.0, 1500.0, 2400.0, 3600.0):
        eng.notch.bank.hit(f0, now=0.0)
    B = max(8, int(round(4e-3 * fs)))
    rng = np.random.default_rng(seed + fs)
    blocks = []
    for i in range(n_warm + n_meas):
        t = (np.arange(B) + i * B) / fs
        blocks.append(0.05 * rng.standard_normal(B) + 0.2 * np.sin(2 * np.pi * 1500 * t))
    for x in blocks[:n_warm]:
        eng.process(x)
    assert eng.notch.bank._n > 0
    peaks = []
    tracemalloc.start()
    try:
        for x in blocks[n_warm:]:
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            eng.process(x)
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    return peaks


@pytest.mark.parametrize("fs", RATES)
def test_notch_block_allocation_below_v0429(fs):
    new_peaks = _engine_block_peaks(fs, NullynV0)
    old_peaks = _engine_block_peaks(fs, LegacyV00429)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    # Frame blocks (the max) drop once argsort / MLP temporaries go away.
    # The numba path also drops the non-frame median by writing the cascade
    # into the suppressor output. SciPy sosfilt still allocates its own
    # output, so there the median only has to stay at or under 0.4.29.
    # Compare against 0.4.29 rather than a fixed KiB ceiling.
    assert max(new_peaks) < max(old_peaks), shown
    if accel.HAS_NUMBA:
        assert np.median(new_peaks) < np.median(old_peaks), shown
    else:
        # SciPy still allocates the cascade output. Median stays within a
        # small copy of the 0.4.29 peak; the frame-block max still falls.
        assert np.median(new_peaks) <= np.median(old_peaks) + 512, shown


@pytest.mark.parametrize("fs", RATES)
def test_notch_bank_allocation_below_v0429(fs):
    new, old = NotchBank(fs=fs), LegacyBank0429(fs=fs)
    for f0 in (800.0, 1500.0, 2400.0, 3600.0):
        new.hit(f0, 0.0)
        old.hit(f0, 0.0)
    B = max(8, int(round(4e-3 * fs)))
    rng = np.random.default_rng(1092 + fs)
    x = rng.standard_normal(B)
    new.process(x)
    old.process(x)
    out = np.empty(B)

    def run_new():
        new.process(x, out=out)

    def run_old():
        old.process(x)

    new_peaks = _peak_bytes(run_new, n=12)
    old_peaks = _peak_bytes(run_old, n=12)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    if accel.HAS_NUMBA:
        assert np.median(new_peaks) < np.median(old_peaks), shown
    else:
        # SciPy still allocates the cascade output; writing it into ``out``
        # must not exceed the 0.4.29 peak by more than the copy.
        assert np.median(new_peaks) <= np.median(old_peaks) + 4096, shown


def test_decide_allocation_below_v0429():
    new, old = NullynV0(fs=16000), LegacyV00429(fs=16000)
    rng = np.random.default_rng(1091)
    cands = [dict(f=800.0 + 50 * i, x=rng.standard_normal(17), k=20 + i)
             for i in range(NCAND)]
    new_peaks = _peak_bytes(lambda: new.decide(cands), n=12)
    old_peaks = _peak_bytes(lambda: old.decide(cands), n=12)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    assert np.median(new_peaks) < np.median(old_peaks), shown
