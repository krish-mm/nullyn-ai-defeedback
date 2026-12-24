"""Issue #110: O(m) top-k peak selection, bit-identical to 0.4.30.

``_top_peak_index`` must match ``np.argsort(b[:m])[::-1][:n_take]`` on every
input the side-chain can produce, including ties, NaN, infinities, and
non-contiguous buffers. Engine and ``SideChain.analyze`` output stay
SHA-256 identical to an argsort reference at 16 kHz and 48 kHz.
"""
import hashlib
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

import nullyn.features as feat_mod
from nullyn.engine import NullynEngine
from nullyn.features import NCAND, SideChain, _top_peak_index

RATES = [16000, 48000]


def _want(b, m, n_take):
    """Reference: ``[int(i) for i in np.argsort(b[:m])[::-1][:n_take]]``."""
    if n_take <= 0 or m <= 0:
        return []
    take = m if n_take > m else n_take
    return [int(i) for i in np.argsort(np.asarray(b[:m]))[::-1][:take]]


def _assert_match(b, m, n_take):
    got = list(_top_peak_index(b, m, n_take))
    want = _want(b, m, n_take)
    assert got == want, (got, want, np.asarray(b)[:m], m, n_take)
    return got


def _legacy_top_peak_index_0430(b, m, n_take):
    """Verbatim 0.4.30 selection: O(m^2) tie scan, then heap or argsort."""
    for i in range(m):
        vi = b[i]
        for j in range(i + 1, m):
            if b[j] == vi:
                order = np.argsort(b[:m])
                return [int(order[m - 1 - t]) for t in range(n_take)]
    import heapq
    return heapq.nlargest(n_take, range(m), key=b.__getitem__)


def _argsort_top_peak_index(b, m, n_take):
    if n_take <= 0 or m <= 0:
        return []
    take = m if n_take > m else n_take
    order = np.argsort(b[:m])
    return [int(order[m - 1 - j]) for j in range(take)]


# ---------------------------------------------------------------------------
# _top_peak_index vs np.argsort
# ---------------------------------------------------------------------------

def test_empty_and_nonpositive_take_return_empty():
    b = np.array([3.0, 1.0, 2.0])
    assert _top_peak_index(b, 3, 0) == []
    assert _top_peak_index(b, 3, -1) == []
    assert _top_peak_index(b, 0, 5) == []
    assert _top_peak_index(b, -2, 5) == []
    assert _top_peak_index(np.array([]), 0, 1) == []


def test_m_equals_one():
    _assert_match(np.array([4.5]), 1, 1)
    _assert_match(np.array([4.5]), 1, 5)
    _assert_match(np.array([-np.inf]), 1, 1)
    _assert_match(np.array([np.inf]), 1, 1)
    _assert_match(np.array([np.nan]), 1, 1)


@pytest.mark.parametrize("m, n_take", [
    (1, 1), (2, 5), (3, 5), (5, 5), (5, 8), (6, 5), (8, 5),
])
def test_m_le_n_take_and_small_frames(m, n_take):
    rng = np.random.default_rng(1100 + m * 10 + n_take)
    b = rng.standard_normal(m)
    _assert_match(b, m, n_take)
    b_tie = b.copy()
    if m > 1:
        b_tie[0] = b_tie[1] = 1.25
        _assert_match(b_tie, m, n_take)


def test_unique_values_match_argsort():
    rng = np.random.default_rng(1101)
    for m in (1, 2, 5, 6, 20, 80, 180):
        n_take = NCAND if m > NCAND else m
        b = rng.permutation(np.linspace(-3.0, 4.0, m))
        _assert_match(b, m, n_take)


def test_ties_within_top_n_take_match_argsort():
    # Two equal maxima, then unique tail.
    b = np.array([1.0, 9.0, 3.0, 9.0, 2.0, 8.0, 0.5, 7.0])
    _assert_match(b, b.size, 5)
    # All of the top 5 share a plateau with unique values below.
    b = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 1.0, 0.0, -1.0])
    _assert_match(b, b.size, 5)


def test_tie_at_n_take_cutoff_matches_argsort():
    # n_take = 5: ranks 5 and 6 (0-based 4 and 5 of the descending order) tie.
    b = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 6.0, 1.0, 0.0, -2.0])
    got = _assert_match(b, b.size, 5)
    assert set(got) == {0, 1, 2, 3, 4} or set(got) == {0, 1, 2, 3, 5}


def test_ties_strictly_below_cutoff_use_fast_path(monkeypatch):
    # Top 6 values unique and strictly decreasing; a tie sits at ranks 7 and 8.
    b = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 1.0, 1.0, 0.0, -3.0])
    n_take = 5

    def boom(*_a, **_k):
        raise AssertionError("fast path must not call np.argsort")

    monkeypatch.setattr(feat_mod.np, "argsort", boom)
    got = list(_top_peak_index(b, b.size, n_take))
    monkeypatch.undo()
    assert got == _want(b, b.size, n_take)


def test_all_equal_array_matches_argsort():
    b = np.full(12, 3.5)
    _assert_match(b, b.size, 5)
    _assert_match(b, b.size, 12)
    _assert_match(np.zeros(7), 7, 3)


def test_infinities_match_argsort():
    b = np.array([-np.inf, 1.0, np.inf, 0.0, -2.0, np.inf, 3.0, -np.inf])
    _assert_match(b, b.size, 5)
    _assert_match(np.array([np.inf, np.inf, 1.0, 0.0]), 4, 2)
    _assert_match(np.array([-np.inf, -np.inf, -np.inf, 1.0]), 4, 3)
    _assert_match(np.array([np.inf, -np.inf]), 2, 2)


@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_nan_falls_back_to_argsort(where):
    b = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0])
    if where == "start":
        b[0] = np.nan
    elif where == "middle":
        b[3] = np.nan
    else:
        b[-1] = np.nan
    _assert_match(b, b.size, 5)


def test_negative_values_match_argsort():
    b = np.array([-8.0, -1.5, -3.0, -1.5, -9.0, -0.25, -4.0, -2.0])
    _assert_match(b, b.size, 5)
    rng = np.random.default_rng(1102)
    b = -np.abs(rng.standard_normal(40))
    _assert_match(b, 40, 5)


def test_noncontiguous_slice_matches_argsort():
    base = np.linspace(-5.0, 5.0, 80)
    nc = base[::2]
    assert not nc.flags.c_contiguous
    _assert_match(nc, nc.size, 5)
    nc_tie = nc.copy()
    # copy() is contiguous; take a non-contiguous view with a tie instead.
    base2 = np.arange(40, dtype=float)
    base2[4] = base2[10] = 100.0
    view = base2[::2]
    assert not view.flags.c_contiguous
    _assert_match(view, view.size, 5)
    _assert_match(base[::-1], 20, 5)


def test_b_longer_than_m_ignores_the_tail():
    b = np.array([1.0, 8.0, 3.0, 7.0, 2.0, 100.0, 90.0, 80.0])
    got = _assert_match(b, 5, 3)
    assert 5 not in got and 6 not in got and 7 not in got
    b_tie = np.array([4.0, 4.0, 1.0, 0.0, 50.0, 50.0])
    _assert_match(b_tie, 4, 2)


def test_list_input_matches_argsort():
    b = [0.5, 3.0, 1.0, 3.0, -2.0, 2.5, 2.0]
    _assert_match(b, len(b), 5)
    _assert_match([9.0, 1.0, 8.0], 3, 5)


def test_signed_zero_tie_matches_argsort():
    b = np.array([1.0, -0.0, 0.0, 2.0, -1.0, 0.5])
    _assert_match(b, b.size, 4)


@pytest.mark.parametrize("m", [1, 2, 5, 6, 8, 20, 40, 80, 180])
def test_random_trials_match_argsort(m):
    rng = np.random.default_rng(1108 + m)
    n_take = NCAND if m > NCAND else m
    for trial in range(60):
        extra = int(rng.integers(0, 4))
        b = rng.standard_normal(m + extra)
        kind = trial % 6
        if kind == 1 and m > 1:
            b[rng.integers(0, m, size=min(8, m))] = 1.25
        elif kind == 2 and m > n_take:
            order = np.argsort(b[:m])
            b[order[m - n_take - 1]] = 0.5
            b[order[m - n_take]] = 0.5
        elif kind == 3 and m > n_take + 2:
            b[:m] = np.linspace(0.0, 1.0, m)
            b[0] = -10.0
            b[1] = -10.0
        elif kind == 4:
            b[:m] = 2.5
        elif kind == 5:
            b[int(rng.integers(0, m))] = np.nan
        _assert_match(b, m, n_take)
        if extra:
            _assert_match(b, m, n_take)


def test_legacy_0430_agrees_with_new_selection():
    rng = np.random.default_rng(1109)
    for m in (1, 5, 6, 40, 180):
        n_take = NCAND if m > NCAND else m
        for trial in range(30):
            b = rng.standard_normal(m)
            if trial % 2 == 0 and m > 1:
                b[rng.integers(0, m, size=min(6, m))] = 0.75
            assert list(_top_peak_index(b, m, n_take)) == list(
                _legacy_top_peak_index_0430(b, m, n_take)
            )


def test_peaks_tied_is_gone():
    assert not hasattr(feat_mod, "_peaks_tied")
    assert "heapq" not in feat_mod.__dict__


# ---------------------------------------------------------------------------
# SideChain.analyze / NullynEngine.process
# ---------------------------------------------------------------------------

def _signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.4, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    x[n // 3:n // 3 + fs // 10] += 0.5 * rng.standard_normal(fs // 10)
    return x


def _cands_digest(fs, seconds=1.0, seed=1101):
    rng = np.random.default_rng(seed + fs)
    sc = SideChain(fs)
    x = _signal(fs, seconds, seed)
    h = hashlib.sha256()
    n_cands = 0
    i = 0
    while i < x.size:
        step = int(rng.integers(1, 3 * sc.hop))
        frames = sc.push(x[i:i + step])
        for fr in frames:
            h.update(str(len(fr)).encode())
            for c in fr:
                h.update(np.int64(c["k"]).tobytes())
                h.update(np.float64(c["f"]).tobytes())
                h.update(np.asarray(c["x"], dtype=np.float64).tobytes())
                n_cands += 1
        i += step
    h.update(sc.hist.tobytes())
    h.update(sc.pk_hist.tobytes())
    h.update(sc.fr_hist.tobytes())
    h.update(sc.run.tobytes())
    h.update(sc.birth_flux.tobytes())
    h.update(sc.avg.tobytes())
    return h.hexdigest(), n_cands


def _engine_digest(fs, mode, detector="nullyn_v0", seconds=1.0, seed=1100):
    rng = np.random.default_rng(seed + int(fs) + sum(map(ord, mode + detector)))
    eng = NullynEngine(fs=fs, mode=mode, detector=detector, soundcheck_s=0.0)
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
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        h.update(y.tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest(), eng.stats()


@pytest.mark.parametrize("fs", RATES)
def test_analyze_matches_argsort_reference(fs, monkeypatch):
    new_sha, new_n = _cands_digest(fs)
    monkeypatch.setattr(feat_mod, "_top_peak_index", _argsort_top_peak_index)
    ref_sha, ref_n = _cands_digest(fs)
    assert new_sha == ref_sha
    assert new_n == ref_n
    assert new_n > 50


def test_analyze_equal_magnitude_peaks_match_argsort(monkeypatch):
    fs = 16000
    n = SideChain(fs).nfft * 4
    t = np.arange(n) / float(fs)
    x = 0.01 * np.random.default_rng(1043).standard_normal(t.size)
    for hz in (500, 1000, 1500, 2000, 2500, 3000, 3500):
        x += 0.2 * np.sin(2 * np.pi * hz * t)

    def digest():
        sc = SideChain(fs)
        frames = sc.push(x)
        h = hashlib.sha256()
        for fr in frames:
            for c in fr:
                h.update(np.int64(c["k"]).tobytes())
                h.update(np.asarray(c["x"], dtype=np.float64).tobytes())
        h.update(sc.fr_hist.tobytes())
        return h.hexdigest()

    new_sha = digest()
    monkeypatch.setattr(feat_mod, "_top_peak_index", _argsort_top_peak_index)
    assert digest() == new_sha


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("mode", ["notch", "closedloop"])
def test_engine_matches_argsort_reference(fs, mode, monkeypatch):
    new_sha, new_stats = _engine_digest(fs, mode)
    monkeypatch.setattr(feat_mod, "_top_peak_index", _argsort_top_peak_index)
    ref_sha, ref_stats = _engine_digest(fs, mode)
    assert new_sha == ref_sha
    assert new_stats["notches_created"] == ref_stats["notches_created"]


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("mode", ["notch", "closedloop"])
def test_engine_matches_v0430_selection(fs, mode, monkeypatch):
    new_sha, new_stats = _engine_digest(fs, mode)
    monkeypatch.setattr(feat_mod, "_top_peak_index", _legacy_top_peak_index_0430)
    old_sha, old_stats = _engine_digest(fs, mode)
    assert new_sha == old_sha
    assert new_stats["notches_created"] == old_stats["notches_created"]


def test_analyze_and_engine_match_with_numba_disabled():
    """NULLYN_NUMBA=0 keeps the same SHA-256 as the argsort reference."""
    code = r"""
import hashlib
import numpy as np
import nullyn._accel as accel
import nullyn.features as feat_mod
from nullyn.engine import NullynEngine
from nullyn.features import SideChain, _top_peak_index as orig_top

assert accel.HAS_NUMBA is False

def argsort_top(b, m, n_take):
    if n_take <= 0 or m <= 0:
        return []
    take = m if n_take > m else n_take
    order = np.argsort(b[:m])
    return [int(order[m - 1 - j]) for j in range(take)]

def signal(fs, seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.03 * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 1500 * t) * np.clip(t - 0.4, 0, None)
    x += 0.1 * np.sin(2 * np.pi * (440 + 30 * t) * t)
    x[n // 3:n // 3 + fs // 10] += 0.5 * rng.standard_normal(fs // 10)
    return x

def analyze_digest(fs, seconds=1.0, seed=1101):
    rng = np.random.default_rng(seed + fs)
    sc = SideChain(fs)
    x = signal(fs, seconds, seed)
    h = hashlib.sha256()
    i = 0
    while i < x.size:
        step = int(rng.integers(1, 3 * sc.hop))
        frames = sc.push(x[i:i + step])
        for fr in frames:
            h.update(str(len(fr)).encode())
            for c in fr:
                h.update(np.int64(c["k"]).tobytes())
                h.update(np.float64(c["f"]).tobytes())
                h.update(np.asarray(c["x"], dtype=np.float64).tobytes())
        i += step
    h.update(sc.hist.tobytes())
    h.update(sc.avg.tobytes())
    return h.hexdigest()

def engine_digest(fs, mode, seconds=1.0, seed=1100):
    rng = np.random.default_rng(seed + int(fs) + sum(map(ord, mode + "nullyn_v0")))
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
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        h.update(y.tobytes())
        hist[:-B] = hist[B:]
        hist[-B:] = y
    return h.hexdigest()

for fs in (16000, 48000):
    feat_mod._top_peak_index = orig_top
    new_a = analyze_digest(fs)
    feat_mod._top_peak_index = argsort_top
    ref_a = analyze_digest(fs)
    assert new_a == ref_a, (fs, new_a, ref_a)
    for mode in ("notch", "closedloop"):
        feat_mod._top_peak_index = orig_top
        new_e = engine_digest(fs, mode)
        feat_mod._top_peak_index = argsort_top
        ref_e = engine_digest(fs, mode)
        assert new_e == ref_e, (fs, mode, new_e, ref_e)
print("ok")
"""
    env = dict(os.environ, NULLYN_NUMBA="0")
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stdout.strip() == "ok"


# ---------------------------------------------------------------------------
# Allocations (stay at the 0.4.30 level)
# ---------------------------------------------------------------------------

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


def test_top_peak_index_allocation_stays_at_v0430():
    rng = np.random.default_rng(1110)
    b = rng.standard_normal(180)
    m, n_take = 180, NCAND

    def run_new():
        _top_peak_index(b, m, n_take)

    def run_old():
        _legacy_top_peak_index_0430(b, m, n_take)

    def run_argsort():
        order = np.argsort(b[:m])
        return [int(order[m - 1 - j]) for j in range(n_take)]

    new_peaks = _peak_bytes(run_new, n=12)
    old_peaks = _peak_bytes(run_old, n=12)
    argsort_peaks = _peak_bytes(run_argsort, n=12)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks],
             [round(p / 1024, 2) for p in argsort_peaks])
    # Two length-k lists replace the 0.4.30 tie scan; stay within 1 KiB of
    # that path and below a full argsort of 180 peaks.
    assert np.median(new_peaks) <= np.median(old_peaks) + 1024, shown
    assert np.median(new_peaks) < np.median(argsort_peaks) + 256, shown


@pytest.mark.parametrize("fs", RATES)
def test_analyze_allocation_stays_at_v0430(fs, monkeypatch):
    x = _signal(fs, 1.0, 6)
    hop = SideChain(fs).hop

    def measure():
        sc = SideChain(fs)
        sc.push(x)

        def run():
            sc.analyze()
            sc.push(x[:hop])

        return _peak_bytes(run, n=10)

    new_peaks = measure()
    monkeypatch.setattr(feat_mod, "_top_peak_index", _legacy_top_peak_index_0430)
    old_peaks = measure()
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    assert np.median(new_peaks) <= np.median(old_peaks) + 1024, shown
    assert max(new_peaks) <= max(old_peaks) + 2048, shown


def _engine_block_peaks(fs, mode, n_warm=30, n_meas=30, seed=1111):
    eng = NullynEngine(fs=fs, mode=mode, detector="nullyn_v0", soundcheck_s=0.0)
    B = eng.block if mode != "notch" else max(8, int(round(4e-3 * fs)))
    rng = np.random.default_rng(seed + fs + (0 if mode == "notch" else 17))
    blocks = []
    refs = []
    delay = int(0.009 * fs)
    hist = np.zeros(delay + B)
    for i in range(n_warm + n_meas):
        t = (np.arange(B) + i * B) / fs
        src = 0.05 * rng.standard_normal(B) + 0.2 * np.sin(2 * np.pi * 1500 * t)
        mic = src + 0.6 * hist[:B]
        ref = hist[:B].copy() if mode != "notch" else None
        blocks.append(mic)
        refs.append(ref)
        y = np.asarray(eng.process(mic, ref), dtype=np.float64)
        hist[:-B] = hist[B:]
        hist[-B:] = y
    peaks = []
    tracemalloc.start()
    try:
        for mic, ref in zip(blocks[n_warm:], refs[n_warm:]):
            tracemalloc.reset_peak()
            c0 = tracemalloc.get_traced_memory()[0]
            eng.process(mic, ref)
            peaks.append(tracemalloc.get_traced_memory()[1] - c0)
    finally:
        tracemalloc.stop()
    return peaks


@pytest.mark.parametrize("fs, mode", [
    (48000, "closedloop"),
    (16000, "closedloop"),
    (48000, "notch"),
])
def test_engine_block_allocation_stays_at_v0430(fs, mode, monkeypatch):
    new_peaks = _engine_block_peaks(fs, mode)
    monkeypatch.setattr(feat_mod, "_top_peak_index", _legacy_top_peak_index_0430)
    old_peaks = _engine_block_peaks(fs, mode)
    shown = ([round(p / 1024, 2) for p in new_peaks],
             [round(p / 1024, 2) for p in old_peaks])
    assert np.median(new_peaks) <= np.median(old_peaks) + 1024, shown
    assert max(new_peaks) <= max(old_peaks) + 2048, shown
