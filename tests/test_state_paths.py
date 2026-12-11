"""Issue #89: state paths that the 16 kHz quality-gate replay never runs.

The gate replays every run at 16 kHz with one fixed callback size, so notch
eviction / expiry, the side-chain ring wrap (hop not dividing the window),
callback sizes that change between calls and a few argument checks were
never executed. These tests pin them against independent references.
"""
import itertools
import sys

import numpy as np
import pytest
from scipy import signal

import nullyn.engine as engine_mod
from nullyn.engine import NullynEngine, _mono, fifo_delay_samples
from nullyn.features import SideChain
from nullyn.filters import NotchBank, peaking_eq_rows
from nullyn.models import MODEL_FILES, load_classic_config, load_detector_params

from test_ring_fifo import _LegacyEngine, _tone


# --------------------------------------------------------------------------
# NotchBank: eviction when full and expiry compaction
# --------------------------------------------------------------------------

class _PerNotchCascade:
    """Reference bank: one scipy biquad per notch, state keyed by notch identity.

    Coefficients are recomputed from each notch's (f, g) on every call and
    the filter state follows the notch, not its row, so any mix-up when rows
    are shifted or compacted shows up as an output difference.
    """

    def __init__(self, bank):
        self.bank = bank
        self.state = {}
        self._ids = itertools.count()

    def process(self, x):
        y = np.array(x, dtype=float)
        live = {}
        for n in self.bank.notches:
            key = n.setdefault("_ref_id", next(self._ids))
            row = np.empty((1, 6))
            peaking_eq_rows([n["f"]], [n["g"]], self.bank.q, self.bank.fs, row)
            zi = self.state.get(key, np.zeros((1, 2)))
            y, zf = signal.sosfilt(row, y, zi=zi)
            live[key] = zf
        self.state = live
        return y


def _drive_bank(max_notches, hold_s, release, seed, steps=400, merge=True):
    fs = 16000
    hop = 256
    bank = NotchBank(fs=fs, max_notches=max_notches, hold_s=hold_s,
                     release_db_per_s=release)
    ref = _PerNotchCascade(bank)
    rng = np.random.default_rng(seed)
    now, dt = 0.0, hop / fs
    evicted = expired = 0
    worst = 0.0
    for _ in range(steps):
        if rng.random() < 0.3:
            evicted += len(bank.notches) >= bank.max
            bank.hit(float(rng.uniform(200, 6000)), now, strength=float(rng.uniform(1, 2)))
        if merge and bank.notches and rng.random() < 0.2:
            j = int(rng.integers(len(bank.notches)))
            bank.hit(bank.notches[j]["f"] + float(rng.normal(0, 2)), now)
        before = len(bank.notches)
        bank.tick(now, dt)
        expired += before - len(bank.notches)
        assert bank.sos.shape == (len(bank.notches), 6)
        assert bank.zi.shape == (len(bank.notches), 2)
        x = rng.standard_normal(hop)
        worst = max(worst, float(np.max(np.abs(bank.process(x) - ref.process(x)))))
        now += dt
    return bank, worst, evicted, expired


def test_notch_bank_eviction_keeps_state_with_its_notch():
    bank, worst, evicted, expired = _drive_bank(4, hold_s=1e9, release=0.0, seed=2)
    assert evicted > 20 and expired == 0
    assert len(bank.notches) == 4
    assert worst < 1e-12


def test_notch_bank_expiry_compaction_keeps_state_with_its_notch():
    bank, worst, evicted, expired = _drive_bank(64, hold_s=0.05, release=200.0, seed=3)
    assert expired > 20 and evicted == 0
    assert worst < 1e-12


def test_notch_bank_eviction_and_expiry_together():
    bank, worst, evicted, expired = _drive_bank(4, hold_s=0.05, release=200.0, seed=1)
    assert evicted > 0 and expired > 0
    assert worst < 1e-12


def test_notch_bank_eviction_drops_the_shallowest_notch():
    bank = NotchBank(fs=16000, max_notches=3, hold_s=1e9)
    for f in (500.0, 1500.0, 3000.0):
        bank.hit(f, 0.0)
    bank.hit(1500.0, 0.1)  # deepen 1500 Hz
    bank.hit(3000.0, 0.1)
    bank.hit(3000.0, 0.2)  # deepen 3000 Hz further
    bank.hit(5000.0, 0.3)  # full: the shallowest (500 Hz) goes
    assert [round(n["f"]) for n in bank.notches] == [1500, 3000, 5000]
    assert bank.n_created == 4


def test_notch_bank_all_expired_then_process_passes_through():
    bank = NotchBank(fs=16000, hold_s=0.0, release_db_per_s=1000.0)
    bank.hit(1000.0, 0.0)
    bank.process(np.ones(64))
    bank.tick(1.0, 0.1)
    assert bank.notches == [] and bank.sos.shape == (0, 6)
    x = np.random.default_rng(0).standard_normal(64)
    np.testing.assert_array_equal(bank.process(x), x)
    assert not bank._dirty_rows.any()


# --------------------------------------------------------------------------
# SideChain: ring wrap, reset, empty push
# --------------------------------------------------------------------------

def _record_windows(sc):
    bufs = []
    analyze = sc.analyze

    def wrapped():
        bufs.append(sc.buf.copy())
        return analyze()

    sc.analyze = wrapped
    return bufs


@pytest.mark.parametrize("fs", [8000, 22050, 44100, 96000])
def test_sidechain_window_equals_sliding_window_with_mixed_pushes(fs):
    sc = SideChain(fs=fs)
    bufs = _record_windows(sc)
    rng = np.random.default_rng(fs)
    x = rng.standard_normal(int(1.5 * fs))
    sizes = [1, 37, sc.hop - 1, sc.hop, sc.hop + 1, sc.nfft, sc.nfft + 5, 3 * sc.nfft]
    i = 0
    while i < x.size:
        n = int(rng.choice(sizes))
        sc.push(x[i:i + n])
        i += n
    assert len(bufs) == x.size // sc.hop
    padded = np.concatenate([np.zeros(sc.nfft), x])
    for k, buf in enumerate(bufs):
        end = sc.nfft + (k + 1) * sc.hop
        np.testing.assert_array_equal(buf, padded[end - sc.nfft:end])


def test_sidechain_ring_wraps_when_hop_does_not_divide_window():
    sc = SideChain(fs=44100)
    assert sc.nfft % sc.hop != 0
    wraps = 0
    for _ in range(8):
        w = sc._w
        sc.push(np.ones(sc.hop))
        wraps += sc._w < w + sc.hop and sc._w != 0
    assert wraps > 0


def test_sidechain_reset_matches_fresh_instance():
    rng = np.random.default_rng(5)
    x = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(32000) / 16000) + 0.01 * rng.standard_normal(32000)
    used = SideChain(fs=16000)
    used.push(rng.standard_normal(5000))
    used.reset()
    fresh = SideChain(fs=16000)
    a, b = used.push(x), fresh.push(x)
    assert len(a) == len(b) > 0
    for fa, fb in zip(a, b):
        assert len(fa) == len(fb)
        for ca, cb in zip(fa, fb):
            assert (ca["k"], ca["f"]) == (cb["k"], cb["f"])
            np.testing.assert_array_equal(ca["x"], cb["x"])


def test_sidechain_empty_push_is_a_no_op():
    sc = SideChain(fs=16000)
    sc.push(np.ones(100))
    state = (sc.pending, sc._w, sc._ring.copy())
    assert sc.push(np.zeros(0)) == []
    assert (sc.pending, sc._w) == state[:2]
    np.testing.assert_array_equal(sc._ring, state[2])


# --------------------------------------------------------------------------
# NullynEngine: callback sizes that change between calls
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fs,seed", [(16000, 0), (16000, 1), (48000, 2), (48000, 3)])
def test_engine_mixed_callback_sizes_match_legacy_fifo(fs, seed):
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.0, fallback=False)
    new, ref = NullynEngine(**kw), _LegacyEngine(**kw)
    B = new.block
    mic = _tone(fs, 0.5, 1100, seed=20)
    spk = 0.3 * _tone(fs, 0.5, 1100, seed=21)
    rng = np.random.default_rng(seed)
    sizes = [1, 7, B - 1, B, B + 1, 500, 4 * B + 3, 9000]
    a, b = [], []
    i = 0
    while i < mic.size:
        n = min(int(rng.choice(sizes)), mic.size - i)
        ya = new.process(mic[i:i + n], spk[i:i + n])
        assert ya.shape == (n,)
        a.append(ya)
        b.append(ref.process(mic[i:i + n], spk[i:i + n]))
        i += n
    np.testing.assert_array_equal(np.concatenate(a), np.concatenate(b))


def test_engine_output_stash_grows_and_keeps_order():
    eng = NullynEngine(fs=16000, mode="closedloop", soundcheck_s=0.0)
    cap = len(eng._out)
    first = np.arange(10.0)
    eng._out_append(first)
    big = np.arange(10.0, 10.0 + cap + 5)
    eng._out_append(big)
    assert len(eng._out) >= cap + 15 and eng._out_n == cap + 15
    np.testing.assert_array_equal(eng._out[:eng._out_n], np.arange(cap + 15.0))


@pytest.mark.parametrize("fs", [22050, 44100, 96000])
@pytest.mark.parametrize("mode", ["notch", "closedloop"])
def test_engine_runs_at_other_rates(fs, mode):
    eng = NullynEngine(fs=fs, mode=mode, soundcheck_s=0.0)
    x = _tone(fs, 0.3, 1500, seed=4)
    ref = 0.5 * x if mode == "closedloop" else None
    out = [eng.process(x[i:i + 256], None if ref is None else ref[i:i + 256])
           for i in range(0, x.size - 255, 256)]
    y = np.concatenate(out)
    assert y.size == (x.size // 256) * 256
    assert np.isfinite(y).all()


# --------------------------------------------------------------------------
# Argument handling
# --------------------------------------------------------------------------

def test_mono_accepts_column_and_rejects_other_shapes():
    np.testing.assert_array_equal(_mono(np.ones((5, 1)), "x"), np.ones(5))
    with pytest.raises(ValueError, match="mono vector"):
        _mono(np.ones((5, 2)), "mic_block")
    with pytest.raises(ValueError, match="1-D"):
        _mono(np.ones((2, 2, 2)), "mic_block")


def test_engine_accepts_column_vector_blocks():
    a = NullynEngine(fs=16000, mode="closedloop", soundcheck_s=0.0)
    b = NullynEngine(fs=16000, mode="closedloop", soundcheck_s=0.0)
    x = _tone(16000, 0.1, 900, seed=6)[:1024]
    r = 0.3 * x
    np.testing.assert_array_equal(a.process(x[:, None], r[:, None]), b.process(x, r))


@pytest.mark.parametrize("n,block", [(0, 64), (64, 0), (-1, 64)])
def test_fifo_delay_samples_rejects_non_positive(n, block):
    with pytest.raises(ValueError, match="positive"):
        fifo_delay_samples(n, block)


@pytest.mark.parametrize("name", ["nullyn_v0.1", "v0.1", "NULLYN_V0_1"])
def test_detector_v01_aliases(name):
    eng = NullynEngine(fs=16000, mode="notch", detector=name)
    assert eng.notch.name == "nullyn_v0.1"


def test_unknown_detector_rejected():
    with pytest.raises(KeyError, match="unknown detector"):
        NullynEngine(fs=16000, mode="notch", detector="nope")


def test_closedloop_without_canceller_raises():
    eng = NullynEngine(fs=16000, mode="closedloop", soundcheck_s=0.0)
    eng.afc = None
    with pytest.raises(RuntimeError, match="closed-loop mode requested"):
        eng.process(np.zeros(64), np.zeros(64))


def test_closedloop_import_error_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "nullyn.closedloop", None)
    with pytest.raises(ImportError, match="mode='notch'"):
        NullynEngine(fs=16000, mode="closedloop")
    eng = NullynEngine(fs=16000, mode="auto")  # auto falls back to notch only
    assert eng.afc is None


def test_load_detector_params_from_path_and_unknown_name(tmp_path):
    packaged = load_detector_params("v0")
    src = engine_mod.__file__.replace("engine.py", "data/" + MODEL_FILES["v0"])
    from_path = load_detector_params(path=src)
    assert from_path["thr"] == packaged["thr"] and from_path["nparams"] == packaged["nparams"]
    for wa, wb in zip(from_path["W"], packaged["W"]):
        np.testing.assert_array_equal(wa, wb)
    with pytest.raises(KeyError, match="unknown model"):
        load_detector_params("v9")


def test_load_classic_config_from_path(tmp_path):
    cfg = load_classic_config()
    p = tmp_path / "classic.json"
    import json
    p.write_text(json.dumps(cfg))
    assert load_classic_config(p) == cfg


# --------------------------------------------------------------------------
# Demo output and `python -m nullyn`
# --------------------------------------------------------------------------

def test_demo_writes_wav_and_prints(tmp_path, capsys):
    sf = pytest.importorskip("soundfile")
    from nullyn.demo import run_demo
    out = tmp_path / "demo.wav"
    result = run_demo(seconds=2.0, fs=16000, mode="notch", out_wav=str(out), quiet=False)
    text = capsys.readouterr().out
    assert "no processing" in text and "Nullyn AI" in text and str(out) in text
    data, fs = sf.read(str(out))
    assert fs == 16000 and data.shape[1] == 2 and data.shape[0] > 0
    assert result["none"]["howl"]


def test_demo_short_input_reports_no_howl():
    from nullyn.demo import _howl_report
    r = _howl_report(np.zeros(100), np.zeros(100), 16000)
    assert r == dict(howl=False, howl_time_s=0.0, max_excess_db=0.0)


def test_python_dash_m_nullyn_help(monkeypatch, capsys):
    import runpy
    monkeypatch.setattr(sys, "argv", ["nullyn", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("nullyn", run_name="__main__")
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_demo_command_exit_code(monkeypatch):
    from nullyn import cli
    seen = {}

    def fake_run_demo(**kw):
        seen.update(kw)
        return {"ok": seen.get("gain_db", 0) < 10}

    monkeypatch.setattr("nullyn.demo.run_demo", fake_run_demo)
    base = ["demo", "--seconds", "1.5", "--samplerate", "16000", "--mode", "notch", "-q"]
    assert cli.main(base) == 0
    assert seen["seconds"] == 1.5 and seen["fs"] == 16000 and seen["mode"] == "notch"
    assert seen["quiet"] is True and seen["out_wav"] is None
    assert cli.main(base + ["--gain-db", "12"]) == 1


def test_cli_demo_real_run(tmp_path):
    from nullyn import cli
    assert cli.main(["demo", "--seconds", "2", "--mode", "notch", "-q"]) == 0
