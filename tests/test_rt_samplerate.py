"""Simulated sample-rate checks for the opt-in real-time guard (issue #126).

All devices and audio are synthetic. Nothing here measures Dante or DVS.
"""
import sys
import types

import numpy as np
import pytest

from nullyn import cli
from nullyn.engine import NullynEngine
from nullyn.failsafe import FailsafeCallback
from nullyn.rt import RtCallback
from nullyn.samplerate import RateGuardCallback, check_engine, run_checked

MISSING = object()


class Stream:
    def __init__(self, rig, kw):
        self.rig = rig
        self.kw = kw
        self.active = True
        self.closed = False
        self.started = False
        self.latency = (0.001, 0.002)
        if rig.stream_rate is not MISSING:
            self.samplerate = kw["samplerate"] if rig.stream_rate is None else rig.stream_rate

    def __enter__(self):
        self.started = True
        self.audio()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self.closed = True
        self.active = False

    def audio(self):
        n = self.kw["blocksize"]
        indata = np.full((n, self.kw["channels"][0]), 0.01, dtype=np.float32)
        out = np.full((n, self.kw["channels"][1]), 5.0, dtype=np.float32)
        self.kw["callback"](indata, out, n, None, None)
        self.rig.outputs.append(out)


@pytest.fixture
def rig(monkeypatch):
    r = types.SimpleNamespace(
        devices=[
            {"name": "Fake input", "max_input_channels": 4, "max_output_channels": 4,
             "default_samplerate": 48000.0, "hostapi": 0},
            {"name": "Fake output", "max_input_channels": 0, "max_output_channels": 4,
             "default_samplerate": 48000.0, "hostapi": 0},
        ],
        streams=[], outputs=[], checks=[], steps=[], unsupported={}, stream_rate=None,
        now=100.0, engines=0,
    )
    sd = types.ModuleType("sounddevice")
    sd.default = types.SimpleNamespace(device=(0, 1))
    sd.query_devices = lambda device=None, kind=None: r.devices[int(device)]

    def check(kind):
        def f(**kw):
            r.checks.append((kind, kw))
            if kind in r.unsupported:
                raise ValueError(r.unsupported[kind])
        return f

    sd.check_input_settings = check("input")
    sd.check_output_settings = check("output")

    def create(**kw):
        st = Stream(r, kw)
        r.streams.append(st)
        return st

    sd.Stream = create
    r.sd = sd
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    original_engine = cli.NullynEngine

    def engine(*a, **kw):
        r.engines += 1
        return original_engine(*a, **kw)

    monkeypatch.setattr(cli, "NullynEngine", engine)

    original_init = FailsafeCallback.__init__

    def init(self, *a, **kw):
        kw["clock"] = lambda: r.now
        original_init(self, *a, **kw)

    monkeypatch.setattr(FailsafeCallback, "__init__", init)

    def sleep(seconds):
        if not r.steps:
            raise KeyboardInterrupt
        step = r.steps.pop(0)
        r.now += seconds
        st = r.streams[-1]
        if callable(step):
            step(st)
        else:
            st.audio()

    r.sleep = sleep
    monkeypatch.setattr(cli.time, "sleep", sleep)
    return r


ARGS = ["rt", "--input-device", "0", "--output-device", "1",
        "--samplerate", "48000", "--mic-channel", "1", "--ref-channel", "2"]


def set_rate(r, rate):
    for d in r.devices:
        d["default_samplerate"] = float(rate)


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("flags", [
    ["--strict-samplerate"],
    ["--strict-samplerate", "--failsafe", "mute"],
])
def test_matching_rates_run_normally(rig, capsys, rate, flags):
    set_rate(rig, rate)
    rig.steps[:] = ["audio"] * 3
    args = list(ARGS)
    args[args.index("--samplerate") + 1] = str(rate)
    assert cli.main(args + flags) == 0
    st = rig.streams[0]
    assert st.started and st.closed
    assert isinstance(st.kw["callback"], RateGuardCallback)
    assert st.kw["callback"].fault is None
    assert len(rig.outputs) == 4
    expected = {"dtype": "float32", "samplerate": rate}
    assert rig.checks == [
        ("input", dict(expected, device=0, channels=2)),
        ("output", dict(expected, device=1, channels=2)),
    ]
    out = capsys.readouterr().out
    assert "sample-rate guard: strict" in out
    assert "Dante clock sync is not checked" in out


def test_default_still_only_warns(rig, capsys):
    rig.devices[0]["default_samplerate"] = 44100.0
    rig.stream_rate = MISSING
    assert cli.main(ARGS) == 0
    assert type(rig.streams[0].kw["callback"]) is RtCallback
    assert not rig.checks
    assert "WARNING: input device" in capsys.readouterr().out


@pytest.mark.parametrize("index, kind", [(0, "input"), (1, "output")])
@pytest.mark.parametrize("bad", [44100.0, 48048.0, 96000.0, None, 0, -1,
                                 float("nan"), float("inf"), "48000", True])
def test_device_mismatch_refuses_before_engine(rig, index, kind, bad):
    rig.devices[index]["default_samplerate"] = bad
    with pytest.raises(SystemExit) as exc:
        cli.main(ARGS + ["--strict-samplerate"])
    msg = str(exc.value)
    assert "stream not started" in msg
    assert f"{kind} device" in msg
    assert not rig.streams and rig.engines == 0


def test_missing_device_rate_refuses(rig):
    del rig.devices[1]["default_samplerate"]
    with pytest.raises(SystemExit, match="unavailable or invalid"):
        cli.main(ARGS + ["--strict-samplerate"])
    assert not rig.streams


def test_operator_declared_rate(rig):
    assert cli.main(ARGS + ["--expected-samplerate", "48000"]) == 0
    assert isinstance(rig.streams[0].kw["callback"], RateGuardCallback)
    rig.streams.clear()
    with pytest.raises(SystemExit) as exc:
        cli.main(ARGS + ["--expected-samplerate", "96000"])
    assert "requested (--samplerate) sample rate is 48000 Hz; expected 96000 Hz" in str(exc.value)
    assert not rig.streams


@pytest.mark.parametrize("extra", [
    ["--expected-samplerate", "0"],
    ["--expected-samplerate", "-48000"],
    ["--strict-samplerate", "--samplerate", "0"],
])
def test_invalid_requested_rates(rig, extra):
    with pytest.raises(SystemExit, match="invalid"):
        cli.main(ARGS + extra)
    assert not rig.streams


@pytest.mark.parametrize("kind", ["input", "output"])
@pytest.mark.parametrize("failure", ["unsupported", "missing"])
def test_format_check_failure_refuses(rig, kind, failure):
    if failure == "unsupported":
        rig.unsupported[kind] = "Invalid sample rate"
    else:
        delattr(rig.sd, f"check_{kind}_settings")
    with pytest.raises(SystemExit) as exc:
        cli.main(ARGS + ["--strict-samplerate"])
    assert f"{kind} device" in str(exc.value)
    assert not rig.streams


def test_default_devices_are_checked(rig, capsys):
    rig.steps[:] = ["audio"] * 25
    assert cli.main(["rt", "--strict-samplerate"]) == 0
    assert [kw["device"] for _, kw in rig.checks] == [None, None]
    assert "callback CPU" in capsys.readouterr().out


@pytest.mark.parametrize("rate", [44100.0, 96000.0, float("nan"), MISSING])
@pytest.mark.parametrize("failsafe", [None, "mute", "dry"])
def test_opened_stream_mismatch_never_starts(rig, capsys, rate, failsafe):
    rig.stream_rate = rate
    extra = ["--failsafe", failsafe] if failsafe else []
    assert cli.main(ARGS + ["--strict-samplerate"] + extra) == 1
    st = rig.streams[0]
    assert not st.started and st.closed
    assert not rig.outputs
    err = capsys.readouterr().err
    assert "sample" in err.lower()
    if failsafe:
        assert "sample_rate_mismatch" in err
    else:
        assert "SAMPLE RATE" in err


@pytest.mark.parametrize("failsafe", [None, "mute", "dry"])
def test_runtime_mismatch_mutes_closes_and_latches(rig, capsys, failsafe):
    def change(st):
        st.samplerate = 96000.0
        st.audio()

    rig.steps[:] = ["audio", change, "audio"]
    extra = ["--failsafe", failsafe] if failsafe else []
    assert cli.main(ARGS + ["--strict-samplerate"] + extra) == 1
    st = rig.streams[0]
    assert st.closed
    assert rig.steps == ["audio"]
    # The callback in which the change occurred is muted.
    assert not rig.outputs[-1].any()
    cb = st.kw["callback"]
    assert "96000 Hz" in cb.fault
    def restore(s):
        s.samplerate = 48000.0
    restore(st)
    st.audio()
    assert not rig.outputs[-1].any()
    assert "96000 Hz" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["notch", "closedloop"])
@pytest.mark.parametrize("fs", [48000, 96000])
def test_healthy_output_is_byte_identical(mode, fs):
    e1 = NullynEngine(fs=fs, mode=mode)
    e2 = NullynEngine(fs=fs, mode=mode)
    ref = 2 if mode == "closedloop" else None
    plain = RtCallback(e1, e1.block, mic_ch=1, ref_ch=ref, out_ch=1)
    guard = RateGuardCallback(RtCallback(e2, e2.block, mic_ch=1, ref_ch=ref, out_ch=1), fs)
    assert guard.check_stream(types.SimpleNamespace(samplerate=float(fs)))
    rng = np.random.default_rng(20270101)
    for n in (e1.block, e1.block, e1.block // 2, e1.block + 17, 0):
        x = (0.05 * rng.standard_normal((n, 2))).astype(np.float32)
        a = np.full((n, 2), 3.0, dtype=np.float32)
        b = a.copy()
        plain(x, a, n, None, None)
        guard(x, b, n, None, None)
        assert a.tobytes() == b.tobytes()
    assert guard.xruns == plain.xruns
    assert guard.last_times().size == plain.last_times().size


class Recorder:
    def __init__(self):
        self.calls = 0
        self.hook = None

    def __call__(self, indata, outdata, frames, time_info, status):
        self.calls += 1
        outdata.fill(0.5)
        if self.hook:
            self.hook()


def audio(cb):
    out = np.ones((8, 2), dtype=np.float32)
    cb(np.zeros((8, 2), dtype=np.float32), out, 8, None, None)
    return out


def test_unverified_and_faulted_callbacks_do_not_process():
    inner = Recorder()
    g = RateGuardCallback(inner, 48000)
    assert not audio(g).any()
    assert inner.calls == 0
    assert g.check_stream(types.SimpleNamespace(samplerate=48000))
    assert np.all(audio(g) == 0.5)
    inner.hook = lambda: g.trip("first")
    assert not audio(g).any()
    inner.hook = None
    g.trip("second")
    assert not audio(g).any()
    assert inner.calls == 2
    assert g.fault == "first"
    assert not hasattr(g, "does_not_exist")


@pytest.mark.parametrize("failsafe", [None, "dry"])
def test_stream_errors(rig, capsys, monkeypatch, failsafe):
    def lose(st):
        raise OSError("simulated stream loop failure")

    rig.steps[:] = [lose]
    extra = ["--failsafe", failsafe] if failsafe else []
    assert cli.main(ARGS + ["--strict-samplerate"] + extra) == 1
    assert rig.streams[0].closed
    assert "simulated stream loop failure" in capsys.readouterr().err


def test_close_failure_is_reported(capsys):
    def close():
        raise OSError("close failed")

    g = RateGuardCallback(Recorder(), 48000)
    st = types.SimpleNamespace(samplerate=44100, close=close)
    assert run_checked(g, st, lambda s: None, lambda: None) == 1
    assert "close failed" in capsys.readouterr().err


def test_engine_rate_mismatch_refuses():
    check_engine(types.SimpleNamespace(fs=48000.0), 48000)
    with pytest.raises(SystemExit, match="engine sample rate"):
        check_engine(types.SimpleNamespace(fs=44100.0), 48000)


def test_huge_rate_is_invalid():
    g = RateGuardCallback(Recorder(), 48000)
    assert not g.check_stream(types.SimpleNamespace(samplerate=10 ** 1000))
    assert g.fault is not None
