"""Simulated faults for the opt-in real-time watchdog (issue #124).

All audio, clocks, and devices in this file are synthetic. Nothing here is
a measurement of Dante or Dante Virtual Soundcard.
"""
import sys
import types

import numpy as np
import pytest

from nullyn import cli
from nullyn.engine import NullynEngine
from nullyn.failsafe import FailsafeCallback, run_guarded, validate_timeout
from nullyn.rt import RtCallback


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Engine:
    def __init__(self):
        self.calls = 0
        self.action = None

    def process(self, mic, ref=None):
        self.calls += 1
        if self.action is not None:
            return self.action(mic)
        return mic * 0.5


def make(mode="mute", timeout=0.5, engine=None, block=32):
    clock = Clock()
    engine = Engine() if engine is None else engine
    inner = RtCallback(engine, block, mic_ch=2, ref_ch=1, out_ch=3)
    guard = FailsafeCallback(inner, mode=mode, timeout=timeout, clock=clock)
    guard.arm()
    return guard, engine, clock


def block(n=32, value=0.25):
    indata = np.zeros((n, 2), dtype=np.float32)
    indata[:, 0] = -0.75
    indata[:, 1] = value
    outdata = np.full((n, 3), 9.0, dtype=np.float32)
    return indata, outdata


def call(g, n=32, value=0.25, status=None):
    indata, outdata = block(n, value)
    g(indata, outdata, n, None, status)
    return indata, outdata


def stream(active=True, closed=False):
    return types.SimpleNamespace(active=active, closed=closed)


@pytest.mark.parametrize("mode", ["notch", "closedloop"])
@pytest.mark.parametrize("fs", [16000, 48000, 96000])
def test_healthy_output_is_byte_identical_to_default_callback(mode, fs):
    use_ref = mode == "closedloop"
    clock = Clock()
    e1 = NullynEngine(fs=fs, mode=mode)
    e2 = NullynEngine(fs=fs, mode=mode)
    ref = 1 if use_ref else None
    b = e1.block
    plain = RtCallback(e1, b, mic_ch=2, ref_ch=ref, out_ch=3)
    guard = FailsafeCallback(
        RtCallback(e2, b, mic_ch=2, ref_ch=ref, out_ch=3), mode="dry", clock=clock
    )
    rng = np.random.default_rng(20261231)
    for n in (b, b, b // 2, b + 17, b, 0, b):
        indata = (0.05 * rng.standard_normal((n, 2))).astype(np.float32)
        o1 = np.full((n, 3), 5.0, dtype=np.float32)
        o2 = np.full((n, 3), 5.0, dtype=np.float32)
        plain(indata, o1, n, None, None)
        clock.t += n / fs
        guard(indata, o2, n, None, None)
        assert o1.tobytes() == o2.tobytes()
    assert guard.fault is None
    assert guard.fallback_blocks == 0


@pytest.mark.parametrize("mode", ["mute", "dry"])
def test_processing_error_latches_and_does_not_repeat_audio(mode):
    g, e, c = make(mode)
    _, first = call(g, value=0.4)
    np.testing.assert_array_equal(first[:, 2], np.float32(0.2))

    def fail(mic):
        raise RuntimeError("boom")

    e.action = fail
    c.t += 0.004
    _, out = call(g, value=0.3)
    assert g.fault == "processing_error"
    assert g.error == "RuntimeError: boom"
    expected = 0.0 if mode == "mute" else 0.3
    np.testing.assert_allclose(out[:, 2], expected)
    assert not out[:, :2].any()

    e.action = None
    c.t += 0.004
    _, later = call(g, value=-0.1)
    np.testing.assert_allclose(later[:, 2], 0.0 if mode == "mute" else -0.1)
    assert e.calls == 2
    assert g.fallback_blocks == 2
    g.trip("other")
    assert g.fault == "processing_error"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e300])
def test_nonfinite_output_fails_over(bad):
    g, e, _ = make("mute")
    e.action = lambda mic: np.full(mic.shape, bad)
    _, out = call(g)
    assert g.fault == "nonfinite_output"
    assert not out.any()


def test_dry_fallback_sanitizes_nonfinite_input():
    g, e, _ = make("dry", block=4)
    e.action = lambda mic: (_ for _ in ()).throw(ValueError("bad"))
    indata, out = block(4)
    indata[:, 1] = [0.2, np.nan, np.inf, -np.inf]
    g(indata, out, 4, None, None)
    np.testing.assert_array_equal(out[:, 2], np.array([0.2, 0, 0, 0], dtype=np.float32))
    assert not out[:, :2].any()


@pytest.mark.parametrize("mode", ["mute", "dry"])
def test_bad_input_buffer_is_contained(mode):
    g, _, _ = make(mode)
    out = np.full((8, 3), 1.0, dtype=np.float32)
    g(np.zeros((4, 2), dtype=np.float32), out, 8, None, None)
    assert g.fault == "processing_error"
    assert not out.any()
    g(np.zeros((8, 1), dtype=np.float32), out, 8, None, None)
    assert not out.any()
    g(None, out, 8, None, None)
    assert not out.any()


def test_dry_fallback_with_unsupported_shape_mutes():
    g, _, _ = make("dry")
    g.trip("processing_error")
    out = np.full((4, 3), 1.0, dtype=np.float32)
    g(np.zeros((4, 2), dtype=np.float32), out, 2, None, None)
    np.testing.assert_array_equal(out[:2, 2], 0)
    g._fallback(np.zeros((4, 2, 1)), out, 4)
    assert not out.any()
    # Complex input cannot be copied safely into a float32 output.
    out.fill(1)
    g(np.ones((4, 2), dtype=np.complex64), out, 4, None, None)
    assert not out.any()


def test_timeout_boundary_and_late_callback():
    g, e, c = make("dry")
    c.t += 0.25
    assert g.poll(stream()) is None
    c.t += 0.25
    assert g.poll(stream()) == "callback_timeout"
    _, out = call(g, value=0.6)
    np.testing.assert_allclose(out[:, 2], 0.6)
    assert e.calls == 0
    assert g.must_stop()

    g2, e2, c2 = make()
    c2.t += 0.5
    _, out2 = call(g2)
    assert g2.fault == "callback_timeout"
    assert e2.calls == 0 and not out2.any()


def test_slow_processing_discards_late_result():
    g, e, c = make("dry")

    def slow(mic):
        c.t += 0.6
        return mic * 0.1

    e.action = slow
    _, out = call(g, value=0.5)
    assert g.fault == "callback_timeout"
    np.testing.assert_allclose(out[:, 2], 0.5)


def test_watchdog_trip_during_processing_discards_result():
    g, e, c = make("mute")

    def interrupted(mic):
        c.t += 0.7
        g.poll(stream())
        return mic

    e.action = interrupted
    _, out = call(g)
    assert g.fault == "callback_timeout"
    assert not out.any()


@pytest.mark.parametrize("st, reason", [
    (stream(active=False), "stream_inactive"),
    (stream(closed=True), "stream_inactive"),
    (types.SimpleNamespace(), "stream_error"),
])
def test_lost_stream_is_detected(st, reason):
    g, _, _ = make()
    assert g.poll(st) == reason
    assert g.must_stop()
    assert g.poll(stream()) == reason


def test_silence_and_xruns_do_not_latch_a_fault():
    g, e, c = make()
    xrun = types.SimpleNamespace(input_overflow=True, input_underflow=False,
                                 output_overflow=False, output_underflow=True)
    for _ in range(5):
        c.t += 0.1
        call(g, value=0.0, status=xrun)
        assert g.poll(stream()) is None
    assert e.calls == 5
    assert g.xruns == {"i": 5, "o": 5}
    assert g.last_times().size == 5


def test_watchdog_arms_on_first_direct_callback():
    c = Clock()
    g = FailsafeCallback(RtCallback(Engine(), 32), clock=c)
    c.t += 10
    indata = np.zeros((32, 1), dtype=np.float32)
    out = np.zeros((32, 1), dtype=np.float32)
    g(indata, out, 32, None, None)
    assert g.fault is None


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), "abc", None])
def test_invalid_timeout(value):
    with pytest.raises(ValueError):
        validate_timeout(value)


def test_invalid_mode_and_short_timeout():
    with pytest.raises(ValueError, match="failsafe mode"):
        FailsafeCallback(RtCallback(Engine(), 32), mode="auto")
    with pytest.raises(ValueError, match="longer than one callback"):
        validate_timeout(0.004, blocksize=192, fs=48000)
    assert validate_timeout(0.1, blocksize=192, fs=48000) == 0.1


class FakeStream:
    def __init__(self, **kw):
        self.kw = kw
        self.active = True
        self.closed = False
        self.latency = (0.001, 0.002)
        self.exited = False
        self.enter_error = None
        self.exit_error = None

    def __enter__(self):
        if self.enter_error:
            raise self.enter_error
        return self

    def __exit__(self, *exc):
        self.exited = True
        self.closed = True
        self.active = False
        if self.exit_error:
            raise self.exit_error
        return False


def test_open_failure_is_reported(capsys):
    g, _, _ = make()

    def fail():
        raise OSError("device missing")

    assert run_guarded(g, fail, lambda s: None, lambda: None) == 1
    assert g.fault == "stream_open_error"
    assert "device missing" in capsys.readouterr().err


@pytest.mark.parametrize("where", ["enter_error", "exit_error"])
def test_stream_context_errors_are_reported(where, monkeypatch):
    g, _, _ = make()
    st = FakeStream()
    setattr(st, where, OSError("lost"))

    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", stop)
    assert run_guarded(g, lambda: st, lambda s: None, lambda: None) == 1
    assert g.fault == "stream_error"


def test_interrupt_on_start_closes_stream(capsys):
    g, _, _ = make()
    st = FakeStream()

    def stop(_):
        raise KeyboardInterrupt

    assert run_guarded(g, lambda: st, stop, lambda: None) == 0
    assert st.exited
    assert "stopped" in capsys.readouterr().out


DEVICES = [
    {"name": "Fake multichannel", "max_input_channels": 4, "max_output_channels": 4,
     "default_samplerate": 16000.0, "hostapi": 0},
]


@pytest.fixture
def rig(monkeypatch):
    clock = Clock()
    rig = types.SimpleNamespace(clock=clock, streams=[], steps=[], engine=None)
    sd = types.ModuleType("sounddevice")
    sd.default = types.SimpleNamespace(device=(0, 0))
    sd.query_devices = lambda device=None, kind=None: DEVICES[0]

    def create(**kw):
        st = FakeStream(**kw)
        rig.streams.append(st)
        return st

    sd.Stream = create
    monkeypatch.setitem(sys.modules, "sounddevice", sd)

    original = FailsafeCallback.__init__

    def init(self, *args, **kw):
        kw["clock"] = clock
        original(self, *args, **kw)

    monkeypatch.setattr(FailsafeCallback, "__init__", init)

    steps = rig.steps

    def sleep(seconds):
        if not steps:
            raise KeyboardInterrupt
        step = steps.pop(0)
        st = rig.streams[-1]
        clock.t += seconds
        if step == "audio":
            n = st.kw["blocksize"]
            indata = np.full((n, st.kw["channels"][0]), 0.01, dtype=np.float32)
            out = np.zeros((n, st.kw["channels"][1]), dtype=np.float32)
            st.kw["callback"](indata, out, n, None, None)
            rig.outputs.append(out)
        elif step == "inactive":
            st.active = False
        elif step == "fail":
            def boom(*args):
                raise RuntimeError("simulated processing failure")
            st.kw["callback"].inner.engine.process = boom
            steps.insert(0, "audio")
        elif step == "stall":
            clock.t += 1.0
        elif isinstance(step, float):
            clock.t += step

    rig.outputs = []
    monkeypatch.setattr(cli.time, "sleep", sleep)
    return rig


ARGS = ["rt", "--device", "0", "--samplerate", "16000", "--blocksize", "64"]


def test_cli_default_uses_original_callback(rig, monkeypatch):
    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", stop)
    assert cli.main(ARGS) == 0
    assert type(rig.streams[0].kw["callback"]) is RtCallback


def test_cli_healthy_session_exits_normally(rig, capsys):
    rig.steps[:] = ["audio"] * 55
    assert cli.main(ARGS + ["--failsafe", "mute"]) == 0
    st = rig.streams[0]
    assert isinstance(st.kw["callback"], FailsafeCallback)
    assert st.exited
    captured = capsys.readouterr()
    assert "failsafe: mute" in captured.out
    assert "callback CPU" in captured.out
    assert "PortAudio reported latency" in captured.out
    assert "FAILSAFE" not in captured.err


@pytest.mark.parametrize("step, reason", [
    ("inactive", "stream_inactive"),
    ("stall", "callback_timeout"),
])
def test_cli_stream_loss_closes_and_returns_error(rig, capsys, step, reason):
    rig.steps[:] = ["audio", step, "audio"]
    assert cli.main(ARGS + ["--failsafe", "dry"]) == 1
    assert rig.streams[0].exited
    assert rig.steps == ["audio"]
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["mute", "dry"])
def test_cli_keeps_fallback_until_operator_stops(rig, capsys, mode):
    rig.steps[:] = ["audio", "fail", "audio"]
    assert cli.main(ARGS + ["--failsafe", mode, "--watchdog-timeout", "0.2"]) == 1
    assert rig.streams[0].exited
    assert len(rig.outputs) == 3
    for out in rig.outputs[1:]:
        np.testing.assert_allclose(out[:, 0], 0.0 if mode == "mute" else 0.01)
        assert not out[:, 1:].any()
    err = capsys.readouterr().err
    assert err.count("Latched fallback") == 1
    assert "simulated processing failure" in err


def test_cli_stream_loss_after_fallback_is_reported(rig, capsys):
    rig.steps[:] = ["fail", "inactive"]
    assert cli.main(ARGS + ["--failsafe", "dry"]) == 1
    err = capsys.readouterr().err
    assert "processing_error" in err and "stream_inactive" in err
    assert rig.streams[0].exited


@pytest.mark.parametrize("extra, match", [
    (["--watchdog-timeout", "0.2"], "requires --failsafe"),
    (["--failsafe", "mute", "--watchdog-timeout", "nan"], "positive finite"),
    (["--failsafe", "mute", "--watchdog-timeout", "0.001"], "longer than one callback"),
])
def test_cli_rejects_invalid_options(rig, extra, match):
    with pytest.raises(SystemExit, match=match):
        cli.main(ARGS + extra)
    assert not rig.streams
