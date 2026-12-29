"""`nullyn rt` start-up path and device table with a fake sounddevice (issue #73).

CI has no audio hardware, so these tests put an in-process stand-in for the
``sounddevice`` module in ``sys.modules``. The fake ``Stream`` drives the real
:class:`nullyn.rt.RtCallback` with a few blocks when the stream is entered,
and a patched ``time.sleep`` stops the 1 Hz status loop with Ctrl-C.
"""
import sys
import types

import numpy as np
import pytest

from nullyn import cli
from nullyn.engine import NullynEngine

DEVICES = [
    {"name": "Built-in Microphone", "max_input_channels": 2, "max_output_channels": 0,
     "default_samplerate": 48000.0, "hostapi": 0},
    {"name": "Built-in Output", "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 48000.0, "hostapi": 0},
    {"name": "Scarlett 2i2 USB", "max_input_channels": 2, "max_output_channels": 2,
     "default_samplerate": 48000.0, "hostapi": 0},
    {"name": "Scarlett 18i20 USB", "max_input_channels": 18, "max_output_channels": 20,
     "default_samplerate": 48000.0, "hostapi": 0},
    {"name": "Mono Out", "max_input_channels": 0, "max_output_channels": 1,
     "default_samplerate": 44100.0, "hostapi": 1},
]


class FakeStream:
    """Records its arguments and runs the callback when entered."""

    latency = (0.005, 0.010)

    def __init__(self, sd, **kw):
        self.sd = sd
        self.kw = kw
        self.entered = False
        self.exited = False
        sd.streams.append(self)

    def __enter__(self):
        self.entered = True
        kw = self.kw
        n_in, n_out = kw["channels"]
        frames = kw["blocksize"]
        rng = np.random.default_rng(20261210)
        self.inputs, self.outputs = [], []
        for _ in range(self.sd.n_blocks):
            indata = (0.1 * rng.standard_normal((frames, n_in))).astype(np.float32)
            outdata = np.full((frames, n_out), 7.0, dtype=np.float32)
            kw["callback"](indata, outdata, frames, None, None)
            self.inputs.append(indata)
            self.outputs.append(outdata)
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False


def make_fake_sd(devices=DEVICES, default=(0, 1), n_blocks=6, latency=FakeStream.latency):
    sd = types.ModuleType("sounddevice")
    sd.streams = []
    sd.n_blocks = n_blocks
    sd.default = types.SimpleNamespace(device=default)

    def query_devices(device=None, kind=None):
        if device is None:
            return list(devices)
        return devices[int(device)]

    class _Stream(FakeStream):
        pass

    if isinstance(latency, Exception):
        def _raise(self):
            raise latency
        _Stream.latency = property(_raise)
    else:
        _Stream.latency = latency

    sd.query_devices = query_devices
    sd.query_hostapis = lambda index=None: (
        [{"name": "FakeHost"}, {"name": "FakeHost2"}]
        if index is None
        else [{"name": "FakeHost"}, {"name": "FakeHost2"}][int(index)]
    )
    sd.Stream = lambda **kw: _Stream(sd, **kw)
    return sd


@pytest.fixture
def fake_sd(monkeypatch):
    sd = make_fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    return sd


@pytest.fixture
def stop_after_one_status(monkeypatch):
    """First sleep returns (one status line), the second raises Ctrl-C."""
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) > 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", sleep)
    return calls


# --- device table ---------------------------------------------------------

def test_device_table_rows_and_default_marks(fake_sd):
    fake_sd.default.device = (2, 2)
    rows = cli._device_table(fake_sd)
    assert [r["id"] for r in rows] == [0, 1, 2, 3, 4]
    assert rows[2]["mark"] == "default in, default out"
    assert rows[0]["mark"] == "" and rows[1]["mark"] == ""
    assert (rows[3]["in"], rows[3]["out"]) == (18, 20)
    assert rows[4]["default_sr"] == 44100.0 and rows[4]["host"] == 1
    assert rows[3]["host_name"] == "FakeHost" and rows[4]["host_name"] == "FakeHost2"


@pytest.mark.parametrize("argv", [["list-devices"], ["rt", "--list-devices"]])
def test_list_devices_prints_table(argv, fake_sd, capsys):
    assert cli.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "audio devices (PortAudio via sounddevice)"
    assert out[1].split() == ["id", "in", "out", "sr", "host", "name"]
    assert out[2] == "   0    2    0   48000  FakeHost          Built-in Microphone  [default in]"
    assert out[3] == "   1    0    2   48000  FakeHost          Built-in Output  [default out]"
    assert out[5] == "   3   18   20   48000  FakeHost          Scarlett 18i20 USB"
    assert len(out) == 2 + len(DEVICES)
    assert fake_sd.streams == []


def test_missing_sounddevice_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(SystemExit, match=r"pip install 'nullyn\[realtime\]'"):
        cli.main(["list-devices"])


# --- device resolution ----------------------------------------------------

def test_resolve_device_index_name_and_kind_filter(fake_sd):
    assert cli._resolve_device(fake_sd, None, "input") is None
    assert cli._resolve_device(fake_sd, "3", "input") == 3
    assert cli._resolve_device(fake_sd, "18I20", "input") == 3
    # "built-in" matches two devices, but only one per direction.
    assert cli._resolve_device(fake_sd, "built-in", "input") == 0
    assert cli._resolve_device(fake_sd, "built-in", "output") == 1
    assert cli._resolve_device(fake_sd, "mono", "output") == 4


def test_resolve_device_no_match(fake_sd):
    with pytest.raises(SystemExit, match="no input device matching 'mono'"):
        cli._resolve_device(fake_sd, "mono", "input")


def test_resolve_device_ambiguous_lists_candidates(fake_sd):
    with pytest.raises(SystemExit) as exc:
        cli._resolve_device(fake_sd, "scarlett", "output")
    msg = str(exc.value)
    assert "ambiguous output device 'scarlett'" in msg
    assert "2: Scarlett 2i2 USB" in msg and "3: Scarlett 18i20 USB" in msg


# --- start-up checks that exit before a stream is opened -----------------

@pytest.mark.parametrize("argv, match", [
    (["--input-device", "2i2", "--mic-channel", "3"],
     "'Scarlett 2i2 USB' has 2 input channels; need at least 3"),
    (["--input-device", "2i2", "--ref-channel", "4"],
     "need at least 4"),
    (["--output-device", "mono", "--output-channel", "2"],
     "'Mono Out' has 1 output channels; need at least 2"),
    (["--mode", "closedloop"], "closed-loop mode needs --ref-channel"),
    (["--blocksize", "0"], "--blocksize must be positive"),
    (["--latency", "fast"], "--latency must be"),
    (["--latency", "-0.01"], "--latency in seconds must be positive"),
])
def test_rt_start_up_errors_do_not_open_a_stream(argv, match, fake_sd):
    with pytest.raises(SystemExit, match=match):
        cli.main(["rt", *argv])
    assert fake_sd.streams == []


# --- full path -------------------------------------------------------------

def _run_rt(argv, capsys):
    rc = cli.main(["rt", *argv])
    return rc, capsys.readouterr().out


def test_rt_closed_loop_full_path(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt(["--mode", "closedloop",
                       "--input-device", "18i20", "--output-device", "18i20",
                       "--mic-channel", "1", "--ref-channel", "2",
                       "--output-channel", "3"], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    assert stream.entered and stream.exited
    kw = stream.kw
    assert kw["samplerate"] == 48000
    assert kw["blocksize"] == 192  # engine block at 48 kHz: no FIFO delay
    assert kw["device"] == (3, 3)
    assert kw["channels"] == (2, 3)
    assert kw["dtype"] == "float32"
    assert kw["latency"] == "low"
    assert "input device:  Scarlett 18i20 USB  (mic ch 1, ref ch 2)" in out
    assert "output device: Scarlett 18i20 USB  (out ch 3)" in out
    assert "callback block: 192 samples (4.00 ms)" in out
    assert "engine FIFO delay: 0 samples" in out
    assert "mode: closedloop, detector: nullyn_v0" in out
    assert ("PortAudio reported latency: in 5.00 ms, out 10.00 ms, "
            "round-trip (reported) 15.00 ms") in out
    assert out.count("callback CPU: median") == 1
    assert "xruns in/out 0/0" in out
    assert "stopped." in out
    assert "measured callback processing time over 6 blocks" in out
    assert stop_after_one_status == [1.0, 1.0]

    # The stream got exactly what the engine produces on the same input,
    # only on output channel 3, with the other channels zeroed.
    ref_engine = NullynEngine(fs=48000, mode="closedloop", detector="nullyn_v0",
                              soundcheck_s=0.0)
    for indata, outdata in zip(stream.inputs, stream.outputs):
        y = ref_engine.process(indata[:, 0].astype(np.float64),
                               indata[:, 1].astype(np.float64))
        np.testing.assert_array_equal(outdata[:, 2], y.astype(np.float32))
        assert not outdata[:, :2].any()


def test_rt_auto_without_reference_is_notch(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt([], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    kw = stream.kw
    assert kw["device"] == (None, None)
    assert kw["blocksize"] == cli.NOTCH_DEFAULT_BLOCKSIZE
    assert kw["channels"] == (1, 2)  # default output has 2 channels
    assert "(mic ch 1, no reference)" in out
    assert "mode: notch, detector: nullyn_v0" in out

    ref_engine = NullynEngine(fs=48000, mode="notch", detector="nullyn_v0")
    for indata, outdata in zip(stream.inputs, stream.outputs):
        y = ref_engine.process(indata[:, 0].astype(np.float64))
        np.testing.assert_array_equal(outdata[:, 0], y.astype(np.float32))
        assert not outdata[:, 1].any()


def test_rt_mono_output_device_gets_one_channel(fake_sd, stop_after_one_status, capsys):
    _run_rt(["--output-device", "mono", "--samplerate", "16000",
             "--latency", "0.02"], capsys)
    kw = fake_sd.streams[0].kw
    assert kw["channels"] == (1, 1)
    assert kw["samplerate"] == 16000
    assert kw["latency"] == 0.02


def test_rt_fifo_warning_for_non_multiple_blocksize(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt(["--input-device", "2i2", "--ref-channel", "2",
                       "--blocksize", "128"], capsys)
    assert rc == 0
    engine = NullynEngine(fs=48000, mode="auto")
    delay = engine.fifo_delay_samples(128, with_reference=True)
    assert delay > 0
    assert (f"WARNING: callback block 128 is not a multiple of the engine block "
            f"{engine.block}; the engine FIFO adds {delay} samples") in out
    assert f"Use --blocksize {engine.block}" in out
    assert fake_sd.streams[0].kw["blocksize"] == 128


@pytest.mark.parametrize("ok, text", [(True, "applied (nice -10)"),
                                      (False, "not applied (OS refused)")])
def test_rt_priority_and_gc_freeze_hints(ok, text, fake_sd, stop_after_one_status,
                                         capsys, monkeypatch):
    hints = []
    monkeypatch.setattr(cli, "apply_thread_priority_hint", lambda: hints.append("prio") or ok)
    monkeypatch.setattr(cli, "apply_gc_freeze", lambda: hints.append("gc"))
    rc, out = _run_rt(["--priority", "--gc-freeze", "--ref-channel", "2"], capsys)
    assert rc == 0
    assert hints == ["prio", "gc"]
    assert f"thread-priority hint: {text}" in out


@pytest.mark.parametrize("latency, text", [
    (0.012, "PortAudio reported latency: 0.012"),
    (RuntimeError("no info"), "PortAudio reported latency: unavailable (no info)"),
])
def test_rt_reported_latency_fallbacks(latency, text, monkeypatch,
                                       stop_after_one_status, capsys):
    sd = make_fake_sd(latency=latency)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    rc, out = _run_rt([], capsys)
    assert rc == 0
    assert text in out


def test_rt_no_blocks_skips_summary(monkeypatch, stop_after_one_status, capsys):
    sd = make_fake_sd(n_blocks=0)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    rc, out = _run_rt([], capsys)
    assert rc == 0
    assert "callback CPU" not in out
    assert "measured callback processing time" not in out
    assert "stopped." in out
