"""scripts/record_session.py with a fake sounddevice (issue #84).

The script is the capture tool for the first real-room tests, so its CSV and
its keyboard commands are checked here without audio hardware.
"""
import csv
import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_session.py"
FS = 48000

DEVICES = [
    {"name": "Fake Interface", "max_input_channels": 2, "max_output_channels": 2,
     "default_samplerate": 48000.0, "hostapi": 0},
]


def load_script():
    spec = importlib.util.spec_from_file_location("record_session_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeStream:
    def __init__(self, sd, **kw):
        self.sd, self.kw = sd, kw
        sd.streams.append(self)

    def __enter__(self):
        kw = self.kw
        n_in, n_out = kw["channels"]
        frames = kw["blocksize"]
        t0 = 0
        for i in range(self.sd.n_blocks):
            t = (np.arange(frames) + t0) / kw["samplerate"]
            t0 += frames
            indata = np.zeros((frames, n_in), dtype=np.float32)
            indata[:, 0] = 0.3 * np.sin(2 * np.pi * self.sd.tone_hz * t)
            outdata = np.full((frames, n_out), 7.0, dtype=np.float32)
            status = self.sd.status_at.get(i)
            kw["callback"](indata, outdata, frames, None, status)
        return self

    def __exit__(self, *exc):
        return False


def make_fake_sd(n_blocks=120, tone_hz=1000.0, status_at=None, stream_error=None):
    sd = types.ModuleType("sounddevice")
    sd.streams = []
    sd.n_blocks = n_blocks
    sd.tone_hz = tone_hz
    sd.status_at = status_at or {}
    sd.default = types.SimpleNamespace(device=(0, 0))
    sd.query_devices = lambda device=None, kind=None: list(DEVICES) if device is None else DEVICES[int(device)]

    def stream(**kw):
        if stream_error is not None:
            raise stream_error
        return FakeStream(sd, **kw)

    sd.Stream = stream
    return sd


@pytest.fixture
def run(monkeypatch, tmp_path):
    def _run(commands="q\n", argv=(), **fake_kw):
        sd = make_fake_sd(**fake_kw)
        monkeypatch.setitem(sys.modules, "sounddevice", sd)
        monkeypatch.setattr(sys, "stdin", io.StringIO(commands))
        out = tmp_path / "session.csv"
        mod = load_script()
        rc = mod.main(["-o", str(out), "--samplerate", str(FS), *argv])
        rows = list(csv.DictReader(out.open()))
        return rc, rows, sd, out
    return _run


def events(rows):
    return [r["event"] for r in rows]


def test_csv_header_start_and_stop_rows(run, capsys):
    rc, rows, sd, out = run()
    assert rc == 0
    with out.open() as f:
        assert f.readline().strip() == (
            "timestamp_iso,elapsed_s,event,latency_ms,block_budget_ms,gain_step_db,"
            "howl_freq_hz,howl_score,note")
    assert events(rows)[0] == "start" and events(rows)[-1] == "stop"
    note = rows[0]["note"]
    assert "Fake Interface" in note and "fs=48000" in note and "mode=notch" in note
    assert "not a published result" in note
    assert f"wrote {out}" in capsys.readouterr().out


def test_stream_arguments(run):
    rc, rows, sd, out = run(argv=["--mic-channel", "2", "--output-channel", "2"])
    kw = sd.streams[0].kw
    assert kw["samplerate"] == FS and kw["dtype"] == "float32"
    assert kw["channels"] == (2, 2) and kw["blocksize"] == 128 and kw["latency"] == "low"


def test_keyboard_commands_are_logged(run, capsys):
    cmds = "g 3 stepping up\nh\nc\nm hello world\nbogus\n\ng\nq\nm never reached\n"
    rc, rows, sd, out = run(cmds, n_blocks=1)
    ev = events(rows)
    assert ev == ["start", "gbf_step", "howl_on", "howl_off", "mark", "gbf_step", "stop"]
    g1, hon, hoff, mark, g2 = rows[1:6]
    assert g1["gain_step_db"] == "3.00" and g1["note"] == "stepping up"
    assert hon["note"] == "operator heard howl" and hoff["note"] == "operator heard howl clear"
    assert mark["note"] == "hello world"
    assert g2["gain_step_db"] == "" and g2["note"] == "operator gain step"
    assert "unknown command" in capsys.readouterr().out


def test_gain_step_without_a_number_keeps_the_text(run):
    rc, rows, sd, out = run("g louder please\nq\n", n_blocks=1)
    step = [r for r in rows if r["event"] == "gbf_step"][0]
    assert step["gain_step_db"] == "" and step["note"] == "louder please"


def test_eof_on_stdin_stops_cleanly(run):
    rc, rows, sd, out = run("", n_blocks=1)
    assert events(rows) == ["start", "stop"]


def test_callback_rows_are_sparse_and_carry_compute_time(run):
    rc, rows, sd, out = run(n_blocks=120)
    cb = [r for r in rows if r["event"] == "callback"]
    budget = 1000.0 * 128 / FS
    # Every 50th callback is logged (blocks 50 and 100); any other row must be
    # an overrun (> 90% of the block budget), which a loaded machine or a
    # coverage run can produce, so the count is not pinned to exactly 2.
    assert len(cb) >= 2
    assert sum(float(r["latency_ms"]) <= 0.9 * budget for r in cb) <= 2
    for r in cb:
        assert float(r["latency_ms"]) > 0
        assert r["block_budget_ms"] == f"{budget:.3f}"


def test_xrun_status_is_logged(run):
    rc, rows, sd, out = run(n_blocks=5, status_at={2: "input overflow"})
    x = [r for r in rows if r["event"] == "xrun"]
    assert len(x) == 1 and "input overflow" in x[0]["note"]


def test_side_chain_logs_howl_on_with_the_tone_frequency(run):
    rc, rows, sd, out = run(n_blocks=300, tone_hz=1000.0, argv=["--howl-threshold", "0"])
    hon = [r for r in rows if r["event"] == "howl_on"]
    assert len(hon) == 1  # latched until a howl_off
    assert abs(float(hon[0]["howl_freq_hz"]) - 1000.0) < 50.0
    assert hon[0]["note"] == "side-chain detector"


def test_closed_loop_with_reference_channel(run):
    rc, rows, sd, out = run(n_blocks=10, argv=["--ref-channel", "2", "--mode", "closedloop"])
    assert "mode=closedloop" in rows[0]["note"]
    assert sd.streams[0].kw["blocksize"] == 192  # the engine block, no FIFO delay


def test_channel_beyond_the_device_is_rejected_before_the_stream_opens(tmp_path, monkeypatch):
    sd = make_fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    out = tmp_path / "s.csv"
    mod = load_script()
    with pytest.raises(SystemExit, match="has 2 input channels; need at least 3"):
        mod.main(["-o", str(out), "--mic-channel", "3"])
    assert sd.streams == [] and not out.exists()


def test_same_mic_and_ref_channel_is_rejected(tmp_path, monkeypatch):
    sd = make_fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    out = tmp_path / "s.csv"
    mod = load_script()
    with pytest.raises(SystemExit, match="must be different"):
        mod.main(["-o", str(out), "--mic-channel", "1", "--ref-channel", "1"])
    assert sd.streams == [] and not out.exists()


@pytest.mark.parametrize("flag", ["--mic-channel", "--ref-channel", "--output-channel"])
def test_channel_below_one_is_rejected_before_anything_opens(flag, run, tmp_path, monkeypatch):
    sd = make_fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    out = tmp_path / "s.csv"
    mod = load_script()
    with pytest.raises(SystemExit, match=rf"{flag} is 1-based and must be at least 1 \(got 0\)"):
        mod.main(["-o", str(out), flag, "0"])
    assert sd.streams == [] and not out.exists()


def test_csv_is_closed_when_the_stream_cannot_open(monkeypatch, tmp_path):
    sd = make_fake_sd(stream_error=RuntimeError("no such device"))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    handles = []
    real_open = Path.open

    def spy(self, *a, **k):
        h = real_open(self, *a, **k)
        handles.append(h)
        return h

    monkeypatch.setattr(Path, "open", spy)
    out = tmp_path / "s.csv"
    mod = load_script()
    with pytest.raises(RuntimeError, match="no such device"):
        mod.main(["-o", str(out)])
    assert handles and all(h.closed for h in handles)
    assert out.read_text().splitlines()[0].startswith("timestamp_iso,")


def test_docstring_no_longer_mentions_the_removed_table():
    text = SCRIPT.read_text()
    assert "results table" not in text.split('"""')[1]
    assert "compute" in text.split('"""')[1]
