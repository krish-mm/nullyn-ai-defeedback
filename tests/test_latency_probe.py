"""Offline latency probe (issue #122, software slice of #57).

Every recording here is synthetic. These tests are simulations, not Dante,
DVS, or analog latency measurements.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from nullyn.engine import NullynEngine

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "latency_probe.py"
spec = importlib.util.spec_from_file_location("latency_probe", SCRIPT)
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)


def delayed(x, n):
    out = np.zeros_like(x)
    if n == 0:
        out[:] = x
    else:
        out[n:] = x[:-n]
    return out


def capture_of(probe, delay=0, lead=137, gain=1.0):
    direct = np.concatenate((np.zeros(lead), probe, np.zeros(24000)))
    return np.column_stack((direct, gain * delayed(direct, delay)))


@pytest.fixture(scope="module")
def probe48():
    return lp.make_probe(48000, bursts=4)


@pytest.mark.parametrize("fs", [16000, 44100, 48000, 96000])
def test_recovers_known_delays_at_several_rates(fs):
    probe = lp.make_probe(fs, bursts=3)
    delay = int(round(0.0073 * fs))
    cap = capture_of(probe, delay, gain=0.4)
    r = lp.analyze(cap, fs, probe, fs, provenance="simulated")
    assert r["ok"], r.get("errors")
    assert [b["delay_samples"] for b in r["bursts"]] == [delay] * 3
    assert r["summary"]["median_ms"] == pytest.approx(1000 * delay / fs)
    assert r["provenance"] == "simulated"
    assert "not a measurement" in r["provenance_note"]


def test_zero_delay_inverted_polarity_and_mapped_channels(probe48):
    cap = capture_of(probe48, 0, lead=0, gain=-0.5)
    cap = np.column_stack((np.zeros(len(cap)), cap[:, 1], cap[:, 0]))
    r = lp.analyze(cap, 48000, probe48, 48000, direct_channel=3, return_channel=2,
                   provenance="captured")
    assert r["ok"], r.get("errors")
    assert r["summary"]["median_samples"] == 0
    assert all(b["polarity"] == "inverted" for b in r["bursts"])
    assert "cannot verify" in r["provenance_note"]


def test_noise_filtering_and_dc_offset(probe48):
    cap = capture_of(probe48, 480)
    sos = butter(2, 9000, fs=48000, output="sos")
    cap[:, 1] = sosfilt(sos, cap[:, 1])
    cap += np.random.default_rng(1).normal(0, 0.0005, cap.shape)
    cap[:, 1] += 0.02
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert r["ok"], r.get("errors")
    for b in r["bursts"]:
        assert abs(b["delay_samples"] - 480) <= 1


def test_varying_delay_reports_spread_and_trend(probe48):
    cap = capture_of(probe48)
    cap[:, 1] = 0
    bursts = lp.find_bursts(probe48, 48000)
    for k, (a, b) in enumerate(bursts):
        d = 240 + 24 * k
        cap[137 + a + d:137 + b + d, 1] = probe48[a:b]
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert r["ok"], r.get("errors")
    s = r["summary"]
    assert s["min_ms"] == pytest.approx(5.0)
    assert s["max_ms"] == pytest.approx(6.5)
    assert s["spread_ms"] == pytest.approx(1.5)
    # Simulated change: 24 samples every 0.3 s at 48 kHz.
    assert s["delay_trend_ppm"] == pytest.approx(24 / 0.3 / 48000 * 1e6)


def test_single_burst_has_no_trend():
    p = lp.make_probe(16000, bursts=1)
    r = lp.analyze(capture_of(p, 16), 16000, p, 16000, provenance="simulated")
    assert r["ok"]
    assert r["summary"]["delay_trend_ppm"] is None


def test_missing_burst_fails_without_summary(probe48):
    cap = capture_of(probe48, 240)
    a, b = lp.find_bursts(probe48, 48000)[2]
    cap[137 + a + 240:137 + b + 240, 1] = 0
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert not r["ok"]
    assert r["summary"] is None
    assert "burst 3" in r["errors"][0]


def test_delayed_beyond_search_window_fails(probe48):
    cap = capture_of(probe48, 2400)
    r = lp.analyze(cap, 48000, probe48, 48000, max_delay_ms=20, provenance="simulated")
    assert not r["ok"]
    assert r["summary"] is None


def test_peak_at_search_boundary_fails(probe48):
    cap = capture_of(probe48, 480)
    r = lp.analyze(cap, 48000, probe48, 48000, max_delay_ms=10, provenance="simulated")
    assert not r["ok"]
    assert "end of the search window" in r["errors"][0]


def test_equal_echo_is_ambiguous(probe48):
    cap = capture_of(probe48, 240)
    cap[:, 1] += delayed(cap[:, 0], 1200)
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert not r["ok"]
    assert "ambiguous" in r["errors"][0]


def test_swapped_channels_fail(probe48):
    cap = capture_of(probe48, 480)[:, ::-1]
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert not r["ok"]
    assert any("swapped" in e for e in r["errors"])


def test_truncated_capture_fails(probe48):
    a, b = lp.find_bursts(probe48, 48000)[-1]
    cap = capture_of(probe48, 240)[:137 + b + 300]
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert not r["ok"]
    assert "too short" in r["errors"][0]


@pytest.mark.parametrize("kind, message", [
    ("silent", "silent"),
    ("silent_direct", "silent"),
    ("nan", "NaN"),
    ("clip", "clipped"),
    ("mono", "multichannel"),
    ("same", "different"),
    ("channel0", "1-based"),
    ("channel3", "1-based"),
    ("rate", "sample rate"),
    ("provenance", "provenance"),
    ("stereo_probe", "mono"),
    ("silent_probe", "silent"),
    ("interval", "too close"),
    ("max_delay", "positive"),
    ("correlation", "min-correlation"),
])
def test_invalid_inputs_are_rejected(probe48, kind, message):
    cap = capture_of(probe48, 240)
    probe = probe48
    kw = dict(provenance="simulated")
    pfs = 48000
    if kind == "silent":
        cap[:, 1] = 0
    elif kind == "silent_direct":
        cap[:, 0] = 0
    elif kind == "nan":
        cap[10, 1] = np.nan
    elif kind == "clip":
        cap[10, 0] = 1.0
    elif kind == "mono":
        cap = cap[:, :1]
    elif kind == "same":
        kw["return_channel"] = 1
    elif kind == "channel0":
        kw["direct_channel"] = 0
    elif kind == "channel3":
        kw["return_channel"] = 3
    elif kind == "rate":
        pfs = 44100
    elif kind == "provenance":
        kw["provenance"] = None
    elif kind == "stereo_probe":
        probe = np.column_stack((probe48, probe48))
    elif kind == "silent_probe":
        probe = np.zeros_like(probe48)
    elif kind == "interval":
        kw["max_delay_ms"] = 290
    elif kind == "max_delay":
        kw["max_delay_ms"] = float("nan")
    elif kind == "correlation":
        kw["min_correlation"] = 0
    with pytest.raises(lp.ProbeError, match=message):
        lp.analyze(cap, 48000, probe, pfs, **kw)


@pytest.mark.parametrize("kw", [
    dict(fs=4000), dict(bursts=0), dict(interval_ms=10),
    dict(interval_ms=float("inf")), dict(bursts=100, interval_ms=1000),
])
def test_invalid_generation_parameters(kw):
    with pytest.raises(lp.ProbeError):
        lp.make_probe(**kw)


@pytest.mark.parametrize("blocksize", [192, 128])
def test_offline_engine_path_matches_fifo_delay(probe48, blocksize):
    engine = NullynEngine(fs=48000, mode="closedloop")
    cap = capture_of(probe48, 0)
    x = cap[:, 0]
    n = (len(x) // blocksize) * blocksize
    y = np.zeros_like(x)
    for i in range(0, n, blocksize):
        y[i:i + blocksize] = engine.process(x[i:i + blocksize], np.zeros(blocksize))
    cap[:, 1] = delayed(y, 96)
    r = lp.analyze(cap, 48000, probe48, 48000, provenance="simulated")
    assert r["ok"], r.get("errors")
    expected = 96 + engine.fifo_delay_samples(blocksize)
    assert [b["delay_samples"] for b in r["bursts"]] == [expected] * 4


def test_cli_round_trip_and_no_overwrite(tmp_path):
    probe = tmp_path / "probe.wav"
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "generate", "-o", str(probe),
         "--samplerate", "16000", "--bursts", "3"],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    p, fs = sf.read(str(probe))
    np.testing.assert_allclose(p, lp.make_probe(16000, bursts=3), atol=1e-6)
    cap_path = tmp_path / "capture.wav"
    report = tmp_path / "report.json"
    sf.write(str(cap_path), capture_of(p, 80), fs, subtype="FLOAT")
    args = ["analyze", str(cap_path), "--probe", str(probe),
            "--provenance", "simulated", "--json", str(report)]
    before = probe.read_bytes()
    assert lp.main(["generate", "-o", str(probe)]) == 1
    assert probe.read_bytes() == before
    assert lp.main(args) == 0
    data = json.loads(report.read_text())
    assert data["summary"]["median_samples"] == 80
    assert data["provenance"] == "simulated"
    assert len(data["capture_sha256"]) == 64
    assert lp.main(args) == 1


def test_cli_failure_writes_failed_report(tmp_path, capsys):
    probe = tmp_path / "probe.wav"
    cap_path = tmp_path / "capture.wav"
    report = tmp_path / "report.json"
    p = lp.make_probe(16000, bursts=2)
    sf.write(str(probe), p, 16000, subtype="FLOAT")
    cap = capture_of(p, 80)
    a, b = lp.find_bursts(p, 16000)[1]
    cap[137 + a + 80:137 + b + 80, 1] = 0
    sf.write(str(cap_path), cap, 16000, subtype="FLOAT")
    rc = lp.main(["analyze", str(cap_path), "--probe", str(probe),
                  "--provenance", "simulated", "--json", str(report)])
    assert rc == 1
    assert json.loads(report.read_text())["ok"] is False
    assert lp.main(["analyze", str(tmp_path / "missing.wav"), "--probe", str(probe),
                    "--provenance", "simulated"]) == 1
    assert "cannot read" in capsys.readouterr().err
