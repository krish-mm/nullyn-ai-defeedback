"""v1 laptop path on a DVS-style multichannel fake device (issue #120).

No Dante hardware or Dante Virtual Soundcard license is used. The fake
PortAudio device reports 64 inputs and 64 outputs, which is the Standard
DVS channel count at 48 kHz on Audinate's compare page. That is a
simulation of an OS audio device, not a measurement of DVS or of a Dante
network.
"""
import sys
import types

import numpy as np
import pytest

from nullyn import cli
from nullyn.engine import NullynEngine

DVS = {
    "name": "Dante Virtual Soundcard",
    "max_input_channels": 64,
    "max_output_channels": 64,
    "default_samplerate": 48000.0,
    "hostapi": 0,
}
WDM_RX = {
    "name": "DVS Receive  1-2",
    "max_input_channels": 2,
    "max_output_channels": 0,
    "default_samplerate": 48000.0,
    "hostapi": 1,
}
WDM_TX = {
    "name": "DVS Transmit  1-2",
    "max_input_channels": 0,
    "max_output_channels": 2,
    "default_samplerate": 48000.0,
    "hostapi": 1,
}
USB = {
    "name": "Scarlett 2i2 USB",
    "max_input_channels": 2,
    "max_output_channels": 2,
    "default_samplerate": 48000.0,
    "hostapi": 0,
}
DEVICES = [DVS, WDM_RX, WDM_TX, USB]
HOSTAPIS = [{"name": "ASIO"}, {"name": "WDM"}]


class FakeStream:
    latency = (0.005, 0.010)

    def __init__(self, sd, **kw):
        self.sd = sd
        self.kw = kw
        sd.streams.append(self)

    def __enter__(self):
        kw = self.kw
        n_in, n_out = kw["channels"]
        frames = kw["blocksize"]
        rng = np.random.default_rng(20261229)
        self.inputs, self.outputs = [], []
        for _ in range(self.sd.n_blocks):
            indata = (0.1 * rng.standard_normal((frames, n_in))).astype(np.float32)
            outdata = np.full((frames, n_out), 7.0, dtype=np.float32)
            kw["callback"](indata, outdata, frames, None, None)
            self.inputs.append(indata)
            self.outputs.append(outdata)
        return self

    def __exit__(self, *exc):
        return False


def make_fake_sd(devices=DEVICES, default=(0, 0), n_blocks=4):
    sd = types.ModuleType("sounddevice")
    sd.streams = []
    sd.n_blocks = n_blocks
    sd.default = types.SimpleNamespace(device=default)

    def query_devices(device=None, kind=None):
        if device is None:
            return list(devices)
        return devices[int(device)]

    def query_hostapis(index=None):
        if index is None:
            return list(HOSTAPIS)
        return HOSTAPIS[int(index)]

    sd.query_devices = query_devices
    sd.query_hostapis = query_hostapis
    sd.Stream = lambda **kw: FakeStream(sd, **kw)
    return sd


@pytest.fixture
def fake_sd(monkeypatch):
    sd = make_fake_sd()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    return sd


@pytest.fixture
def stop_after_one_status(monkeypatch):
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) > 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", sleep)
    return calls


def _run_rt(argv, capsys):
    rc = cli.main(["rt", *argv])
    return rc, capsys.readouterr().out


def _assert_mapped_output(stream, mic_ch, ref_ch, out_ch, mode="closedloop"):
    ref_engine = NullynEngine(fs=48000, mode=mode, detector="nullyn_v0",
                              soundcheck_s=0.0)
    mic_i, ref_i, out_i = mic_ch - 1, None if ref_ch is None else ref_ch - 1, out_ch - 1
    for indata, outdata in zip(stream.inputs, stream.outputs):
        mic = indata[:, mic_i].astype(np.float64)
        ref = None if ref_i is None else indata[:, ref_i].astype(np.float64)
        y = ref_engine.process(mic, ref)
        np.testing.assert_array_equal(outdata[:, out_i], y.astype(np.float32))
        others = np.ones(outdata.shape[1], dtype=bool)
        others[out_i] = False
        assert not outdata[:, others].any()


def test_list_devices_shows_host_api_and_sample_rate(fake_sd, capsys):
    assert cli.main(["list-devices"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1].split() == ["id", "in", "out", "sr", "host", "name"]
    assert "64" in out[2] and "ASIO" in out[2] and "Dante Virtual Soundcard" in out[2]
    assert "WDM" in out[3] and "DVS Receive" in out[3]
    assert fake_sd.streams == []


def test_duplex_device_maps_mic_ref_and_output(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt(["--device", "Dante Virtual Soundcard",
                       "--mode", "closedloop",
                       "--mic-channel", "1", "--ref-channel", "2",
                       "--output-channel", "1"], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    assert stream.kw["device"] == (0, 0)
    assert stream.kw["channels"] == (2, 2)
    assert stream.kw["samplerate"] == 48000
    assert "input device:  Dante Virtual Soundcard  (mic ch 1, ref ch 2)" in out
    assert "output device: Dante Virtual Soundcard  (out ch 1)" in out
    assert "opened channels: 2 in, 2 out" in out
    _assert_mapped_output(stream, 1, 2, 1)


def test_high_channel_numbers_on_64_channel_device(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt(["--device", "0", "--mode", "closedloop",
                       "--mic-channel", "17", "--ref-channel", "18",
                       "--output-channel", "33"], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    # Default open covers the mapped indices, not necessarily all 64.
    assert stream.kw["channels"] == (18, 33)
    assert "mic ch 17, ref ch 18" in out
    assert "out ch 33" in out
    _assert_mapped_output(stream, 17, 18, 33)


def test_all_channels_opens_device_maxima(fake_sd, stop_after_one_status, capsys):
    rc, out = _run_rt(["--device", "Dante Virtual Soundcard",
                       "--all-channels", "--mode", "closedloop",
                       "--mic-channel", "17", "--ref-channel", "18",
                       "--output-channel", "33"], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    assert stream.kw["channels"] == (64, 64)
    assert "opened channels: 64 in, 64 out" in out
    _assert_mapped_output(stream, 17, 18, 33)


def test_wdm_stereo_pair_uses_separate_input_and_output(fake_sd, stop_after_one_status,
                                                         capsys):
    rc, out = _run_rt(["--input-device", "DVS Receive",
                       "--output-device", "DVS Transmit",
                       "--mode", "closedloop",
                       "--mic-channel", "1", "--ref-channel", "2",
                       "--output-channel", "1"], capsys)
    assert rc == 0
    (stream,) = fake_sd.streams
    assert stream.kw["device"] == (1, 2)
    assert stream.kw["channels"] == (2, 2)
    assert "DVS Receive" in out and "DVS Transmit" in out
    _assert_mapped_output(stream, 1, 2, 1)


@pytest.mark.parametrize("argv, match", [
    (["--device", "Dante Virtual Soundcard", "--input-device", "Scarlett"],
     "--device cannot be combined"),
    (["--device", "DVS Receive"], "no duplex device matching"),
    (["--device", "Dante Virtual Soundcard", "--mic-channel", "65"],
     "has 64 input channels; need at least 65"),
    (["--device", "Dante Virtual Soundcard", "--ref-channel", "2",
      "--output-channel", "65"],
     "has 64 output channels; need at least 65"),
    (["--mic-channel", "1", "--ref-channel", "1"],
     "--mic-channel and --ref-channel must be different"),
    (["--input-device", "2"], "has no input channels"),
])
def test_dvs_start_up_errors_do_not_open_a_stream(argv, match, fake_sd):
    with pytest.raises(SystemExit, match=match):
        cli.main(["rt", *argv])
    assert fake_sd.streams == []


def test_sample_rate_mismatch_warns_and_still_opens(monkeypatch, stop_after_one_status,
                                                    capsys):
    devices = [dict(DVS, default_samplerate=96000.0)]
    sd = make_fake_sd(devices=devices)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    rc, out = _run_rt(["--device", "Dante Virtual Soundcard",
                       "--samplerate", "48000"], capsys)
    assert rc == 0
    assert "default sample rate is 96000 Hz; requested 48000 Hz" in out
    assert "not yet measured" not in out  # the warning is about the OS device default
    assert sd.streams and sd.streams[0].kw["samplerate"] == 48000


def test_usb_default_channel_open_is_unchanged(fake_sd, stop_after_one_status, capsys):
    """The existing USB mapping still opens only the channels it needs."""
    rc, out = _run_rt(["--input-device", "Scarlett", "--output-device", "Scarlett",
                       "--mic-channel", "1", "--ref-channel", "2",
                       "--output-channel", "1"], capsys)
    assert rc == 0
    assert fake_sd.streams[0].kw["device"] == (3, 3)
    assert fake_sd.streams[0].kw["channels"] == (2, 2)
    _assert_mapped_output(fake_sd.streams[0], 1, 2, 1)
