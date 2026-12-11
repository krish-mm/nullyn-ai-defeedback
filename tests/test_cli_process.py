"""`nullyn process` edge cases (issue #83)."""
import numpy as np
import pytest
import soundfile as sf

from nullyn import cli

FS = 16000


def _noise(n, seed, ch=1):
    rng = np.random.default_rng(seed)
    x = 0.05 * rng.standard_normal(n if ch == 1 else (n, ch))
    return x


def _write(path, x):
    sf.write(str(path), x, FS, subtype="FLOAT")
    return path


def _run(tmp_path, *extra, mic="mic.wav", out="out.wav"):
    return cli.main(["process", str(tmp_path / mic), "-o", str(tmp_path / out), *extra])


def test_missing_input_is_a_one_line_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        _run(tmp_path)
    msg = str(e.value)
    assert "cannot read mic file" in msg and "mic.wav" in msg and "\n" not in msg


def test_not_an_audio_file_is_a_one_line_error(tmp_path):
    (tmp_path / "mic.wav").write_bytes(b"hello")
    with pytest.raises(SystemExit) as e:
        _run(tmp_path)
    assert "cannot read mic file" in str(e.value)


def test_missing_reference_names_the_reference(tmp_path):
    _write(tmp_path / "mic.wav", _noise(4000, 1))
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, "--ref", str(tmp_path / "nope.wav"))
    assert "cannot read reference file" in str(e.value)


def test_unwritable_output_is_a_one_line_error(tmp_path):
    _write(tmp_path / "mic.wav", _noise(4000, 1))
    with pytest.raises(SystemExit) as e:
        cli.main(["process", str(tmp_path / "mic.wav"), "-o", str(tmp_path / "no" / "dir" / "o.wav")])
    assert "cannot write" in str(e.value)


def test_short_reference_keeps_the_whole_mic_and_says_so(tmp_path, capsys):
    n = 6400
    mic = _noise(n, 1)
    ref = _noise(n, 2)
    _write(tmp_path / "mic.wav", mic)
    _write(tmp_path / "ref_short.wav", ref[:4000])
    _write(tmp_path / "ref_padded.wav", np.r_[ref[:4000], np.zeros(n - 4000)])
    assert _run(tmp_path, "--ref", str(tmp_path / "ref_short.wav"), out="a.wav") == 0
    err = capsys.readouterr().err
    assert "shorter" in err and "4000" in err and "6400" in err
    assert _run(tmp_path, "--ref", str(tmp_path / "ref_padded.wav"), out="b.wav") == 0
    a, fs_a = sf.read(str(tmp_path / "a.wav"), dtype="float64")
    b, _ = sf.read(str(tmp_path / "b.wav"), dtype="float64")
    assert len(a) == n and fs_a == FS
    assert np.array_equal(a, b)


def test_long_reference_is_cut_to_the_mic(tmp_path, capsys):
    n = 6400
    mic = _noise(n, 1)
    ref = _noise(n + 3000, 2)
    _write(tmp_path / "mic.wav", mic)
    _write(tmp_path / "ref_long.wav", ref)
    _write(tmp_path / "ref_cut.wav", ref[:n])
    _run(tmp_path, "--ref", str(tmp_path / "ref_long.wav"), out="a.wav")
    _run(tmp_path, "--ref", str(tmp_path / "ref_cut.wav"), out="b.wav")
    assert capsys.readouterr().err == ""
    a, _ = sf.read(str(tmp_path / "a.wav"), dtype="float64")
    b, _ = sf.read(str(tmp_path / "b.wav"), dtype="float64")
    assert len(a) == n and np.array_equal(a, b)


def test_multichannel_mic_uses_channel_one_and_says_so(tmp_path, capsys):
    st = _noise(5000, 3, ch=2)
    _write(tmp_path / "stereo.wav", st)
    _write(tmp_path / "mono.wav", st[:, 0])
    _run(tmp_path, mic="stereo.wav", out="a.wav")
    err = capsys.readouterr().err
    assert "2 channels" in err and "channel 1" in err
    _run(tmp_path, mic="mono.wav", out="b.wav")
    assert capsys.readouterr().err == ""
    a, _ = sf.read(str(tmp_path / "a.wav"), dtype="float64")
    b, _ = sf.read(str(tmp_path / "b.wav"), dtype="float64")
    assert np.array_equal(a, b)


def test_equal_length_mono_inputs_are_unchanged(tmp_path, capsys):
    """Block loop output equals driving the engine directly (no new message)."""
    from nullyn import NullynEngine
    n = 3200
    mic, ref = _noise(n, 5), _noise(n, 6)
    _write(tmp_path / "mic.wav", mic)
    _write(tmp_path / "ref.wav", ref)
    assert _run(tmp_path, "--ref", str(tmp_path / "ref.wav")) == 0
    assert capsys.readouterr().err == ""
    eng = NullynEngine(fs=FS, mode="closedloop", detector="nullyn_v0")
    B = eng.block
    want = np.concatenate([eng.process(mic[i:i + B], ref[i:i + B]) for i in range(0, n, B)])
    got, _ = sf.read(str(tmp_path / "out.wav"), dtype="float64")
    # 16-bit WAV output: compare after the same quantisation
    q = np.round(np.clip(want, -1, 1) * 32767) / 32767
    assert np.max(np.abs(got - q)) < 2e-4
