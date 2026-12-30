#!/usr/bin/env python3
"""Generate a latency probe and analyze a two-channel offline recording.

Software slice of #57 (issue #122). This script only reads and writes audio
files. It does not open an audio device or a network connection.

Both channels must come from one recording on a common time base: the direct
channel records the probe as it enters the path under test, and the return
channel records it after that path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

BURST_S = 0.020
MAX_SECONDS = 60.0
CLIP_LEVEL = 0.999


class ProbeError(ValueError):
    """The recording cannot support a reliable delay estimate."""


def make_probe(fs=48000, bursts=8, interval_ms=300.0, seed=20261126):
    """Return a mono probe made of distinct, band-limited noise bursts."""
    fs = int(fs)
    if fs < 8000 or fs > 192000:
        raise ProbeError("sample rate must be between 8000 and 192000 Hz")
    if bursts < 1 or bursts > 100:
        raise ProbeError("bursts must be between 1 and 100")
    if not math.isfinite(interval_ms) or interval_ms < 60:
        raise ProbeError("interval must be at least 60 ms")
    n = int(round(BURST_S * fs))
    step = int(round(interval_ms * 1e-3 * fs))
    lead = int(round(0.1 * fs))
    total = lead + bursts * step
    if total / fs > MAX_SECONDS:
        raise ProbeError(f"probe would be longer than {MAX_SECONDS:g} s")
    rng = np.random.default_rng(seed)
    sos = butter(4, [300.0, min(8000.0, 0.4 * fs)], btype="bandpass", fs=fs, output="sos")
    out = np.zeros(total, dtype=np.float64)
    for k in range(bursts):
        b = sosfilt(sos, rng.standard_normal(n)) * np.hanning(n)
        out[lead + k * step:lead + k * step + n] = 0.1 * b / np.max(np.abs(b))
    return out


def find_bursts(probe, fs=48000):
    """Start and end of each burst in a generated probe.

    Zero crossings inside a burst are merged. In probes made by this
    script, bursts are separated by at least 40 ms of silence.
    """
    active = np.abs(probe) > 1e-7
    edges = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    bursts = []
    gap = int(round(0.010 * fs))
    for a, b in zip(starts.tolist(), ends.tolist()):
        if bursts and a - bursts[-1][1] <= gap:
            bursts[-1] = (bursts[-1][0], b)
        else:
            bursts.append((a, b))
    if not bursts:
        raise ProbeError("probe contains no probe bursts")
    return bursts


def normalized_correlation(signal, template, lo, hi):
    """Normalized cross-correlation for every lag in the inclusive range lo..hi."""
    m = len(template)
    if lo < 0 or hi < lo or hi + m > len(signal):
        raise ProbeError("recording is too short for the requested search window; "
                         "keep recording after the last probe burst")
    seg = signal[lo:hi + m]
    t = template - np.mean(template)
    t_energy = float(np.dot(t, t))
    if t_energy <= 0:
        raise ProbeError("probe contains an empty burst")
    size = hi - lo + 1
    raw = fftconvolve(seg, t[::-1], mode="valid")[:size]
    # Center the segment first to improve the precision of cumulative sums.
    s = seg - np.mean(seg)
    c1 = np.concatenate(([0.0], np.cumsum(s)))
    c2 = np.concatenate(([0.0], np.cumsum(s * s)))
    sums = c1[m:] - c1[:-m]
    energy = (c2[m:] - c2[:-m]) - sums * sums / m
    denom = np.sqrt(np.maximum(energy, 0.0) * t_energy)
    out = np.zeros(size, dtype=np.float64)
    floor = max(float(np.max(energy)) if energy.size else 0.0, 0.0) * 1e-12
    ok = energy > max(floor, 1e-30)
    out[ok] = raw[ok] / denom[ok]
    return np.clip(out, -1.0, 1.0)


def _peak(scores, lo, fs, min_corr, what):
    mag = np.abs(scores)
    i = int(np.argmax(mag))
    value = float(scores[i])
    if abs(value) < min_corr:
        raise ProbeError(f"{what}: no clear probe match "
                         f"(correlation {abs(value):.3f}, need {min_corr:.3f})")
    guard = max(1, int(round(0.001 * fs)))
    others = mag.copy()
    others[max(0, i - guard):i + guard + 1] = 0.0
    second = float(np.max(others)) if others.size else 0.0
    if second >= 0.9 * abs(value):
        raise ProbeError(f"{what}: ambiguous match (another peak has correlation "
                         f"{second:.3f} versus {abs(value):.3f})")
    return lo + i, value


def analyze(capture, fs, probe, probe_fs, direct_channel=1, return_channel=2,
            max_delay_ms=100.0, min_correlation=0.6, provenance=None):
    """Estimate the delay from the direct channel to the return channel."""
    if provenance not in ("simulated", "captured"):
        raise ProbeError("provenance must be 'simulated' or 'captured'")
    capture = np.asarray(capture, dtype=np.float64)
    probe = np.asarray(probe, dtype=np.float64)
    if fs != probe_fs:
        raise ProbeError(f"capture sample rate {fs} Hz differs from probe sample rate "
                         f"{probe_fs} Hz; do not resample one file without the other")
    if fs < 8000 or fs > 192000:
        raise ProbeError("sample rate must be between 8000 and 192000 Hz")
    if capture.ndim != 2 or capture.shape[1] < 2:
        raise ProbeError("capture must be one multichannel file with at least two channels")
    if probe.ndim != 1:
        raise ProbeError("probe must be a mono file generated by this script")
    if direct_channel == return_channel:
        raise ProbeError("direct and return channels must be different")
    for label, ch in (("direct", direct_channel), ("return", return_channel)):
        if ch < 1 or ch > capture.shape[1]:
            raise ProbeError(f"{label} channel {ch} is not in the capture "
                             f"({capture.shape[1]} channels, 1-based)")
    if not math.isfinite(max_delay_ms) or max_delay_ms <= 0:
        raise ProbeError("--max-delay-ms must be positive")
    if not math.isfinite(min_correlation) or not 0 < min_correlation <= 1:
        raise ProbeError("--min-correlation must be greater than 0 and at most 1")
    if len(capture) / fs > MAX_SECONDS or len(probe) / fs > MAX_SECONDS:
        raise ProbeError(f"files longer than {MAX_SECONDS:g} s are not supported")
    direct = capture[:, direct_channel - 1]
    returned = capture[:, return_channel - 1]
    for label, x in (("direct channel", direct), ("return channel", returned),
                     ("probe", probe)):
        if not np.all(np.isfinite(x)):
            raise ProbeError(f"{label} contains NaN or infinite samples")
        if x.size == 0 or not np.any(x):
            raise ProbeError(f"{label} is silent")
    for label, x in (("direct channel", direct), ("return channel", returned)):
        if np.max(np.abs(x)) >= CLIP_LEVEL:
            raise ProbeError(f"{label} is clipped or reaches full scale; lower the level "
                             "and record again")

    bursts = find_bursts(probe, fs)
    max_delay = int(round(max_delay_ms * 1e-3 * fs))
    if max_delay < 1:
        raise ProbeError("--max-delay-ms is shorter than one sample")
    refine = int(round(0.002 * fs))
    for (a, b), (c, _) in zip(bursts, bursts[1:]):
        if max_delay + (b - a) + 2 * refine >= c - a:
            raise ProbeError("probe bursts are too close together for this --max-delay-ms; "
                             "generate a probe with a longer interval")

    a0, b0 = bursts[0]
    first = probe[a0:b0]
    scores = normalized_correlation(direct, first, 0, len(direct) - len(first))
    first_pos, _ = _peak(scores, 0, fs, min_correlation, "direct channel, first burst")
    offset = first_pos - a0

    rows = []
    errors = []
    for k, (a, b) in enumerate(bursts):
        template = probe[a:b]
        try:
            expected = offset + a
            lo = max(0, expected - refine)
            hi = min(len(direct) - len(template), expected + refine)
            dpos, dcorr = _peak(
                normalized_correlation(direct, template, lo, hi),
                lo, fs, min_correlation, f"direct channel, burst {k + 1}")
            rscores = normalized_correlation(returned, template, dpos, dpos + max_delay)

            # Look before the direct burst to catch swapped channels.
            guard = max(1, int(round(0.001 * fs)))
            nlo = max(0, dpos - max_delay)
            nhi = dpos - guard - 1
            if k:
                # Skip the previous burst's return.
                prev_delay = rows[-1].get("delay_samples", 0)
                nlo = max(nlo, offset + bursts[k - 1][1] + prev_delay)
            if nhi >= nlo:
                neg = normalized_correlation(returned, template, nlo, nhi)
                forward = float(np.max(np.abs(rscores)))
                if float(np.max(np.abs(neg))) >= max(min_correlation, 0.9 * forward):
                    raise ProbeError(
                        f"burst {k + 1}: probe match on the return channel before the "
                        "direct channel; check that the channels are not swapped")

            rpos, rcorr = _peak(rscores, dpos, fs, min_correlation,
                                f"return channel, burst {k + 1}")
            delay = rpos - dpos
            if delay == max_delay:
                raise ProbeError(f"return channel, burst {k + 1}: peak at the end of the "
                                 "search window; increase --max-delay-ms")
            rows.append({
                "burst": k + 1,
                "direct_sample": int(dpos),
                "return_sample": int(rpos),
                "delay_samples": int(delay),
                "delay_ms": 1000.0 * delay / fs,
                "direct_correlation": round(dcorr, 6),
                "return_correlation": round(rcorr, 6),
                "polarity": "inverted" if dcorr * rcorr < 0 else "normal",
            })
        except ProbeError as exc:
            errors.append(str(exc))
            rows.append({"burst": k + 1, "error": str(exc)})

    report = {
        "provenance": provenance,
        "provenance_note": (
            "Simulated data. This is not a measurement of any audio device or network."
            if provenance == "simulated" else
            "Operator-declared recording. The script cannot verify how it was captured."
        ),
        "scope": ("Delay between the two selected channels of this file only. "
                  "Callback processing time is not part of this calculation."),
        "sample_rate": int(fs),
        "direct_channel": int(direct_channel),
        "return_channel": int(return_channel),
        "max_delay_ms": float(max_delay_ms),
        "min_correlation": float(min_correlation),
        "ok": not errors,
        "bursts": rows,
        "summary": None,
    }
    if errors:
        report["errors"] = errors
        return report

    delays = np.array([r["delay_samples"] for r in rows], dtype=np.float64)
    ms = 1000.0 * delays / fs
    slope = None
    if len(rows) >= 2:
        t = np.array([r["direct_sample"] for r in rows], dtype=np.float64) / fs
        slope = float(np.polyfit(t - t[0], delays - delays[0], 1)[0] / fs * 1e6)
    report["summary"] = {
        "count": len(rows),
        "median_samples": float(np.median(delays)),
        "min_ms": float(np.min(ms)),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_ms": float(np.max(ms)),
        "spread_ms": float(np.max(ms) - np.min(ms)),
        "delay_trend_ppm": slope,
    }
    return report


def read_audio(path):
    try:
        info = sf.info(str(path))
        if info.samplerate <= 0 or info.frames / info.samplerate > MAX_SECONDS:
            raise ProbeError(f"{path}: file is longer than {MAX_SECONDS:g} s")
        data, fs = sf.read(str(path), dtype="float64", always_2d=True)
    except (RuntimeError, OSError) as exc:
        raise ProbeError(f"cannot read {path}: {exc}") from exc
    return data, int(fs)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write a mono probe WAV")
    g.add_argument("-o", "--output", required=True)
    g.add_argument("--samplerate", type=int, default=48000)
    g.add_argument("--bursts", type=int, default=8)
    g.add_argument("--interval-ms", type=float, default=300.0)
    g.add_argument("--seed", type=int, default=20261126)

    a = sub.add_parser("analyze", help="analyze one multichannel recording")
    a.add_argument("capture")
    a.add_argument("--probe", required=True, help="the mono WAV created by generate")
    a.add_argument("--direct-channel", type=int, default=1, help="1-based")
    a.add_argument("--return-channel", type=int, default=2, help="1-based")
    a.add_argument("--max-delay-ms", type=float, default=100.0)
    a.add_argument("--min-correlation", type=float, default=0.6)
    a.add_argument("--provenance", choices=("simulated", "captured"), required=True,
                   help="whether the file is simulated or captured from a real rig")
    a.add_argument("--json", help="write the report to a new JSON file")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            out = Path(args.output)
            if out.exists():
                raise ProbeError(f"{out} already exists; choose another output file")
            probe = make_probe(args.samplerate, args.bursts, args.interval_ms, args.seed)
            sf.write(str(out), probe, args.samplerate, subtype="PCM_24", format="WAV")
            print(f"wrote {out}: {args.bursts} bursts, {args.samplerate} Hz, "
                  f"{len(probe) / args.samplerate:.2f} s")
            return 0

        if args.json and Path(args.json).exists():
            raise ProbeError(f"{args.json} already exists; choose another output file")
        capture, fs = read_audio(args.capture)
        probe, probe_fs = read_audio(args.probe)
        if probe.shape[1] != 1:
            raise ProbeError("probe must be a mono file generated by this script")
        report = analyze(capture, fs, probe[:, 0], probe_fs,
                         direct_channel=args.direct_channel,
                         return_channel=args.return_channel,
                         max_delay_ms=args.max_delay_ms,
                         min_correlation=args.min_correlation,
                         provenance=args.provenance)
        report["capture_sha256"] = _sha256(args.capture)
        report["probe_sha256"] = _sha256(args.probe)
        if args.json:
            with open(args.json, "x", encoding="utf-8") as f:
                json.dump(report, f, indent=2, allow_nan=False)
                f.write("\n")
        print(f"provenance: {report['provenance']} - {report['provenance_note']}")
        if not report["ok"]:
            for e in report["errors"]:
                print(f"error: {e}", file=sys.stderr)
            return 1
        s = report["summary"]
        print(f"delay over {s['count']} bursts: median {s['median_ms']:.3f} ms, "
              f"min {s['min_ms']:.3f} ms, p95 {s['p95_ms']:.3f} ms, "
              f"max {s['max_ms']:.3f} ms")
        print(report["scope"])
        return 0
    except (ProbeError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
