"""Opt-in sample-rate mismatch guard for the laptop real-time path (#126).

Checks values reported by the OS audio API. It does not read the Dante
network clock and does not resample audio.
"""
from __future__ import annotations

import math
import sys
import time
from numbers import Real

POLL_S = 0.05
HINT = ("Match the sample rates in Dante Controller, the operating system, and "
        "nullyn rt --samplerate, then restart. Nullyn does not resample.")


def _rate(value):
    """Return a positive finite rate, or None if the value is unusable."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        rate = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def _show(value):
    rate = _rate(value)
    return f"{rate:g} Hz" if rate is not None else f"unavailable or invalid ({value!r})"


def mismatch(value, expected, label):
    """Describe a difference from the expected rate; return None if equal."""
    rate = _rate(value)
    if rate is not None and rate == float(expected):
        return None
    return f"{label} sample rate is {_show(value)}; expected {float(expected):g} Hz."


def preflight(sd, fs, in_info, out_info, in_dev, out_dev, in_channels, out_channels,
              expected=None):
    """Refuse to start unless every reported setting agrees. Raises SystemExit."""
    errors = []
    if _rate(fs) is None:
        raise SystemExit(f"sample-rate guard: invalid requested sample rate {fs!r}. {HINT}")
    if expected is not None:
        exp = _rate(expected)
        if exp is None:
            raise SystemExit(f"sample-rate guard: invalid --expected-samplerate {expected!r}. {HINT}")
        err = mismatch(fs, exp, "requested (--samplerate)")
        if err:
            errors.append(err)
    for kind, info, dev, channels in (
        ("input", in_info, in_dev, in_channels),
        ("output", out_info, out_dev, out_channels),
    ):
        err = mismatch(info.get("default_samplerate"), fs,
                       f"{kind} device {info.get('name', '?')!r} default")
        if err:
            errors.append(err)
        check = getattr(sd, f"check_{kind}_settings", None)
        if check is None:
            errors.append(f"{kind} device format check is unavailable in this audio backend.")
            continue
        try:
            check(device=dev, channels=channels, dtype="float32", samplerate=fs)
        except Exception as exc:
            errors.append(f"{kind} device {info.get('name', '?')!r} does not accept "
                          f"{fs:g} Hz with {channels} float32 channel(s): {exc}")
    if errors:
        raise SystemExit("sample-rate guard: stream not started.\n  "
                         + "\n  ".join(errors) + "\n" + HINT)



class RateGuardCallback:
    """Pass audio through until a sample-rate fault latches; then output silence.

    The first block is muted until the opened stream has been verified.
    """

    def __init__(self, inner, fs):
        self.inner = inner
        self.fs = float(fs)
        self.fault = None
        self.verified = False
        self._stream = None

    def __getattr__(self, name):
        # Delegate timing and xrun attributes to the wrapped callback.
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def trip(self, message):
        if self.fault is None:
            self.fault = message
        return False

    def check_stream(self, stream):
        if self.fault is not None:
            return False
        try:
            reported = stream.samplerate
        except Exception as exc:
            return self.trip(f"cannot read opened stream sample rate: {type(exc).__name__}: {exc}.")
        err = mismatch(reported, self.fs, "opened stream")
        if err:
            return self.trip(err)
        self._stream = stream
        self.verified = True
        return True

    def __call__(self, indata, outdata, frames, time_info, status):
        if self.fault is not None or not self.verified:
            outdata.fill(0)
            return
        # Check before processing so the first block after a reported change
        # is muted without waiting for the control loop.
        try:
            ok = self._stream.samplerate == self.fs
        except Exception:
            ok = False
        if not ok:
            self.check_stream(self._stream)
        if self.fault is not None:
            outdata.fill(0)
            return
        self.inner(indata, outdata, frames, time_info, status)
        # The control loop may have latched a fault while this block ran.
        if self.fault is not None:
            outdata.fill(0)


def close_unstarted(stream):
    try:
        stream.close()
    except Exception as exc:
        print(f"sample-rate guard: could not close stream: {exc}", file=sys.stderr)


def report(rate_guard):
    print(f"SAMPLE RATE: {rate_guard.fault} Output muted; restart is required. {HINT}",
          file=sys.stderr)
    return 1


def run_checked(rate_guard, stream, on_start, on_status, on_close=None):
    """Run a stream without --failsafe, checking its rate throughout."""
    if not rate_guard.check_stream(stream):
        close_unstarted(stream)
        return report(rate_guard)

    def fail(exc):
        rate_guard.trip(f"stream error: {type(exc).__name__}: {exc}.")

    try:
        with stream:
            on_start(stream)
            acc = 0.0
            while rate_guard.check_stream(stream):
                time.sleep(POLL_S)
                if not rate_guard.check_stream(stream):
                    break
                acc += POLL_S
                if acc >= 1.0 - 1e-9:
                    acc = 0.0
                    on_status()
    except KeyboardInterrupt:
        print("\nstopped.")
    except Exception as exc:
        fail(exc)
    if on_close is not None:
        on_close()
    if rate_guard.fault is not None:
        return report(rate_guard)
    return 0


def wrap_failsafe(rate_guard, guard, open_stream):
    """Connect the rate check to an existing FailsafeCallback."""
    def record():
        if rate_guard.fault is not None:
            err = ValueError(rate_guard.fault)
            guard.trip("sample_rate_mismatch", err)
            if guard.lost is None:
                guard.lost = "sample_rate_mismatch"

    def open_verified():
        stream = open_stream()
        if not rate_guard.check_stream(stream):
            record()
            close_unstarted(stream)
            report(rate_guard)
            raise ValueError(rate_guard.fault)
        return stream

    original_poll = guard.poll

    def poll(stream):
        rate_guard.check_stream(stream)
        record()
        return original_poll(stream)

    guard.poll = poll
    return open_verified


def check_engine(engine, fs):
    err = mismatch(getattr(engine, "fs", None), fs, "engine")
    if err:
        raise SystemExit(f"sample-rate guard: stream not started.\n  {err}\n{HINT}")
