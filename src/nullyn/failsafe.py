"""Opt-in watchdog and latched fault fallback for the laptop callback (#124).

The default real-time path does not use this module. This is a software
fallback on the same OS audio stream. It cannot restore audio after the
device or the stream itself has disappeared.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

DEFAULT_TIMEOUT_S = 0.5


def validate_timeout(timeout, blocksize=None, fs=None):
    """Return a valid watchdog timeout in seconds."""
    try:
        value = float(timeout)
    except (TypeError, ValueError):
        raise ValueError(f"watchdog timeout must be a positive finite number, got {timeout!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"watchdog timeout must be a positive finite number, got {timeout!r}")
    if blocksize is not None and fs is not None and fs > 0 and value <= blocksize / fs:
        raise ValueError(
            f"watchdog timeout ({value:g} s) must be longer than one callback block "
            f"({blocksize / fs:g} s)"
        )
    return value


class FailsafeCallback:
    """Wrap an existing RtCallback.

    Healthy blocks go to the wrapped callback unchanged. The first fault
    latches for the rest of the session. Later blocks are silent (mute)
    or carry the current microphone input (dry). The wrapped engine is
    not called again after the fault.
    """

    def __init__(self, inner, mode="mute", timeout=DEFAULT_TIMEOUT_S, clock=None):
        if mode not in ("mute", "dry"):
            raise ValueError(f"failsafe mode must be 'mute' or 'dry', got {mode!r}")
        self.inner = inner
        self.mode = mode
        self.timeout = validate_timeout(timeout)
        self._clock = time.perf_counter if clock is None else clock
        self.fault = None
        self.error = None
        self.fallback_blocks = 0
        self._armed = False
        self.lost = None
        self._last = self._clock()

    @property
    def xruns(self):
        return self.inner.xruns

    @property
    def times(self):
        return self.inner.times

    def last_times(self, k=None):
        return self.inner.last_times(k)

    def arm(self):
        """Start the start-up grace period, before the stream is opened."""
        self._last = self._clock()
        self._armed = True

    def trip(self, reason, error=None):
        """Latch a fault. A latched fault is never cleared."""
        if self.fault is None:
            self.error = None if error is None else f"{type(error).__name__}: {error}"
            self.fault = reason

    def __call__(self, indata, outdata, frames, time_info, status):
        now = self._clock()
        if not self._armed:
            self._last = now
            self._armed = True
        if self.fault is None:
            if now - self._last >= self.timeout:
                self.trip("callback_timeout")
            else:
                try:
                    if (frames < 0 or indata.shape[0] < frames
                            or outdata.shape[0] < frames):
                        raise ValueError("audio buffer is shorter than the requested frames")
                    with np.errstate(over="ignore", invalid="ignore"):
                        self.inner(indata, outdata, frames, time_info, status)
                    with np.errstate(invalid="ignore"):
                        finite = bool(np.isfinite(outdata[:frames, self.inner.out_i]).all())
                    finished = self._clock()
                    if not finite:
                        self.trip("nonfinite_output")
                    elif finished - self._last >= self.timeout:
                        self.trip("callback_timeout")
                    elif self.fault is None:
                        self._last = finished
                except Exception as exc:
                    self.trip("processing_error", exc)
        if self.fault is not None:
            self._fallback(indata, outdata, frames)
            self._last = self._clock()

    def _fallback(self, indata, outdata, frames):
        self.fallback_blocks += 1
        outdata.fill(0)
        if self.mode == "dry":
            try:
                if frames < 0 or indata.shape[0] < frames or outdata.shape[0] < frames:
                    return
                src = indata[:frames, self.inner.mic_i]
                dst = outdata[:frames, self.inner.out_i]
                if src.ndim == 1 and dst.ndim == 1 and src.shape == dst.shape:
                    with np.errstate(over="ignore", invalid="ignore"):
                        np.copyto(dst, src)
                        bad = ~np.isfinite(dst)
                    if bad.any():
                        dst[bad] = 0
                else:
                    outdata.fill(0)
            except Exception:
                outdata.fill(0)

    def poll(self, stream):
        """Check the stream and callback heartbeat from the control loop."""
        try:
            if not stream.active or stream.closed:
                self._lose("stream_inactive")
        except Exception as exc:
            self._lose("stream_error", exc)
        last = self._last
        now = self._clock()
        if now - last >= self.timeout:
            self._lose("callback_timeout")
        return self.fault

    def _lose(self, reason, error=None):
        self.trip(reason, error)
        if self.lost is None:
            self.lost = reason

    def must_stop(self):
        return self.lost is not None or (
            self.fault is not None
            and self.fault not in ("processing_error", "nonfinite_output")
        )


def _report(guard):
    detail = f" ({guard.error})" if guard.error else ""
    lost = f" Stream loss: {guard.lost}." if guard.lost and guard.lost != guard.fault else ""
    print(
        f"FAILSAFE: {guard.fault}{detail}.{lost} Stream closed; restart is required. "
        f"fallback={guard.mode}, fallback callbacks={guard.fallback_blocks}. "
        "If audio is still missing, the operator must restore routing at the console "
        "or in Dante Controller.",
        file=sys.stderr,
    )
    return 1


def run_guarded(guard, open_stream, on_start, on_status):
    """Run one stream under the watchdog. Returns a process exit status."""
    guard.arm()
    try:
        stream = open_stream()
    except Exception as exc:
        guard.trip("stream_open_error", exc)
        return _report(guard)

    poll_s = min(0.02, guard.timeout / 4.0)
    announced = False

    def check():
        nonlocal announced
        guard.poll(stream)
        if guard.must_stop():
            return True
        if guard.fault is not None and not announced:
            announced = True
            detail = f" ({guard.error})" if guard.error else ""
            print(
                f"FAILSAFE: {guard.fault}{detail}. Latched fallback={guard.mode}; "
                "processing stays off until restart. Ctrl-C to stop.",
                file=sys.stderr,
            )
        return False

    try:
        with stream:
            on_start(stream)
            acc = 0.0
            try:
                while True:
                    if check():
                        break
                    time.sleep(poll_s)
                    acc += poll_s
                    if check():
                        break
                    if acc >= 1.0 - 1e-9:
                        acc = 0.0
                        on_status()
            except KeyboardInterrupt:
                print("\nstopped.")
    except KeyboardInterrupt:
        print("\nstopped.")
    except Exception as exc:
        guard._lose("stream_error", exc)
    if guard.fault is not None:
        return _report(guard)
    return 0
