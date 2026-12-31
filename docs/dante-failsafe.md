# Software watchdog and fail-safe fallback

This note describes the opt-in laptop fail-safe (#124), a software slice of
#66. The policy below is provisional. The insert point (#60) and any
analog or AES3 fallback (#62) have not been decided.

**Every fail-over time, recovery time, and audible artifact on a real
device or Dante network is not yet measured.** Tests in
`tests/test_rt_failsafe.py` are **simulated**: they use synthetic audio, a
fake clock, and a fake sounddevice. This implementation uses only the
operating system's audio interface. It does not implement or
reverse-engineer the Dante protocol.

## Usage

```bash
nullyn rt --device 2 --failsafe mute
nullyn rt --device 2 --failsafe dry --watchdog-timeout 0.5
```

Without `--failsafe`, `nullyn rt` uses the original `RtCallback`.

| Mode | Output after a fault, while callbacks continue |
|---|---|
| `mute` | Silence. Recommended choice because the audio is no longer protected from feedback. |
| `dry` | The current microphone input, unprocessed. NaN and infinite samples become zero. **This audio has no feedback suppression** and can howl. |

The other output channels are always zero. Neither mode repeats an earlier
block. Switching is immediate; no crossfade is applied.

## Behavior

| Condition | Response |
|---|---|
| Normal processing | The wrapper calls the original callback and checks that the output is finite. |
| Exception in the callback or engine | Latch `processing_error`; write the selected fallback. |
| Engine output contains NaN or infinity, including a value that overflows the float32 output | Latch `nonfinite_output`; discard that output and write the selected fallback. |
| Buffer overflow or underflow reported by PortAudio | Count the xrun as before. A single xrun does not latch a fault. |
| Nonfinite input | The engine continues to replace nonfinite input samples with zero, as in the default path. |
| No completed callback for the watchdog timeout, or processing finishes after that timeout | Latch `callback_timeout`; close the stream. If a later or late callback returns, it writes only the fallback. |
| Stream reports itself inactive or closed, or its state cannot be read | Latch `stream_inactive` or `stream_error`; close the stream. |
| Stream cannot be created | Report `stream_open_error`. |

After a processing error or invalid output, the stream stays open in the
fallback mode until the operator presses Ctrl-C, as long as the stream
remains active and callbacks continue. If the stream is then lost, the
command closes it. Every session with a latched fault exits with status 1.
Faults do not clear automatically; restart `nullyn rt` after checking the
device and routing.

The watchdog measures time between completed callbacks with a monotonic
clock. The same timeout applies from before the stream is created until
the first callback. The default is 0.5 seconds, a provisional software
setting, not a measured or approved fail-over requirement. The timeout
must be longer than one callback block. The control loop sleeps for 20 ms
between checks, or a quarter of the timeout if that is shorter. These are
configured values; actual detection time is not yet measured.

## Limits

- If the device, process, power, or both output paths are lost, the laptop
  cannot write fallback audio to that device. The software fallback needs
  the same stream to keep calling it.
- Digital silence looks the same as a quiet microphone. A cleared
  subscription or a muted Dante device can therefore deliver silence
  without stopping callbacks. The wrapper does not treat silence as a
  fault.
- The wrapper cannot see Dante clock synchronization, sample-rate changes
  inside the device, or which network is carrying audio.
- Closing a driver stream that itself hangs may block. The watchdog does
  not protect against the whole Python process stopping or freezing its
  control loop.
- The wrapper adds a check to each callback. The engine output is
  unchanged while processing is healthy.

## Proposed policy by failure case

These rows are Nullyn AI proposals pending the topology decision in #60.

| Failure | Proposed behavior |
|---|---|
| Power loss or process crash on the Nullyn unit | Operator bypasses Nullyn at the console or reroutes the destination. A hardware relay remains undecided. |
| Processing exception or invalid output | Latch muted output, or dry input if the operator explicitly selected it. |
| Processing hang | Watchdog closes the stream; operator bypasses or reroutes. |
| Clock-sync mute | Operator checks clock status, restores synchronization, and uses a separate console path if audio must continue. |
| Loss of the primary network only | On a redundant setup, Dante can continue on the secondary network. Operator repairs the failed network. |
| Loss of both networks | Operator uses a console bypass or an independent fallback path. Mute at the console to prevent an unexpected return when audio resumes. |
| Wrong sample rate or clock domain | Stop Nullyn, correct the sample rate and clock domain in Dante Controller, and restart. |
| Subscription cleared | Operator checks the routing grid and restores the intended subscription. Nullyn may not detect this if callbacks continue. |

## Operator fallback

1. Reduce the level of or mute the affected console channel if there is any
   risk of feedback.
2. Bypass the Nullyn insert on the console, or route the original source
   to the destination in Dante Controller.
3. Check the device, clock status, sample rate, and network in Dante
   Controller.
4. If a unit is replaced, remove the failed unit first. Dante routing uses
   device and channel names, and duplicate names conflict.
5. Restore the Nullyn path at a low level and restart `nullyn rt`.

## What Audinate documents

Checked on 2026-12-31.

- Dante Controller marks a device as muted usually because of loss of clock
  synchronization.
  Source: [Clock Status view](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/clock_status_view.htm).
- Dante redundancy sends audio over two separate networks. It does not
  retransmit lost audio; if both networks fail at the same time, audio
  stops. The same page lists Dante Virtual Soundcard among the devices
  that do not support redundancy.
  Source: [Setting Primary/Secondary redundant networks](https://support.getdante.com/hc/en-gb/articles/6530425472159-Setting-Primary-Secondary-redundant-networks).
- Routing uses device and channel names. A replacement device given the
  previous name receives the previous subscriptions; duplicate device
  names cause a conflict.
  Source: [Device and channel names](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_and_channel_names.htm).
- Dante devices transmit and receive only within the same clock domain.
  The device sample rate is set in Dante Controller and may require a
  reboot.
  Source: [Device Config tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_config_tab.htm).
- Dante Controller calls a device's state after firmware corruption
  "failsafe mode". That is unrelated to the Nullyn AI audio fallback
  described here.
  Source: [Automatic notification of device errors](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/automatic_notification_of_device_errors.htm).

Dante network redundancy is not a substitute for bypassing a failed
Nullyn unit.

## Test log

`tests/test_rt_failsafe.py` covers **simulated** healthy operation,
processing exceptions, invalid output, malformed buffers, stalled
callbacks, lost streams, and command-line start-up failures.

| Measurement on the FOH rig | Status |
|---|---|
| Time from fault to fallback audio | Not yet measured |
| Time from stream or device loss to operator notification | Not yet measured |
| Click or pop at the transition | Not yet measured |
| Time to restore audio through a console bypass or reroute | Not yet measured |

Record these with the test plan in #63 before claiming an automatic
bypass. Do not quote simulated tests as measured Dante fail-over times or
as measured Dante latency.
