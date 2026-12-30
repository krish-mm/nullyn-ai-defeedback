# v1 laptop path through a Dante Virtual Soundcard-style device

This note is the software setup for running `nullyn rt` through a
multichannel OS audio device of the kind Dante Virtual Soundcard (DVS)
presents. It is **not** a measurement of DVS, of a Dante network, or of
analog-to-analog latency. Those figures are **not yet measured**. Issue
#49 remains the evaluation that needs a DVS license and a Dante rig.

Nullyn AI talks to DVS only through the operating system's ordinary audio
APIs (PortAudio via the `sounddevice` package). This repository does not
implement, reverse-engineer, or bundle Dante protocol code.

## What Audinate documents

Cite these pages for product facts. Recheck them before quoting a price
or installing anything. Do not buy a license or start a trial without
Krish Moodbidri's approval.

- DVS turns a Windows or Mac computer into a Dante device on a wired
  Ethernet connection. It is recognised as a standard ASIO, WDM, or Core
  Audio device. Wireless LAN is not supported.
  Sources: [DVS datasheet (Apr 2025)](https://www.getdante.com/wp-content/uploads/2025/04/dante-virtual-soundcard_datasheet.pdf),
  [About Dante Virtual Soundcard](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/about_the_dante_virtual_soundcard.htm).
- OS support on the compare page: Windows/Mac. Standard DVS: 64×64 at
  44.1/48 kHz, 32×32 at 88.2/96 kHz, 8×8 at 176.4/192 kHz; latency buffer
  4, 6, or 10 ms. DVS Pro adds higher channel counts and 20/40 ms
  buffers. Supported encoding is PCM 16-, 24-, or 32-bit.
  Source: [Compare versions](https://www.getdante.com/products/software-essentials/dante-virtual-soundcard/compare/).
- On Windows, ASIO mode is the multichannel path. Audinate's user guide
  says the application should see a soundcard named
  `Dante Virtual Soundcard`. In ASIO mode DVS does not appear in the
  Windows Sound control panel.
  Sources: [Choosing DVS as your audio interface — Windows](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/choosing_dvs_as_your_audio_interface_-_windows.htm),
  [Windows: DVS missing from Windows sound settings in ASIO mode](https://support.getdante.com/hc/en-gb/articles/5508266468255-Windows-Dante-Virtual-Soundcard-sound-device-missing-from-Windows-sound-settings-in-ASIO-mode).
- WDM mode supports 16 channels as 8 stereo pairs. Each pair appears as
  its own selectable device (for example `DVS Transmit 1-2`). Shared-mode
  default format on every pair must match the DVS sample rate, or Windows
  may resample.
  Source: [Choosing DVS as your audio interface — Windows](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/choosing_dvs_as_your_audio_interface_-_windows.htm).
- On macOS, DVS is a Core Audio device.
  Source: [Choosing an audio application](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/choosing_an_audio_application.htm).
- Channel-count choices in ASIO or Core Audio include 2×2 through 64×64
  (Standard) and up to 128×128 (Pro). WDM is 16×16.
  Source: [How many channels of audio does Dante Virtual Soundcard support?](https://support.getdante.com/hc/en-gb/articles/5502029407263-How-many-channels-of-audio-does-Dante-Virtual-Soundcard-support).
- Sample rate and device name are set in Dante Controller while DVS is
  running. Routing is by channel and device name (`channel@device`).
  Sources: [DVS user guide, About](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/about_the_dante_virtual_soundcard.htm),
  [Device and channel names](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_and_channel_names.htm).
- Dante latency for DVS is a receive-side buffer (4/6/10 ms on Standard)
  that covers computer scheduling jitter and network delay variation.
  Receivers subscribed to a DVS transmitter use those higher values for
  those channels only. Audinate's rule of thumb is 4 ms on a high-spec
  computer with low scheduling jitter, and 10 ms when scheduling is poor.
  If the setting is too low, audio can drop out.
  Sources: [DVS user guide, Dante Latency](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/dante_latency.htm),
  [Dante Controller latency](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/latency.htm).
- On a 100 Mbps link the recommended channel maxima are lower than on
  Gigabit. A Gigabit network is recommended.
  Source: [DVS audio channels](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/audio_channels.htm).

The 4 ms DVS latency setting is a **brochure / product setting**, not a
Nullyn end-to-end measurement. Do not add it to the laptop callback time
and call the sum a measured Dante latency.

## What this software does

`nullyn rt` already maps 1-based `--mic-channel`, `--ref-channel`, and
`--output-channel` on a PortAudio device. For a DVS-style device this
release adds:

- host API and default sample rate on `nullyn list-devices`
- `--device` to select one duplex device for both input and output
- `--all-channels` to open every channel the device reports
- a check that mic and reference are different inputs
- the same device and channel checks in `scripts/record_session.py`

Default channel opening is unchanged for a USB interface: the stream
opens only as many channels as the mapping needs (and at least two
outputs when the device has them). `--all-channels` is optional, for a
driver that refuses a partial open. Whether a given DVS/ASIO driver needs
that flag is **not yet measured**.

Engine audio on the mapped output channel is the same
`NullynEngine.process` path as the USB-interface laptop CLI. The tests
use a fake 64-channel PortAudio device. That is a **simulation**, not a
DVS run.

## Suggested mapping (once DVS is licensed and running)

This is an operator recipe, not a completed #49 evaluation.

1. Use a wired Ethernet interface. Start DVS. On Windows, prefer ASIO
   mode so the device is one multichannel interface.
2. In Dante Controller, set the DVS sample rate to 48 kHz to match the
   v1 default. Route:
   - microphone (or console channel) → DVS receive channel 1
   - speaker-feed reference → DVS receive channel 2
   - DVS transmit channel 1 → the console return / insert return
3. On the laptop:

```bash
pip install -e ".[realtime]"
nullyn rt --list-devices
nullyn rt \
  --device "Dante Virtual Soundcard" \
  --mic-channel 1 \
  --ref-channel 2 \
  --output-channel 1 \
  --samplerate 48000
```

Pick the list-devices row whose host is ASIO (Windows) or Core Audio
(macOS). If the printed name differs, use the index or a unique substring.

4. If the stream fails to open with the default partial channel count,
   retry with `--all-channels`. Record whether that was required. That
   observation is still not a latency measurement.
5. Windows WDM fallback, only if ASIO is unavailable: put mic and
   reference on one receive pair and the processed output on one transmit
   pair:

```bash
nullyn rt \
  --input-device "DVS Receive  1-2" \
  --output-device "DVS Transmit  1-2" \
  --mic-channel 1 \
  --ref-channel 2 \
  --output-channel 1 \
  --samplerate 48000
```

Use the names `nullyn rt --list-devices` actually prints.

6. To log a session, pass the same device and channel flags to
   `scripts/record_session.py`.

## What is not claimed

- End-to-end latency through DVS, the OS, and Nullyn AI: **not yet measured**
- Whether ASIO, WDM, or Core Audio is usable on a given laptop: **not yet measured**
- Glitch / dropout behaviour at the 4, 6, and 10 ms DVS settings: **not yet measured**
- Howl-gate results on a real Dante loop: **not yet measured**
- Linux: DVS is documented for Windows and Mac only

PortAudio's reported latency and the callback CPU times that `nullyn rt`
prints are not a Dante path measurement.

When a licensed laptop and a Dante rig are available, run the measurement
tasks on #49. Do not close #49 from this software slice.

For the latency terms of each candidate path and a procedure for analyzing
a recorded probe, see [`dante-latency-budget.md`](dante-latency-budget.md).
