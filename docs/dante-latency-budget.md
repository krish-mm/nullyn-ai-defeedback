# Latency budget and offline latency probe

This note prepares the latency evaluation in #57 (software slice #122).
It describes the candidate paths and how to measure them later.
**Every Nullyn AI end-to-end latency over Dante, Dante Virtual Soundcard
(DVS), and Dante Via is not yet measured.** Device setup for the laptop is
in [`dvs-laptop-setup.md`](dvs-laptop-setup.md).

`scripts/latency_probe.py` only generates and reads audio files. It does
not implement, reverse-engineer, or bundle Dante protocol code. Do not buy
a license, order hardware, or start a trial without Krish Moodbidri's
approval.

## What Audinate documents

Checked on 2026-12-30. These are Audinate product and protocol
descriptions, not Nullyn measurements.

- Audinate lists the contributors to system latency in signal order:
  analog-to-digital conversion, digital-to-digital conversion, digital
  transport such as Dante, digital-to-digital conversion, and
  digital-to-analog conversion. Dante has no control over the latency of
  consoles or loudspeaker processors.
  Source: [Dante and latency explained](https://support.getdante.com/hc/en-gb/articles/5502796107295-Dante-and-latency-explained).
- On a Dante audio device, the receiver latency setting is the time
  between the timestamps on incoming audio samples and when those samples
  are played out. The typical default is 1 ms. If transmitter and receiver
  settings differ, Dante uses the higher of the two as the effective flow
  latency. The minimum on a 100 Mbps link is 1 ms.
  Source: [Dante Controller: Latency](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/latency.htm).
- Devices receiving from DVS automatically use DVS's higher latency values
  for those channels. DVS offers 4, 6, and 10 ms; DVS Pro also offers 20
  and 40 ms. A setting that is too low risks intermittent loss of audio.
  Sources: [Dante Controller: Latency](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/latency.htm),
  [DVS: Dante Latency](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/dante_latency.htm).
- Audinate describes Dante Via's base latency as about 10 ms, and notes
  that auxiliary devices such as local USB peripherals may add latency.
  Device latency cannot be configured for Dante Via in Dante Controller.
  Changing a device latency setting disrupts audio while flows
  re-establish.
  Sources: [Dante Via: Latency](https://dev.audinate.com/GA/via/userguide-1-4/webhelp/content/latency.htm),
  [Dante Controller: Device Config tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_config_tab.htm).
- Dante devices transmit and receive audio only within the same clock
  domain. A non-zero sample-rate pull-up/down places the device in a
  dedicated clock domain.
  Source: [Dante Controller: Device Config tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_config_tab.htm).
- On supported devices, the Dante Controller Latency tab shows audio
  packet latency histograms and late packets. Multicast flows have their
  own behavior there; record unicast and multicast separately.
  Source: [Dante Controller: Latency tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/latency_tab.htm).
- Brooklyn 3, Pro S1, and Dante Embedded Platform are described on
  Audinate's manufacturer page.
  Source: [Dante for audio](https://www.getdante.com/products/solutions-for-manufacturers/dante-for-audio/).

## Candidate paths

Each insert crosses the network twice: once into Nullyn and once back out.
The diagrams are proposed test paths.

```text
DVS laptop:
source -> network Rx -> DVS -> OS audio input (ASIO / Core Audio / WDM)
       -> Nullyn -> OS audio output -> DVS -> network Tx -> destination

Dante Via:
source -> Dante Via routing -> OS audio -> Nullyn -> OS audio
       -> Dante Via routing -> destination
(with a local USB interface: add that interface and any conversion)

Pro S1 or Brooklyn 3:
source -> network Rx -> module -> serial audio (I2S / TDM)
       -> Nullyn DSP -> serial audio -> module -> network Tx -> destination

Dante Embedded Platform:
source -> network Rx -> embedded host software running Nullyn
       -> network Tx -> destination
```

For an analog source, add the input converter and any console processing
before the first network leg. For an analog destination, add console
processing and the output converter after the last network leg.

| Term | Status |
|---|---|
| Input converter and console processing before Nullyn | Not yet measured |
| First network leg into Nullyn, for each path | Not yet measured |
| OS input and output buffering (DVS, Via) | Not yet measured |
| I2S/TDM buffering (Pro S1, Brooklyn 3) or host buffering (DEP) | Not yet measured |
| Delay of the Nullyn audio stream through a Dante rig | Not yet measured |
| Second network leg out of Nullyn, for each path | Not yet measured |
| Output console processing and converter | Not yet measured |
| Latency settings actually offered by each evaluation kit | Unknown; confirm with Audinate / check the kit |
| End-to-end latency, Dante-in to Dante-out and analog-in to analog-out | Not yet measured |

Some terms overlap. Audinate's definition of receiver latency already
spans received timestamps to playout, and DVS latency compensates for
computer scheduling jitter. Do not add every row together and assume the
result is the end-to-end delay.

The startup messages of `nullyn rt` describe separate things:

- The callback block duration is `blocksize / fs`. The default engine
  block is 4 ms (192 samples at 48 kHz). This duration is a processing
  deadline, not an end-to-end delay.
- The engine FIFO delay is exact for a given callback size. With a
  reference, a callback size that is a multiple of the engine block adds
  0 samples. At 48 kHz, a 128-sample callback adds 128 samples
  (2.67 ms).
- PortAudio reported latency is what the OS audio layer reports.
- Callback CPU time is how long the callback takes to compute.

## Measurement procedure

Use a low monitoring level or a wired test connection. The generated probe
peaks at 0.1 full scale, but start with outputs muted or turned down.

1. Generate the probe at the sample rate of the test.

   ```bash
   python scripts/latency_probe.py generate -o probe.wav --samplerate 48000
   ```

2. Split the probe into two paths and record both with **one recorder on
   one timeline**, into one multichannel WAV file:
   - **Direct:** record the probe at the point where it enters the path
     under test, with as little extra processing as possible.
   - **Return:** record the probe after it has passed through Nullyn and
     back. For Dante-in to Dante-out, both tap points are digital. For
     analog-in to analog-out, use analog connections.

   Record the direct and return signals simultaneously. Any delay in the
   direct path itself reduces the measured difference; record how the
   direct path was wired. Do not join two separately started recordings.

3. Supply a speaker-feed reference to Nullyn as in the intended setup,
   and record which mode was used (`closedloop`, `auto`, or `notch`).
   For a closed-loop test, keep the probe path free of an open acoustic
   loop unless the acoustic loop is the thing being tested.

4. Start recording before playback and continue for at least the search
   window (default 100 ms) after the last burst. Record at the same sample
   rate as the probe.

5. Analyze the file. Channel numbers are 1-based.

   ```bash
   python scripts/latency_probe.py analyze capture.wav --probe probe.wav \
     --direct-channel 1 --return-channel 2 \
     --provenance captured --json latency-report.json
   ```

   Use `--provenance simulated` for generated test data. The provenance
   flag is required. The script cannot tell from the audio whether a file
   was really captured.

6. Run a bypass capture first, in which the probe follows the same route
   without Nullyn, if the rig allows it. Keep the bypass and processed
   reports separate.

7. Repeat at 48 kHz and, if supported, 96 kHz. For DVS, repeat at the 4, 6,
   and 10 ms settings. After changing a latency setting, wait for audio to
   re-establish before recording. For delays longer than 100 ms, increase
   both `--interval-ms` when generating and `--max-delay-ms` when
   analyzing.

8. Save the following with each report: date, path and tap points, devices,
   firmware or software versions, OS and host API, sample rate, clock
   settings, latency settings on both ends, unicast or multicast, callback
   block size, Nullyn version and mode, callback xruns, and Dante
   Controller late packets where available.

## How the analyzer works

The probe contains distinct 20 ms bursts of band-limited noise. The
analyzer locates each burst in the direct channel, then finds the lag of
the peak normalized cross-correlation in the return channel. It handles
gain changes and polarity inversion and reports whole-sample delays.

The JSON report lists each burst and gives the minimum, median, 95th
percentile, maximum, and spread. With two or more bursts it also fits a
linear trend to the delay. A positive trend means the return is getting
later relative to the direct channel.

The command exits with status 1 and reports no summary if a burst is
missing, the match is too weak (default minimum correlation 0.6), two
peaks are similarly strong, the channels appear to be swapped, or the
recording is truncated. It also rejects nonfinite samples, clipped
channels, and mismatched sample rates. Files are limited to 60 seconds.
Existing output files are not overwritten.

Strong filtering, feedback, or reflections can move or weaken the
correlation peak. A failed analysis means the recording did not support an
estimate; it is not a latency value.

`tests/test_latency_probe.py` uses synthetic recordings, including an
offline run through `NullynEngine`. Those tests are **simulated**.

## Budget and quoting rules

- No numerical v2 product latency budget has been approved. Krish decides
  that after the first real measurements.
- A stable latency is not sufficient by itself. Each setting also needs a
  check for dropouts and a howl-suppression check against the quality gate,
  plus a listening check for monitors.
- Quote only end-to-end results from a recorded rig, together with the
  path, sample rate, and settings.
- Do not quote Audinate's default or minimum settings, callback CPU time,
  PortAudio reported latency, or simulated results as measured Dante
  latency.
