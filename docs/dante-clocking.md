# Sample-rate guard and provisional clocking policy

This note describes the opt-in sample-rate guard in `nullyn rt` and a
proposed clocking policy for the Dante integration (issue #58, software
slice #126). The policy is provisional until the founder approves it.
Nullyn AI uses only the operating system's ordinary audio APIs. It does not
implement or read PTP, Dante Controller status, or any Dante protocol.

Dante clock lock, clock-loss detection, and Dante end-to-end latency are
**not yet measured**. The automated tests are **simulated**.

## Use

Without the following flags, `nullyn rt` behaves as before: a difference
between the requested rate and a device's default rate produces a warning,
and the stream still opens.

```bash
nullyn rt \
  --device "Dante Virtual Soundcard" \
  --mic-channel 1 \
  --ref-channel 2 \
  --output-channel 1 \
  --samplerate 48000 \
  --strict-samplerate \
  --expected-samplerate 48000
```

- `--strict-samplerate` enables the checks below.
- `--expected-samplerate HZ` enables the same checks and also requires
  `--samplerate` to equal `HZ`. Enter the sample rate shown for the device
  in Dante Controller. This value is declared by the operator; Nullyn does
  not read it from Dante Controller.

### Before the stream starts

The command refuses to open a stream if any of these checks fails:

1. The requested `--samplerate` equals `--expected-samplerate`, when given.
2. Both the input device and the output device report a default sample rate
   exactly equal to the requested rate. A missing or invalid value is refused.
3. PortAudio accepts the requested rate, channel count, and float32 format
   for the input and for the output (`check_input_settings` and
   `check_output_settings` in `sounddevice`).
4. The engine was built for the same rate.
5. The opened stream reports exactly the same rate. Otherwise the stream is
   closed before it starts.

### While the stream runs

Each audio callback and the control loop check the sample rate reported by
the stream. If that value differs or cannot be read, the guard latches a
fault and mutes that block and all later blocks without sending them to the
engine. The control loop closes the stream, and the command exits with
status 1. Restart the command after correcting the settings.

The guard can be combined with `--failsafe mute` or `--failsafe dry`
(see [dante-failsafe.md](dante-failsafe.md)). A sample-rate fault always
mutes, including in `dry` mode.

### Limits

- The operating system may resample audio while reporting values that agree.
  For example, Audinate notes that in Windows WDM mode the shared-mode
  default format must match the DVS sample rate, or Windows may resample.
  A passing check therefore does not prove that no resampling occurs.
- PortAudio's stream sample rate is generally the value set when the stream
  was opened. If the driver does not report a later change, the guard
  cannot detect it.
- The guard does not detect loss of Dante clock synchronization, pull-up/down
  settings, or clock-domain mismatches.
- Some USB interfaces and operating systems support several rates and report
  only one default. The strict check refuses a different rate even if the
  device could run at that rate. Set the device to the desired rate, or use
  the default mode without `--strict-samplerate`.

## What Audinate documents

- In Dante Controller, the Device Config tab shows and changes a device's
  sample rate and pull-up/down setting. A sample-rate change may require a
  device reboot. Changing pull-up/down places the device in a dedicated
  clock domain.
  Source: [Device Config tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/device_config_tab.htm).
- Dante Controller reports `Incorrect channel format: source and destination
  channels do not match` when the transmitter and receiver have different
  sample rates, and `Mismatched clock domains` when their pull-up/down
  settings differ.
  Source: [Subscription Tooltips](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/subscription_tooltips.htm).
- Dante uses PTPv1 by default. Devices without pull-up/down share the default
  clock domain. Devices can send and receive media only within the same
  clock domain. Up to five clock domains can exist at once, each with its
  own leader. The leader is chosen automatically; Preferred Leader raises a
  device's priority, and Enable Sync To External derives the clock from an
  external source. In Clock Status, a red Sync light means the device is not
  synced, and a mute icon usually indicates loss of clock sync.
  Source: [Clock Status](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/clock_status_view.htm).
- The DVS sample rate is set in Dante Controller. Audinate advises quitting
  audio applications that use DVS before changing DVS settings there,
  because connected applications may prevent new settings from taking
  effect. Changing the sample rate interrupts audio and may reduce the DVS
  channel count. DVS sample rates listed by Audinate are 44.1, 48, 88.2 and
  96 kHz for ASIO, WDM and Core Audio; ASIO and Core Audio also list 176.4
  and 192 kHz.
  Source: [Settings Available in Dante Controller](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/settings_available_in_dante_controller.htm).
- AES67 and ST 2110-30 require PTPv2. AES67 clock mode can be AES67 Auto or
  AES67 Manual, and the PTPv2 domain number for AES67 is fixed at 0.
  Audinate warns that changing PTP priorities and message intervals can
  break network clocks.
  Source: [Clock Config tab](https://dev.audinate.com/GA/dante-controller/userguide/webhelp/content/clock_config_tab.htm).
- Windows WDM shared-mode requirement:
  [Choosing DVS as your audio interface — Windows](https://dev.audinate.com/GA/dvs/userguide/webhelp/content/choosing_dvs_as_your_audio_interface_-_windows.htm).

## Proposed policy

1. Start at 48 kHz, the default of `nullyn rt`. Use 96 kHz only when the
   venue requires it and every device on the path is documented to support
   it. The guard itself accepts any positive rate on which all reported
   values agree. Accepting a rate in software does not mean that a Nullyn
   device or an evaluation kit has been tested at that rate.
2. Follow the existing Dante network clock. Do not enable Preferred Leader
   for Nullyn unless the venue has no other suitable leader.
3. Use an external word clock only when the venue requires the network to
   follow a house or host clock.
4. Leave pull-up/down at zero unless a broadcast workflow requires it. If it
   is required, use the same setting on every device in the path.
5. For native Dante audio, keep the default PTPv1 clocking. Enable PTPv2
   only for AES67 or ST 2110-30 workflows, with domain 0 for AES67, and
   leave advanced PTP priorities and intervals unchanged unless necessary.

## Operator procedure

1. Stop `nullyn rt` before changing the sample rate.
2. In Dante Controller, check the sample rate and pull-up/down of every
   device in the path, and check that Clock Status shows each device synced
   and not muted.
3. Restart `nullyn rt` with `--expected-samplerate` set to that rate.
   Recheck the channel mapping, because changing the sample rate can change
   the DVS channel count.
4. If audio stops, check Clock Status and the routing subscription tooltips.
   If the Dante device is muted, restore
   clock synchronization before restarting Nullyn, or route the console
   signal around Nullyn if audio must continue.

## Bring-up record

| Item | Status |
|---|---|
| Lock at 48 kHz on hardware or DVS | not yet measured |
| Lock at 96 kHz on hardware or DVS | not yet measured |
| Time from loss of clock sync to mute | not yet measured |
| Guard behavior with a real DVS or Dante device | not yet measured |
| Dante end-to-end latency | not yet measured |

Issue #58 stays open until bring-up evidence exists.
