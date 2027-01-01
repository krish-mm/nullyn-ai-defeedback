# Changelog

All notable changes to the Nullyn AI package are documented here.
Version numbers follow [pyproject.toml](pyproject.toml): patch bumps for
fixes, minor bumps for features.

## 0.4.39 — 2027-01-01

`nullyn rt` has an opt-in sample-rate mismatch guard (issue #126, software slice of #58). Engine output is byte-identical. Dante clock lock and latency are not yet measured.

- `--strict-samplerate` requires the input and output devices, the engine, and the opened stream to agree on the sample rate. `--expected-samplerate HZ` also checks a rate declared by the operator. A runtime mismatch mutes the output and closes the stream. Default operation is unchanged.
- New `docs/dante-clocking.md` documents the guard and a provisional clocking policy, with official Audinate sources. Parent issue #58 stays open.
- New `tests/test_rt_samplerate.py` (64 cases) uses simulated devices only. The suite goes from 843 to 907 tests.

## 0.4.38 — 2026-12-31

`nullyn rt` has an opt-in software watchdog and fault fallback (issue #124, software slice of #66). Engine output is byte-identical. Fail-over on real devices and Dante networks is not yet measured.

- `--failsafe mute` or `--failsafe dry` latches a fallback after a processing error, invalid output, stalled callbacks, or a lost stream. The default callback is unchanged. Any session with a latched fault exits with status 1.
- New `docs/dante-failsafe.md` documents the provisional failure policy and operator fallback, with official Audinate sources. Parent issue #66 stays open.
- New `tests/test_rt_failsafe.py` (45 cases) uses simulated faults only. The suite goes from 798 to 843 tests.

## 0.4.37 — 2026-12-30

New offline latency probe and a latency-budget note for candidate Dante paths (issue #122, software slice of #57). Engine output is byte-identical. Dante end-to-end latency is not yet measured.

- `scripts/latency_probe.py generate` writes a repeatable mono probe WAV. `analyze` estimates the delay between a direct channel and a return channel recorded in one multichannel file, and rejects missing, weak, ambiguous, clipped, or nonfinite signals. The caller must label the file as simulated or captured.
- New `docs/dante-latency-budget.md` describes the DVS, Dante Via, Pro S1, Brooklyn 3, and Dante Embedded Platform paths, the measurement procedure, and quoting rules, with official Audinate sources. Parent issue #57 stays open.
- New `tests/test_latency_probe.py` (38 cases) uses synthetic recordings only. The suite goes from 760 to 798 tests.

## 0.4.36 — 2026-12-29

The v1 laptop path can select a Dante Virtual Soundcard-style multichannel OS audio device and map mic, speaker-feed reference, and output channels (issue #120, software slice of #49). Engine output is byte-identical. DVS and Dante latency are not yet measured.

- `nullyn list-devices` prints default sample rate and PortAudio host API, so an ASIO or Core Audio multichannel device can be told apart from Windows WDM stereo pairs.
- `nullyn rt --device` selects one duplex device for input and output. `--all-channels` opens the device maxima when a driver refuses a partial open. `--mic-channel` and `--ref-channel` must be different. `scripts/record_session.py` uses the same device, channel-count, and sample-rate checks.
- New `tests/test_dvs_multichannel.py` drives a fake 64-channel device (Standard DVS count at 48 kHz on Audinate's compare page): duplex mapping, high channel numbers, `--all-channels`, WDM-style split receive/transmit pairs, start-up errors, and a sample-rate warning. Mapped-channel output matches `NullynEngine.process`. This is a simulation, not a DVS measurement.
- Setup notes with official Audinate citations: `docs/dvs-laptop-setup.md`. Parent evaluation issue #49 stays open. The suite goes from 745 to 760 tests.

## 0.4.35 — 2026-12-28

`warmup()` also compiles the reversed-view signature of the `afc_ltp_best_lag` Numba kernel, so the first LPC/LTP update no longer JITs inside the audio callback (issue #118). Engine output is byte-identical.

- `src/nullyn/_accel.py`: `ClosedLoopAFC._update_lpc` calls `afc_ltp_best_lag(seg, c, corr_len, sq)` with `c = correlation[::-1]`, a reversed negative-stride view that Numba compiles as a separate signature (`Array(float64, 1, 'A')`) from the C-contiguous array used by the existing warmup call. `warmup()` now calls the kernel once more with `c[::-1]`, so both signatures are compiled when the engine is constructed. The audio path is unchanged. `NULLYN_NUMBA=0` is unaffected.
- New `tests/test_warmup_ltp_signature.py` (10 cases): after `warmup()`, `NullynEngine` construction and `ClosedLoopAFC` construction (16, 44.1 and 48 kHz), `afc_ltp_best_lag.signatures` includes the reversed-view layout; the reversed-view call matches the contiguous copy; a subprocess checks that processing adds no new signature; `warmup()` is a no-op with `NULLYN_NUMBA=0`. Kernel cases skip when Numba is unavailable. The suite goes from 735 to 745 tests.

## 0.4.34 — 2026-12-27

`ClosedLoopAFC._update_lpc` computes the LPC autocorrelation lags in an optional Numba kernel (issue #116). Engine output is byte-identical.

- `src/nullyn/_accel.py`: `afc_autocorr_lags_into(w, rr, ordp1)` is a `@njit(cache=True, fastmath=False)` kernel. Each lag is `np.dot(w[:n - k], w[k:])`, the same products as the Python loop. `warmup()` compiles the kernel on the 1024- and 3072-sample LPC windows. `NULLYN_NUMBA=0` leaves it `None`.
- `src/nullyn/closedloop/afc.py`: `_update_lpc` calls the kernel when `HAS_NUMBA` is True and keeps the Python loop otherwise. Levinson stays on SciPy `solve_toeplitz` (issue #13). FFT backends and the rest of the audio path are unchanged.
- New `tests/test_afc_autocorr_numba.py` (12 cases): kernel output `np.array_equal` to the Python loop on random windows of length 3072 and 1024 (order 16), plus zeros and tiny-magnitude windows; `warmup()`; `_update_lpc` lags after the lag window; `NullynEngine` closed-loop SHA-256 at 16 kHz and 48 kHz versus `NULLYN_NUMBA=0`. Kernel cases skip when Numba is unavailable. The suite goes from 723 to 735 tests.

## 0.4.33 — 2026-12-26

`ClosedLoopAFC` runs conjugate, partition column sums, the NLMS normaliser add, the fused filter update, the `_yhat` partition sum, and the LTP lag scan in optional Numba kernels (issue #114). Engine output is byte-identical.

- `src/nullyn/_accel.py`: `afc_conj_into`, `afc_col_sum_f64_into`, `afc_nrm_add_into`, `afc_adapt_update_into`, `afc_yhat_sum_into` and `afc_ltp_best_lag` are `@njit(cache=True, fastmath=False)` kernels. Column sums walk axis 0 sequentially (the same values as `np.sum` / `np.add.reduce` on these `(P, K)` layouts). The update writes `W + R * mu` so signed zeros match `R *= mu; W += R` without storing the scaled `R`. `afc_ltp_best_lag` fills `sq` with the cumulative energy of `seg`, scores each reversed window, and returns the first strict argmax, or `best_j == -1` on `m == 0` or NaN so the caller can use the NumPy path. `warmup()` compiles the new kernels. `NULLYN_NUMBA=0` leaves them `None`.
- `src/nullyn/closedloop/afc.py`: `_adapt_shared`, `_adapt`, `_yhat` and `_update_lpc` call the kernels when `HAS_NUMBA` is True. Column reductions stay on NumPy when `P > 128`. The pairwise mean of `_nrm` stays on `np.add.reduce`. `_adapt` still tiles `E / nrm` into the persistent `(P, B + 1)` `_vt` buffer and multiplies with `np.multiply(cXs, vt, out=_G)`. FFT calls, `np.convolve`, `levinson_scipy`, `np.multiply(X, W)`, `np.multiply(cXs, vt)`, and `np.divide(E, nrm)` stay on NumPy.
- `bench_latency.py --quick` (seed 20261126, 2 s, Python 3.12.3, NumPy 2.5.5, numba 0.68.1), median / p95 / p99 / max / jit_sd ms and alloc peak median / max KiB: closed-loop 48 kHz 0.677 / 1.536 / 1.826 / 2.110 / 0.354 and 5.08 / 53.4; closed-loop 16 kHz 0.264 / 0.618 / 0.733 / 1.111 / 0.153 and 2.57 / 11.34. Per-block allocation stays at the 0.4.32 level.
- New `tests/test_afc_numba.py` (39 cases): each kernel against the NumPy reference (`tobytes`) on `(P, K)` shapes `(1, 65)`, `(1, 193)`, `(64, 65)`, `(64, 193)`, plus signed zeros, `P > 128`, LTP ties, all `c <= 0`, NaN and `m == 0`; `warmup()`; ClosedLoopAFC and `NullynEngine` SHA-256 at 16 kHz and 48 kHz versus `NULLYN_NUMBA=0`. The v0.4.32 allocation ceilings in `tests/test_afc_block_scratch.py` and `tests/test_afc_fft_buffers.py` are unchanged. The suite goes from 684 to 723 tests.

## 0.4.32 — 2026-12-25

`SideChain.analyze` runs peak detection, run / birth_flux tracking, top-k / `n_strong` selection and candidate core features in optional Numba kernels (issue #112). Engine output is byte-identical.

- `src/nullyn/_accel.py`: `_peaks_and_run_nb` is one `@njit(cache=True, fastmath=False)` pass over `lo..hi` / `0..nb` that writes `is_pk`, `fr_hist` (`den = (a - 2.0 * b) + c`, `((a - c) * 0.5) / den` when `abs(den) > 1e-9`, else `0.0`), circular neighbour max/or of `prev_pk` / `run` / `birth_flux`, the updated `run` and `birth_flux`, and packed peak indices and magnitudes. `_topk_and_strong_nb` counts `b[j] > meanP + 20.0` and the top `n_take` indices, returning `(n_strong, need_fallback)`; any NaN or any tie inside or at the boundary of the top-(`n_take+1`) window sets `need_fallback` so the caller uses `np.argsort(b)[::-1][:n_take]`. `_extract_cand_core_nb` scans the last 8 history frames (`loc0..loc7`, `ip_count`, `fpos`), evaluates `_lv` with `int(np.rint(...))`, and computes `slope4` / `slope8` (left-to-right float64 sums), `fstd`, `amstd`, `width` and `f_hz`. `warmup()` compiles the new kernels. `NULLYN_NUMBA=0` leaves the kernels `None`.
- `src/nullyn/features.py`: `SideChain.analyze` calls the kernels when `HAS_NUMBA` is True and keeps the 0.4.31 NumPy / Python path otherwise. `SideChain.__init__` calls `_accel.warmup()`. `np.fft.rfft`, `np.log10`, `np.power(10, ...)` and `np.log2` stay on NumPy. Each candidate still owns a fresh 17-element float64 `x` array. Persistent scratch grows only by the length-`NCAND` / `NCAND+1` top-k buffers.
- `bench_latency.py --quick` (seed 20261126, 2 s, Python 3.12.3, NumPy 2.5.5, numba 0.68.1), median / p95 / p99 / jit_sd ms and alloc peak median KiB versus 0.4.31 on the same box: closed-loop 48 kHz 0.576 / 1.381 / 1.610 / 0.344 / 5.1 -> 0.593 / 1.233 / 1.366 / 0.292 / 5.1; closed-loop 16 kHz 0.257 / 0.806 / 0.886 / 0.231 / 2.6 -> 0.249 / 0.598 / 0.630 / 0.145 / 2.6; notch 48 kHz 0.032 / 0.607 / 0.883 / 0.237 / 2.6 -> 0.035 / 0.362 / 0.535 / 0.132 / 2.6. Isolated `SideChain.push` hop time 280 -> 122 µs/frame at 48 kHz.
- New `tests/test_sidechain_numba.py`: kernel and `analyze` output against the fallback (max `|diff| == 0.0`) on random frames and edge cases (top-window ties, boundary ties, NaN, bins `k=0/1/nb-1`, circular wrap of `run` / `birth_flux`, `n_strong`, multi-frame `push()` non-aliasing); `NullynEngine` SHA-256 at 48 kHz closed-loop, 16 kHz closed-loop and 48 kHz notch versus `NULLYN_NUMBA=0`; `warmup()` compiles the SideChain kernels when `HAS_NUMBA` is True. The suite goes from 653 to 684 tests.

## 0.4.31 — 2026-12-24

`SideChain.analyze` selects the top `NCAND` peaks with a single-pass O(m) scan instead of the O(m²) `_peaks_tied` check from 0.4.30 (issue #110). Engine output is byte-identical.

- `src/nullyn/features.py`: `_top_peak_index(b, m, n_take)` walks `b[:m]` once and keeps the `k = min(m, n_take + 1)` largest values and indices in two length-`k` lists. C-contiguous 1-D arrays are read through `memoryview(b[:m])`; other sequences are indexed directly. A NaN (`v != v`) or a non-strict decrease among those `k` values (a tie inside the top `n_take`, or a tie at the `n_take` / `n_take + 1` cutoff) falls back to `np.argsort(b[:m])`, so the order stays `np.argsort(b[:m])[::-1][:n_take]`. Ties strictly below the cutoff take the fast path. `_peaks_tied` and the unused `heapq` import are gone. `n_take <= 0` or `m <= 0` returns `[]`.
- New `tests/test_top_peak_index.py` (52 cases): `_top_peak_index` against `np.argsort` for unique values, ties inside the top `n_take`, ties at the cutoff, ties strictly below the cutoff (fast path, `np.argsort` unused), all-equal arrays, `-inf` / `+inf`, NaN at the start / middle / end, `m <= n_take`, `m == 1`, `n_take <= 0`, `m <= 0`, negative values, non-contiguous slices, and `b` longer than `m`. `SideChain.analyze` and `NullynEngine.process` SHA-256 at 16 kHz and 48 kHz, modes `notch` and `closedloop`, match an `np.argsort` reference with numba and with `NULLYN_NUMBA=0`. Allocation checks keep per-call and per-block peaks at the 0.4.30 level. The suite goes from 601 to 653 tests.

## 0.4.30 — 2026-12-22

`NotchBank`, `NotchSuppressor`, `TinyMLP` and `SideChain.analyze` reuse scratch buffers and drop the per-block / per-frame temporaries of the notch path (issue #108). Engine output is byte-identical.

- `src/nullyn/_accel.py`: `_sosfilt_inplace_nb` is the same DF2T cascade as `_sosfilt_nb` (`cache=True`, `fastmath=False`, including `a0 != 1.0` normalisation) and writes into a caller buffer, including when that buffer aliases the input. `sosfilt_into(sos, x, out, zi)` runs that kernel on C-contiguous float64 arrays without copying buffers that already satisfy that, and on the SciPy fallback copies `sosfilt_scipy` into `out` and `zi`. Empty cascades copy `x` into `out`. `sosfilt` is unchanged. `warmup()` compiles the new kernel.
- `src/nullyn/filters.py`: `NotchBank.process(x, out=None)` writes the cascade into `out` and updates `self._zi[:n]` in place. `n == 0` still returns `x` when `out is None`, and copies into `out` otherwise. The SciPy fallback keeps the 0.4.29 `sosfilt` return path when `out is None`.
- `src/nullyn/notch.py`: `NotchSuppressor._consume_into` filters each hop slice straight into the output block. `_consume` is unchanged. With numba, `process` uses `_consume_into`; the SciPy fallback keeps the 0.4.29 copy. `TinyMLP` holds `_X` / `_h` / `_out` scratch for `NCAND` rows and `_predict_inplace` evaluates the same float64 operations with `out=` ufuncs (`np.matmul` matches `@`, and the in-place sigmoid matches `1 / (1 + np.exp(-h[:, 0]))`). Public `__call__` stays on the allocating path so callers never alias the scratch. `NullynV0.decide` fills `_X` from the candidate rows when `len(cands) <= NCAND`.
- `src/nullyn/features.py`: `n_strong` is `np.count_nonzero` of `np.greater(..., out=self._sb[:m])`. Top-`NCAND` selection uses `heapq.nlargest` when every peak magnitude is unique, and falls back to `np.argsort` on ties so the candidate order stays `k[np.argsort(b)[::-1]][:NCAND]`.
- tracemalloc (Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, numba 0.68.1). `bench_latency.py` (seed 20261126, 2 s) notch alloc peak median / max 4.29 / 13.30 -> 2.58 / 8.27 KiB at 48 kHz and 2.13 / 11.42 -> 1.55 / 7.30 KiB at 16 kHz. Isolated `SideChain.analyze` 9.38 / 9.95 -> 4.43 / 4.83 KiB at 48 kHz. Closed-loop median stays 5.08 KiB at 48 kHz. One timing pair (median / p95 / p99, ms): notch 48 kHz 0.029 / 1.076 / 1.169 -> 0.028 / 1.060 / 1.209. That spread is run-to-run noise; the allocation drop is the change. Seeded engine output at 16 kHz and 48 kHz, modes `notch` and `closedloop`, detectors `nullyn_v0` and `classic`, matches 0.4.29 with `max |diff| == 0.0`, with numba and with `NULLYN_NUMBA=0`.
- New `tests/test_notch_scratch.py` (85 cases): `sosfilt_into` against `sosfilt` (including `a0 != 1.0`, `n_sec == 0`, `out is x`, non-contiguous input, and the SciPy fallback); `NotchBank.process(out=)`, `NotchSuppressor`, `TinyMLP`, `NullynV0`, `ClassicNotch` and `SideChain.analyze` against the 0.4.29 expressions; public `TinyMLP.__call__` for `m <= NCAND` and `m > NCAND` without aliasing the scratch; engine SHA-256 at 16 and 48 kHz; allocation checks that compare against the 0.4.29 methods rather than a fixed KiB ceiling. The suite goes from 516 to 601 tests.

## 0.4.29 — 2026-12-21

`ClosedLoopAFC._yhat`, `process` and `_adapt_shared` reuse persistent scratch buffers and replace per-block `np.mean` / scalar-ufunc work (issue #106). Engine output is byte-identical.

- `src/nullyn/closedloop/afc.py`: `reset()` preallocates `_yhat_slow_buf` / `_yhat_fast_buf` (length `2B`) and `_e_slow_buf` / `_e_fast_buf` / `_e_buf` / `_sq_buf` (length `B`). `_yhat(W, out=None)` writes `np.fft.irfft(..., out=out)` when NumPy 2.0+ `out=` is available and `out` is given, and still allocates when `out is None` so external callers never alias the scratch. `process` forms `e_slow`, `e_fast` and `e = x - gamma * yhat` in those buffers; `pe_slow`, `px` and `pe_fast` are `float(np.add.reduce(v * v) / B)`, the same float64 pairwise reduction as `np.mean`. Scalar ERLE uses `math.log10`; the unused `erle_fast` local is gone; the safety-gate clamp is a scalar compare. `_adapt_shared` uses `float(np.add.reduce(_nrm)) / len(_nrm)` in place of `np.mean(_nrm)`. FFT backends and algorithm parameters are unchanged. `np.clip` of the returned block still allocates, so callers never alias `_e_buf`.
- tracemalloc (Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1). Isolated `ClosedLoopAFC.process` (fallback on, seeded noise, 40 blocks after 80 warm-up) median / max 16.20 / 64.63 -> 5.08 / 53.51 KiB at 48 kHz and 7.74 / 16.54 -> 3.60 / 12.41 KiB at 16 kHz. `NullynEngine.process` `walking_hi` 2 s alloc peak median / max 16.76 / 64.53 -> 5.67 / 53.32 KiB at 48 kHz and 7.62 / 17.33 -> 3.53 / 13.21 KiB at 16 kHz. The new buffers are 12,288 bytes at 48 kHz and 4,096 bytes at 16 kHz.
- `bench_latency.py` (seed 20261126, 2 s, this box) one timing pair (median / p95 / p99, ms): closed loop 48 kHz 0.666 / 1.417 / 1.481 -> 0.636 / 1.383 / 1.482, 16 kHz 0.324 / 0.861 / 0.900 -> 0.301 / 0.843 / 0.873, notch 0.079 / 0.555 / 0.598 -> 0.073 / 0.540 / 0.572. That spread is run-to-run noise; the allocation drop is the change. Seeded closed-loop engine output at 16 kHz and 48 kHz, all four `bench_latency` scenarios, matches `main` with `max |diff| == 0.0`.
- New `tests/test_afc_process_scratch.py` (40 cases): canceller and engine output against the 0.4.28 expressions bit for bit at 16 and 48 kHz, tracking on and off, PEM on and off, fallback on and off, path-change and safety-gate (`hurt_run >= 3`) branches, and sound-check probe mode; `_yhat(W)` with default `out=None` does not alias the scratch; consecutive `process` outputs are distinct arrays; `reset()` rebuilds the buffers; allocation checks compare against the 0.4.28 methods rather than a fixed KiB ceiling, and are skipped on NumPy 1.x. The suite goes from 476 to 516 tests.

## 0.4.28 — 2026-12-20

`SideChain._features` scans the 8-frame history window in Python and `SideChain.analyze` gathers peak neighbours into persistent buffers (issue #104). Engine output is byte-identical.

- `src/nullyn/features.py`: each candidate reads the last 8 history rows of the bins around `k` (newest first, wrapping modulo `HIST`) without the three `_gather8` copies, `max(axis=1)`, `any(axis=1)`, `flatnonzero` or per-row `argmax`. `loc`, `ipmp`, `fpos`, `slope4`, `slope8`, `fstd` and `amstd` use the same float64 operations as 0.4.27, including NumPy's pairwise sums for the length-8 `np.std` of `loc`. The neighbour mean matches `np.mean`; `np.log10` and `np.log2` stay, because `math.log10` / `math.log2` are not bit-identical. The per-call `lv` closure is a module function. `_h8`, `_f8`, `_p8` and `_gather8` are gone. Peak interpolation writes `P[k-1]`, `P[k]` and `P[k+1]` with `np.take` into `_pa` / `_pb` / `_pc`. The top `NCAND` peaks are the last `NCAND` entries of `np.argsort(b)` walked in reverse, the same permutation and the same unstable tie order as `k[np.argsort(b)[::-1]][:NCAND]`. `np.fft.rfft` is unchanged.
- `bench_latency.py` `walking_hi`, 2 s, this box (Python 3.12.3, NumPy 2.5.5), `SideChain.analyze` median / p95 / total ms: 48 kHz closed-loop 0.647 / 0.980 / 90.9 -> 0.523 / 0.636 / 69.6; 16 kHz closed-loop 0.276 / 0.612 / 36.7 -> 0.271 / 0.547 / 33.3; 48 kHz notch 0.643 / 0.862 / 83.8 -> 0.574 / 0.725 / 72.4. `_features` median 59.9 -> 37.6 µs/call at 48 kHz closed-loop. Isolated hop-sized pushes of the seeded tone+noise signal: tracemalloc peak of one `_features` call 1.91 -> 1.23 KiB; one `analyze` call median 9.70 -> 9.18 KiB at both rates.
- New `tests/test_sidechain_features_opt.py` (52 cases): candidates, features and side-chain state against the 0.4.27 methods bit for bit at 16, 44.1 and 48 kHz with random push sizes (history ring wraps); `_features` at boundary bins `k` near 0 and `nb-1`, wrap-around `t % HIST < 8`, `nfp` of 0 / 1 / >1, and first-True `argmax` ties; top-`NCAND` order against `np.argsort(b)[::-1]` with equal peak magnitudes; `NullynEngine` output SHA-256 against a 0.4.27 `SideChain` for every `bench_latency.py` scenario at 48 kHz closed-loop, 16 kHz closed-loop and 48 kHz notch; allocation checks that compare against the 0.4.27 methods rather than a fixed KiB ceiling. `tests/test_features_scratch.py` now checks the scalar history window against fancy indexing at every ring position. The suite goes from 424 to 476 tests.

## 0.4.27 — 2026-12-19

`ClosedLoopAFC._fir` and `_update_lpc` reuse persistent scratch buffers instead of allocating a concatenated FIR input, the LPC autocorrelation, the pitch-score array and the pitch-predictor tap on every call (issue #102). Engine output is byte-identical.

- `src/nullyn/closedloop/afc.py`: `_fir` copies the standard-length state and block into `_fir_z`, runs the same `np.convolve` (dense or cascade), and shifts the state in place (`st[:-B] = st[B:]; st[-B:] = x`). Other `st` / `x` shapes, and `len(st) < B`, keep the 0.4.26 `np.concatenate` path. `mh_w`, `eh_w` and `eh_w_fast` stay independent arrays; `reset()` rebuilds them and leaves `_fir_z` in place. `_update_lpc` fills `_lpc_rr` with the same lag dots, then `rr *= _lag_win` and `rr[0] *= 1.0001`. The pitch score is `c*c/den` with non-positive correlations zeroed, matching `np.where(c > 0, c * c / den, 0.0)`. The 2-tap predictor writes into `_ltp_lt[:T+1]`. Undersized scratch falls back to the 0.4.26 expressions.
- tracemalloc (Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1). One `_fir` call 11.35 -> 2.04 KiB at 48 kHz and 4.35 -> 1.04 KiB at 16 kHz. `_update_lpc` peak 53.44 -> 53.00 KiB at 48 kHz (the `scipy.fft` correlation is still the peak) and 15.31 -> 11.16 KiB at 16 kHz. `NullynEngine.process` (one closed-loop block, seeded noise) median 25.65 -> 16.20 KiB and max 64.87 -> 64.59 KiB at 48 kHz, median 9.79 -> 6.34 KiB and max 20.14 -> 16.16 KiB at 16 kHz. The new buffers are 24,865 bytes at 48 kHz and 8,561 bytes at 16 kHz.
- `bench_latency.py` (seed 20261126, 8 s, this box) alloc peak per block, median / max, KiB: closed loop 48 kHz 25.65 / 68.25 -> 16.82 / 64.58, closed loop 16 kHz 9.79 / 20.08 -> 7.71 / 17.91, notch 48 kHz 5.37 / 14.01 -> 5.37 / 14.02. One timing pair (median / p95 / p99, ms): closed loop 48 kHz 0.667 / 1.495 / 1.552 -> 0.677 / 1.539 / 1.625, 16 kHz 0.353 / 1.006 / 1.056 -> 0.348 / 0.983 / 1.023, notch 0.079 / 0.661 / 0.852 -> 0.072 / 0.610 / 0.686. That spread is run-to-run noise; the allocation drop is the change.
- New `tests/test_afc_fir_lpc_scratch.py` (32 cases): `_fir` and `_update_lpc` against the 0.4.26 expressions bit for bit at 16 and 48 kHz, dense and cascade paths, tracking on and off, LTP on and off, non-standard `_fir` fallbacks, undersized LPC scratch fallbacks, `mh_w` / `eh_w` / `eh_w_fast` independence after `copy_fast_after`, repeated blocks and `reset()`, and allocation checks that compare against the 0.4.26 methods rather than a fixed KiB ceiling. The suite goes from 392 to 424 tests.

## 0.4.26 — 2026-12-18

`ClosedLoopAFC.push_ref`, `_adapt_shared` and `_adapt` reuse persistent scratch buffers instead of allocating a clipped reference, real FFTs, a power spectrum and the NLMS normaliser on every block (issue #100). Engine output is byte-identical.

- `src/nullyn/closedloop/afc.py`: `push_ref` clips the reference into `_clip_buf` before `px` or `self.prev` is touched, copies the previous block into `px[:B]`, then stores the clipped block in `self.prev` (its own buffer, never a view of `px`). The length-2B reference FFTs write into `_rfft_buf` when `numpy.fft` supports `out=` (NumPy 2.0 or newer); NumPy 1.x keeps the allocating call. `|X| ** 2` is `np.abs` into `_pwr_buf` then `np.square` in place, which matches `np.abs(src) ** 2` bit for bit on float64. `_adapt_shared` sums `Xp` into `_nrm`, then adds `delta_rel * mean(_nrm)`, then `1e-12`, the same left-to-right float64 order as `nrm + delta_rel * mean(nrm) + 1e-12`. The returned normaliser is that buffer: `process` only reads it, inside the two `_adapt` calls of the same block. `_adapt` writes the error spectrum into `_E_buf` on the same `out=` path. `reset()` still replaces `prev` and `prevw` with fresh zeros and leaves the scratch buffers in place, the same way `_pad_x` and `_gt_buf` live for the life of the object.
- tracemalloc (seeded noise, 400 blocks after 300 warm-up, NumPy 2.5.5, SciPy 1.18.1). `_adapt_shared` peak 4.9 -> 0.9 KiB at 48 kHz and 1.9 -> 0.9 KiB at 16 kHz. `_adapt_shared` plus both `_adapt` calls 17.3 -> 14.2 KiB at 48 kHz and 6.5 -> 5.4 KiB at 16 kHz. `push_ref` max 17.3 -> 12.9 KiB at 48 kHz and 7.2 -> 5.6 KiB at 16 kHz; the median stays 12.9 and 4.9 KiB because the prewhitening FIR is still the steady-state peak. `NullynEngine.process` (one closed-loop block) median 30.4 -> 25.6 KiB and max 66.4 -> 64.9 KiB at 48 kHz, median 11.5 -> 9.8 KiB and max 20.8 -> 20.1 KiB at 16 kHz. `_update_lpc` is unchanged (53.1 -> 53.0 KiB at 48 kHz, 15.3 KiB at 16 kHz). The new buffers are 10,800 bytes at 48 kHz and 3,632 bytes at 16 kHz; persistent engine memory after 400 blocks is 4.880 MB and 1.632 MB.
- `bench_latency.py` (seed 20261126) alloc peak per block, median / max, KiB: closed loop 48 kHz 30.4 / 69.9 -> 25.6 / 68.2, closed loop 16 kHz 11.5 / 20.7 -> 9.8 / 20.1, notch 48 kHz 5.4 / 14.1 -> 5.4 / 14.0. One timing pair on this box (median / p95 / p99, ms): closed loop 48 kHz 0.879 / 2.112 / 2.794 -> 0.924 / 2.132 / 2.699, 16 kHz 0.393 / 1.116 / 1.235 -> 0.406 / 1.145 / 1.424, notch 0.132 / 0.903 / 1.126 -> 0.136 / 0.891 / 1.169. That spread is run-to-run noise; the allocation drop is the change.
- New `tests/test_afc_block_scratch.py` (44 cases): `push_ref`, `_adapt_shared`, `_adapt`, the whole canceller and `NullynEngine` against the 0.4.25 expressions bit for bit at 16, 44.1, 48 and 96 kHz, with PEM on and off, tracking on and off, a finite `ref_fs`, and the sound-check probe. `prev` and `prevw` stay equal to the 0.4.25 values when the caller reuses its buffer, when the pad is overwritten, when `prev` itself is the next reference, and across `reset()`. Allocation bounds for `push_ref`, `_adapt_shared`+`_adapt`, and a whole block (median and max). All three are skipped on NumPy 1.x, where `numpy.fft` has no `out=`. The whole-block ceiling is also skipped on NumPy 2.2, where `np.sum(..., out=)` still allocates a reduction buffer that is the peak for both this code and the 0.4.25 expression; there the adapt bound is checked against that expression instead of a fixed number of KiB. The suite goes from 348 to 392 tests.

## 0.4.25 — 2026-12-17

`ClosedLoopAFC` shifts the LPC residual history in place and `_update_lpc` makes fewer temporaries (issue #98). Engine output is byte-identical.

- `src/nullyn/closedloop/afc.py`: `process()` shifts `eh` in place (`eh[:-B] = eh[B:]; eh[-B:] = e`) instead of building a new window-sized array with `np.concatenate` every block (24 KiB at 48 kHz). `_update_lpc` convolves only the last `corr_len + lag_max + ord` history samples, the only residual samples the long-term predictor uses; each output sample is the same dot product. The 48/44.1/96 kHz FFT correlation writes its inputs into two zero-padded buffers kept on the object (so `scipy.fft` doesn't make its own padded copies) and multiplies the spectra in place. Same transforms, same operations. Shapes `_update_lpc` never produces fall back to the 0.4.24 expression.
- tracemalloc (`NullynEngine` closed loop, seeded noise, 400 blocks after 300 warm-up): `_update_lpc` peak 82.1 -> 53.3 KiB at 48 kHz and 19.1 -> 15.6 KiB at 16 kHz; whole-block peak median 37.4 -> 30.4 KiB and max 95.4 -> 66.5 KiB at 48 kHz, median 13.4 -> 11.5 KiB and max 24.1 -> 20.8 KiB at 16 kHz. Persistent arrays grow by the two padded buffers: 4.875 -> 4.907 MB at 48 kHz, 1.648 MB unchanged at 16 kHz.
- New `tests/test_lpc_history_inplace.py` (21 cases): `_update_lpc` and `_correlate_valid` against the 0.4.24 code bit for bit at 16, 44.1, 48 and 96 kHz (voiced frames, so the long-term predictor and the sparse cascade run), the short-window path, `eh` updated in place and equal to the concatenated history every block, whole-canceller output equal to the 0.4.24 methods, padded buffers staying zero, and allocation bounds for `_update_lpc` and for whole blocks (the whole-block bound is skipped on NumPy 1.x, where the adaptive filter FFTs cannot write into preallocated buffers). The suite goes from 327 to 348 tests.

## 0.4.24 — 2026-12-15

`SideChain._features` and the peak interpolation in `SideChain.analyze` use scratch buffers instead of fancy indexing and temporary arrays (issue #96). Engine output is byte-identical.

- `src/nullyn/features.py`: the last 8 history rows of the 3 bins around a candidate are copied with two slices each (new `_gather8`) instead of `hist[idx, lo:hi]`, `pk_hist[idx[:6], lo:hi]` and `fr_hist[idx[rows], j]`; NumPy advanced indexing allocates about 3.3 KiB of iterator buffer per call. The 10 neighbour bins for the peak-to-neighbour ratio are gathered into a scratch buffer and evaluated in place, `_std` squares in place, and `P[j-1:j+2].max()` became `max(P[j-1], P[j], P[j+1])`. In `analyze`, the parabolic interpolation runs in place on two scratch arrays of `nb` entries and `P[k]` is reused for the sort and `n_strong`. Same operations in the same order.
- tracemalloc (seeded tone + noise, 249 frames): `_features` peak median 5.0 -> 2.1 KiB per candidate (48 and 16 kHz); `analyze` peak median 14.5 -> 10.0 KiB at both rates.
- New `tests/test_features_scratch.py`: compares candidates bit for bit with the 0.4.23 `_features` and interpolation at 16, 44.1 and 48 kHz with random push sizes (history ring wraps), checks `_gather8` against fancy indexing at every ring position and at the spectrum edges, and bounds the allocation.

## 0.4.23 — 2026-12-13

`SideChain.analyze` updates the peak mask, the peak run lengths, the birth flux and the long-term average spectrum in place (issue #94). Engine output is byte-identical.

- `src/nullyn/features.py`: the peak mask is built with `np.greater` / `np.greater_equal` / `np.logical_and` into the frame's history row. `run` and `birth_flux` are filled with `np.copyto(..., where=)` and `np.add(..., where=)` instead of nested `np.where`. `avg` is updated as `avg *= 0.94; avg += 0.06 * P`, the same two products and one add. `run`, `birth_flux` and `avg` stay the same arrays for the life of the object. There are four new boolean scratch buffers of `nb` entries each.
- tracemalloc peak of one `analyze` call (seeded tone + noise, 249 frames): 48 kHz median 72.8 -> 14.5 KiB, 16 kHz median 30.8 -> 14.5 KiB. What remains is the per-candidate feature arrays.
- New `tests/test_analyze_inplace.py` (10 cases): compares against the 0.4.22 expressions at 16, 44.1 and 48 kHz with random push sizes, and checks the candidates, `run`, `birth_flux`, `avg`, `pk_hist` and `fr_hist` bit for bit. Also checks that the state arrays are updated in place, that the first frame after `reset()` copies the spectrum into `avg`, and that the allocation bound holds. The suite goes from 245 to 255 tests.

## 0.4.22 — 2026-12-12

Tests for the real-time process hints and the closed-loop canceller branches no test ran (issue #92). Nothing under `src/` changes except the version string. Engine output is byte-identical.

- New `tests/test_afc_rt_branches.py` (30 cases):
  - `rt.apply_gc_freeze` calls `gc.collect()` then `gc.freeze()` and really freezes (undone with `gc.unfreeze()`). `rt.apply_thread_priority_hint` returns True when `os.nice(-10)` is accepted, and False on `PermissionError`, on `OSError`, or when `os.nice` doesn't exist (Windows).
  - `afc._numpy_has_fft_out` parses `2.x` / `3.x` as True, and `1.x` or a version it can't parse as False.
  - `ClosedLoopAFC._adapt` leaves `W` and the FIR state alone with `adapt=False` or `mu=0`. With `pem=False` the update matches the update formula written out in NumPy (within 1e-12) and equals the PEM update with an identity prewhitener. Without PEM, `push_ref` feeds the power normaliser from the raw reference. It rejects blocks of the wrong length.
  - Tracking: a path change scales only the fast filter by `leak_on_change`, and a leak of 0 or 1 is ignored. `mu_fast_now` goes back to `mu_fast` when the change hang ends. After `copy_fast_after` wins the fast filter and its FIR state are copied into the slow filter as separate arrays, but not before.
  - A residual history of the wrong length is zero-padded or trimmed back to the LPC window. A Levinson failure keeps the previous LPC polynomial.
- Line coverage (pytest-cov, NumPy 2.5): `rt.py` 90 % -> 100 %, `closedloop/afc.py` 96 % -> 100 %, total 97 % -> 98 %. The suite goes from 215 to 245 tests.

## 0.4.21 — 2026-12-11

Tests for state paths that the 16 kHz quality-gate replay never runs (issue #89). No code change under `src/` apart from the version string; engine output is byte-identical.

- New `tests/test_state_paths.py` (41 cases):
  - `NotchBank` eviction when the bank is full and expiry compaction in `tick`: output matches an independent reference (one SciPy biquad per notch, filter state keyed by the notch, not its row) within 1e-12 over 400 hops, with 20+ evictions and 20+ expiries; the shallowest notch is the one evicted; a bank that expires every notch passes audio through.
  - `SideChain` with mixed push sizes (1 sample up to three windows) at 8, 22.05, 44.1 and 96 kHz: every analysis window equals a naive sliding window exactly, including the ring wrap that only happens when the hop does not divide the window (44.1 kHz: 2,822 / 706); `reset()` gives the same frames as a fresh instance; an empty push changes nothing.
  - `NullynEngine` with callback sizes that change on every call (1 sample to 9,000) at 16 and 48 kHz equals the v0.4.4 concatenating FIFO exactly; the output stash grows without reordering; notch and closed-loop modes run at 22.05, 44.1 and 96 kHz with finite output.
  - Argument handling: `(N, 1)` blocks accepted, other shapes rejected, `fifo_delay_samples` rejects non-positive sizes, `v0.1` detector aliases, unknown detector, closed loop without the canceller, the `ImportError` message, model and classic-config loading from a path, unknown model name.
  - `run_demo` WAV output and printout, `nullyn demo` exit codes, `python -m nullyn --help`.
- `tests/test_record_session.py`: the sparse-callback test no longer pins exactly two rows; rows beyond the every-50th sample must be overruns (> 90 % of the block budget), which a loaded machine or a coverage run can log. It failed once in a coverage run on the dev box.
- Line coverage (pytest-cov, NumPy 2.5): total 92 % -> 97 %; engine 89 -> 98, features 89 -> 97, filters 91 -> 100, models 88 -> 100, demo 87 -> 97, cli 98 -> 99, `__main__` 0 -> 100. Suite 174 -> 215 tests.

## 0.4.20 — 2026-12-11

Side chain and LPC/LTP update: scratch buffers for the temporaries (issue #82). Output is bit-identical.

- `SideChain.analyze` computes the spectrum (`buf * win`, `rfft`, `|X| ** 2`, `log10`), the spectral flux and the mean power into persistent buffers, with the same ufuncs in the same order. The `rfft` output buffer is used on NumPy 2.0 or newer; older NumPy keeps the allocating FFT call.
- `ClosedLoopAFC._update_lpc` windows the error history and builds the LTP energy sums (`seg ** 2`, cumulative sum, windowed difference) in persistent buffers.
- Measured with tracemalloc on NumPy 2.5: peak per `analyze` call 109.9 -> 73.8 KiB, per `_update_lpc` call 106.4 -> 82.3 KiB (48 kHz). `bench_latency.py` per-block allocation peak, maximum over blocks: closed loop 123.7 -> 95.2 KiB at 48 kHz and 43.2 -> 31.0 KiB at 16 kHz, notch only 90.2 -> 54.0 KiB; the median over blocks is unchanged (37.4 / 13.4 / 4.3 KiB). Persistent engine memory 4.72 -> 4.86 MB at 48 kHz and 1.60 -> 1.64 MB at 16 kHz.
- Six interleaved benchmark pairs (seed 20261126) show no consistent timing change: the paired median difference is -0.001 ms at 48 kHz and -0.005 ms at 16 kHz, within run-to-run noise.
- New `tests/test_sidechain_lpc_buffers.py`: the spectrum history equals the reference formula byte for byte, the LPC window and LTP energy sums equal the previous expressions, and the per-call allocation peaks are bounded.

## 0.4.19 — 2026-12-11

`scripts/record_session.py`: channel validation, honest docstring, closed log file, tests (issue #84). No change to the engine or the audio path.

- `--mic-channel`, `--ref-channel` and `--output-channel` below 1 are rejected before any device is opened, with the same message as `nullyn rt` (before, 0 became index -1 and silently used the last channel). `--samplerate` must be positive.
- The docstring no longer points at the README results table removed in 0.4.10 and now says what the CSV `latency_ms` column is: the compute time of one audio callback, not round-trip latency through the interface and the room.
- The CSV file is closed when the stream cannot be opened (it was left open).
- New `tests/test_record_session.py` (14 cases) with an in-process fake `sounddevice`: CSV header, `start`/`stop` rows and the start note, stream arguments, the `g`/`h`/`c`/`m`/`q` commands and an unknown command, EOF on stdin, sparse `callback` rows with compute time and block budget, an `xrun` row from a status flag, a side-chain `howl_on` row at the tone frequency, closed-loop with a reference channel, channel validation, and the file being closed after a stream error.

## 0.4.18 — 2026-12-11

`nullyn process` fails cleanly and no longer truncates the output to a short reference (issue #83). Engine and audio output unchanged for valid equal-length inputs.

- A missing or non-audio input file, a missing or non-audio reference file, and an output path that cannot be written now end with one line (`nullyn process: cannot read mic file 'x': ...`, exit 1) instead of a `soundfile.LibsndfileError` traceback.
- A reference shorter than the mic used to cut the mic, and the output, to the shorter length without a word (48,000-sample mic with a 30,000-sample ref wrote 30,000 samples). The whole mic is now processed, the missing reference is treated as silence, and a note goes to stderr. A longer reference is cut to the mic length, as before.
- A multi-channel mic or reference file is still read as channel 1; stderr now says so.
- New `tests/test_cli_process.py` (8 cases): each message, short and long reference against explicitly padded or cut files (byte-equal output), the stereo note, and equal-length mono input driven against the engine directly.

## 0.4.17 — 2026-12-11

Filter update without the NumPy iterator buffer (issue #81). Audio output is byte-identical to 0.4.16.

- `_adapt` multiplied `conj(X)` by `E / nrm` through a stride-0 broadcast, which makes NumPy allocate a 128 KiB iterator buffer on every call (130.9 KiB by tracemalloc, twice per block). `E / nrm` is now written into a persistent (P, K) buffer and the product uses that. Same products, same values.
- Transient allocation per `process()` block (`bench_latency.py`, tracemalloc peak): 48 kHz 158.1 → 37.4 KiB, 16 kHz 77.5 → 13.4 KiB (413.8 and 140.8 KiB before 0.4.14). Persistent array memory: 4.53 → 4.72 MB at 48 kHz, 1.53 → 1.60 MB at 16 kHz.
- Speed: no measurable change. Six interleaved main/branch pairs (`bench_latency.py`, 48 kHz closed loop, seed 20261126): median 0.679–0.727 ms (main) vs 0.688–0.748 ms (branch), p95 1.927–2.021 vs 1.946–2.144 ms, p99 2.364–2.766 vs 2.531–3.027 ms. The ranges overlap; the isolated multiply is 14.2 vs 13.8 µs.
- New test in `tests/test_afc_fft_buffers.py`: the tiled product is bit-equal to the broadcast form and one `_adapt` call peaks below 64 KiB (it was 145 KiB).

## 0.4.16 — 2026-12-10

Tests for the numba kernel bodies and the no-numba fallback (issue #77). Tests only; no library code changed and audio output is bit-identical.

- New `tests/test_accel_pyfuncs.py` (13 cases). `_levinson_nb.py_func` and `_sosfilt_nb.py_func`, the original Python bodies of the numba kernels, are compared with `scipy.linalg.solve_toeplitz` and `scipy.signal.sosfilt` for several orders and filter counts, with `a0 != 1`, white noise, an empty block and state continuation; the compiled kernels are compared with the Python bodies; `sosfilt` is checked not to modify the caller's state array.
- `NULLYN_NUMBA=0` is run in a subprocess, so the fallback branch (`HAS_NUMBA` false, kernels `None`, `warmup()` a no-op, SciPy results bit-equal) is exercised even when numba is installed. Without numba the kernel tests skip (12 skipped, 1 passed).
- Line coverage: `_accel.py` 46% → 90%, package 90% → 92% (`pytest-cov`, numba installed). The remaining `_accel.py` lines are the `ImportError` branch of the numba import and the lines that only run without numba in the same process.

## 0.4.15 — 2026-12-10

CI runs on more than one Python and dependency set (issue #76). Library code and audio output unchanged.

- `test` job is now a matrix: Python 3.10, 3.11, 3.12 and 3.13, plus one extra Python 3.10 row pinned to the lower bounds declared in `pyproject.toml` (`numpy==1.24.*`, `scipy==1.11.*`, `soundfile==0.12.*`). Before, CI ran only Python 3.12 with the newest packages.
- New `test-numba` job (Python 3.12, `pip install -e ".[dev,fast]"`) that asserts `nullyn._accel.HAS_NUMBA` and runs the suite with the numba kernels active. Before, CI never ran the numba path, which is the default notch path on a laptop with `nullyn[fast]`.
- Checked locally before pushing, with the 0.4.14 suite (132 tests): Python 3.10 with numpy 1.24.4 / scipy 1.11.4: 126 passed, 6 skipped (the 5 NumPy-2 FFT-buffer tests and the numba test; numba not installed); Python 3.10 with numpy 2.2.6 / scipy 1.15.3: 131 passed, 1 skipped (numba); Python 3.11 with numpy 2.4.6 / scipy 1.17.1 and numba: 132 passed; Python 3.13: 132 passed. No compatibility fix was needed.
- The `bench` job is unchanged (Python 3.12).

## 0.4.14 — 2026-12-10

Persistent FFT buffers in the canceller (issue #75). Audio output is byte-identical to 0.4.13.

- The filter update (`_adapt`) and the filter output (`_yhat`) reuse persistent buffers instead of allocating a (P, 2B) irfft output, a zero-padded strided copy, a (P, K) rfft output and a (P, K) product on every call. Needs `numpy.fft` `out=` (NumPy 2.0); older NumPy keeps the previous path, with the same values.
- Transient allocation per `process()` block (`bench_latency.py`, tracemalloc peak): 48 kHz 413.8 → 158.1 KiB, 16 kHz 140.8 → 77.5 KiB. Persistent array memory goes up by the buffers: 3.93 → 4.53 MB at 48 kHz, 1.33 → 1.53 MB at 16 kHz.
- Speed: paired in-process A/B of the canceller alone (48 kHz, `ClosedLoopAFC.process` + `push_ref`, 10 alternating rounds, seeded): median 0.526 → 0.504 ms (-4.3%), p95 0.813 → 0.785 ms, p99 0.889 → 0.835 ms; every round of the new path was faster than every round of the old one. In the full engine benchmark (`bench_latency.py`, 6 interleaved main/branch pairs) the difference is inside the run-to-run noise: median 0.648–0.689 (main) vs 0.634–0.671 ms (branch), p95 1.665–1.812 vs 1.665–1.828 ms, p99 1.786–2.159 vs 1.844–2.101 ms.
- New `tests/test_afc_fft_buffers.py` (bit-identical to the allocating path over 260 blocks at 16 and 48 kHz with and without tracking, `_yhat` against the reference formula, allocation ceiling, reset).

## 0.4.13 — 2026-12-10

Tests for the `nullyn rt` start-up path and the device table, using a fake `sounddevice` (issue #73). Tests only; no library code changed and audio output is bit-identical.

- New `tests/test_cli_rt.py` (23 cases) puts an in-process stand-in for `sounddevice` in `sys.modules`: `query_devices`, `default.device`, and a `Stream` context manager that drives the real `RtCallback` with a few blocks. A patched `time.sleep` stops the 1 Hz status loop with Ctrl-C after one status line, so CI needs no audio hardware.
- Covered: `nullyn list-devices` and `nullyn rt --list-devices` output with default-device marks; the install hint when `sounddevice` is missing; device lookup by index, by name substring with the input/output filter, no match, and ambiguous match; input/output channel-count errors, `closedloop` without `--ref-channel`, bad `--blocksize` and `--latency` (none of these open a stream); the `sd.Stream` arguments (sample rate, block size, devices, channel counts, dtype, latency); `auto` without a reference falling back to notch; mono output devices; the FIFO-delay warning for a block that is not a multiple of the engine block; the `--priority` and `--gc-freeze` hints; reported-latency fallbacks; and the status line and shutdown summary.
- The audio the fake stream receives is checked bit-exact against the engine run directly on the same input (closed loop on output channel 3, notch on channel 1), with the other output channels zeroed.
- Line coverage: `cli.py` 74% → 98%, package 86% → 90%.

## 0.4.12 — 2026-12-09

Real-time callback robustness and input validation (issue #71). Engine DSP is unchanged; audio output is bit-identical.

- `RtCallback` no longer raises inside the audio callback when PortAudio delivers more frames than the stream `blocksize` (before: `ValueError: could not broadcast input array from shape (150,) into shape (64,)`, which aborts the stream). The preallocated buffers grow once to the larger size; the steady-state path is still allocation-free.
- Channel numbers are 1-based. `RtCallback` now raises `ValueError` for a channel below 1 or a `blocksize` below 1, and `nullyn rt` exits with a clear message for `--mic-channel`, `--ref-channel` or `--output-channel` below 1 before opening any device. Before, channel 0 became index -1 and silently used the last channel.
- New `tests/test_rt_callback.py` (17 cases): channel routing, short and oversize frames (oversize output checked bit-exact against the engine), xrun counters, timing-ring wrap order, CLI channel validation, and `nullyn process --ref` including the sample-rate mismatch error. Line coverage: `rt.py` 62% → 90%, `cli.py` 67% → 74%, package 84% → 86%.

## 0.4.11 — 2026-12-08

Engine ignores NaN and infinite input samples instead of being poisoned by them (issue #69). Output for finite input is unchanged.

- Before: one NaN in a mic block, or one Inf in a reference block, left every later block NaN in `closedloop` and `auto` modes (300 of 300 following blocks in a 48 kHz, 400-block repro); `notch` mode emitted one bad block and recovered.
- Now `NullynEngine.process` replaces non-finite mic/ref samples with 0.0 on a copy (the caller's array is never changed) and counts them in `stats()["nonfinite_samples"]` (cleared by `reset()`). Output stays finite in all three modes.
- Cost with finite input: one `isfinite().all()` per input array, 0.71–0.73 µs at 64 or 192 samples. Paired in-process A/B on the closed-loop engine (seed 20261126): no measurable change in median, p95 or p99 (differences within run-to-run noise). The finite path returns the input untouched, so output is bit-identical.
- New `tests/test_nonfinite_input.py` (9 cases). README streaming-API example notes the behaviour. CONTRIBUTING.md no longer points at the removed README Real-time table (stale since #48). `ClosedLoopAFC.process` called directly is not guarded; the engine is the supported entry point.

## 0.4.10 — 2026-11-30

Remove the pending real-room test log table from the README (issue #47). Documentation only.

- Removed the README subsection **Results → Real-time**: its heading, the "Pending: Krish's room tests" line, the instruction to fill the table, and the placeholder table (Date (CT) … Notes, with one "pending" row). **Performance and complexity** stays.
- The `scripts/record_session.py` how-to (command and session keys) now lives in **v1 laptop setup**. The links that pointed at the removed section were updated: the `#real-time` link in Performance and complexity, the "Real-time results table" sentence, and the Room test issue template's description.

## 0.4.9 — 2026-11-30

README section on performance and complexity (issue #26). Documentation only.

- New README section **Performance and complexity**: a final benchmark of 0.4.8 against v0.2.0, run alternately in the same session (30 Nov 2026, shared Linux box, seed 20261126). 48 kHz closed loop: median 0.686–0.728 → 0.554–0.565 ms, p95 2.659–2.839 → 1.415–1.436 ms, p99 3.078–3.213 → 1.679–1.854 ms, transient allocation 799.2 → 413.8 KiB. 16 kHz closed loop: p95 1.489–1.596 → 0.825–0.865 ms. Notch only at 48 kHz: median 0.076–0.079 → 0.027 ms.
- Per-stage time and space table for the current code, with measured stage shares and persistent memory (3.89 MB at 48 kHz, 1.31 MB at 16 kHz). Also records which optimisations were not adopted because they failed the quality gate, and what is not measured (real-hardware PortAudio latency, ASIO/CoreAudio, analog round trip, laptop GC/priority flags, real rooms).
- `docs/performance.md` status and progress log updated. Raw data in `docs/perf/issue-26/`.

## 0.4.8 — 2026-11-29

Per-instance constants instead of per-call rebuilds (issue #25). No change in behaviour.

- `ClosedLoopAFC` computes the LPC lag window once in `__init__`, caches `10 ** (erle_drop_db / 10)` and `10 ** (prefer_slow_db / 10)` per value (recomputed if the attribute changes), and builds the zero-padded `[0…0, e]` and `[prev, m]` FFT inputs in preallocated 2B buffers instead of `np.concatenate`. `SideChain.analyze` writes the peak mask and fractional offsets straight into the history rows instead of allocating and copying them.
- Measured gain is within the box's noise. Interleaved at 48 kHz (4 pairs): `push_ref` 19.14–21.35 → 19.72–20.52 µs, `_update_lpc` 152.26–172.64 → 148.24–160.29 µs. Stage profiler (single runs): `afc.lpc+ltp` 0.319 → 0.289 ms/call, `sidechain.analyze` 0.449 → 0.421 ms/call. End to end, 48 kHz closed-loop p95/p99 1.535–1.592 / 1.978–2.002 ms → 1.454–1.486 / 1.809–1.848 ms, interleaved with 0.4.7; allocation peak unchanged at 413.8 KiB.
- Bit-exact: engine output over 1.5 s at 16 and 48 kHz (sound-check, tracking, notch fallback) is identical to 0.4.7 on the development box; a committed fingerprint pins it (atol 1e-9 for other machines). Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.7 — 2026-11-29

Continuous integration with a latency regression check (issue #23). No change in the package.

- New GitHub Actions workflow `.github/workflows/ci.yml` on every pull request and on pushes to main: `pytest` (Python 3.12, without numba), and on pull requests `bench_latency.py --quick` for the base branch and the head on the same runner. The JSON results are uploaded as the `bench-latency` artifact.
- New `scripts/compare_bench.py`: fails a configuration only if its median is more than 25% above the base **and** at least 0.010 ms slower; p95/p99 are reported, not enforced. Tests in `tests/test_compare_bench.py`. The audio quality gate stays local (it needs the private research workspace).

## 0.4.6 — 2026-11-29

Prewhitening FIR as a sparse cascade at long pitch lags (issue #22). No intended change in behaviour.

- With the LTP on, `A_f = A ⊛ (1 − b·z^−T)` was applied as one dense convolution of up to 977 taps. When `T ≥ 500` samples, `_fir` now applies the 17-tap LPC FIR and then `r[n] − b·r[n−T]`. Shorter lags keep the dense path, because the cascade was measured slower there (0.75× at T = 120, 0.88× at T = 400 at 48 kHz; slower at every lag at 16 kHz, where lags stop at 320).
- In-place `_fir` micro-benchmark at 48 kHz (8 interleaved pairs, seed 22): T = 500 10.37 → 8.42 µs (1.23×), T = 600 11.57 → 8.96 µs (1.29×), T = 800 14.21 → 9.90 µs (1.44×), T = 960 12.57 → 11.34 µs (1.11×); T ≤ 499 unchanged (0.99–1.00×, same code). Max difference 8.9e-16. Stage profiler, `afc.lpc+ltp` 0.384 → 0.326 ms/call and `push_ref` 0.038 → 0.037 ms (single runs, noisy). End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.453–1.510 / 1.814–1.858 ms → 1.422–1.751 / 1.665–2.204 ms, interleaved with 0.4.5.
- A unit test pins the cascade to the dense FIR within 1e-12 on output and filter weights over 1.5 s of periodic input at 48 kHz (cascade used) and 16 kHz (not used). Quality gate on all 575 held-out steady scenarios (SIMULATED, 16 kHz, so the dense path): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.5 — 2026-11-28

Engine and side-chain buffers without per-call concatenation (issue #20). No change in behaviour.

- When the callback is one AFC block and the FIFOs are empty, `NullynEngine.process` calls the canceller directly instead of concatenating input and output FIFOs. Otherwise leftover input is packed in preallocated B-sample buffers and leftover output is packed in a fixed buffer that grows only if a call needs more. `NotchSuppressor.process` writes hop chunks into a preallocated output array instead of `np.concatenate`.
- `SideChain.push` writes into a circular window of length `nfft` and assembles the FFT input only when a frame is due, instead of concatenating `buf` and `x` and copying the 3,072-sample window on every call.
- Isolated engine FIFO (dummy AFC, 8 interleaved pairs): at N = B = 192, 2.47–2.66 µs (median 2.55) → 0.45–0.51 µs (median 0.48), 5.32×; tracemalloc peak 7.1 KiB → 0.1 KiB. At N = 128 the ring path is not a speed-up (median 2.33 → 2.54 µs) but peak allocation fell 8.6 KiB → 1.4 KiB. `SideChain.push` of 192 samples at 48 kHz: wall time within noise (median 80.25 → 80.03 µs); tracemalloc peak 181.3 KiB → 131.6 KiB.
- End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.296–1.354 / 1.452–1.536 ms → 1.364–1.396 / 1.577–1.691 ms, interleaved with 0.4.4. The benchmark's transient peak stayed at 414 KiB (the canceller still dominates that tracer).
- A unit test pins the new engine, side-chain and notch paths to the previous concatenate implementations within 1e-12, including mixed callback sizes. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.4 — 2026-11-28

Faster side-chain neighbour search (issue #19). No change in behaviour.

- `SideChain.analyze` computed a 1-bin neighbour-or and neighbour-max with six `np.roll` calls on the 1,537-bin history arrays. It now uses padded slices into preallocated buffers, which is exactly `src | roll(src, 1) | roll(src, -1)` (and the same for `maximum`).
- Interleaved micro-benchmark of `analyze` with `_features` stubbed (2 s of the equivalence-test signal, 125 frames, 8 pairs): at 48 kHz, 151.76–169.49 µs (median 153.53) → 106.91–113.02 µs (median 109.95), 1.40×; at 16 kHz, 122.99–139.55 µs (median 128.27) → 78.80–111.10 µs (median 84.12), 1.52×. In the stage profiler (with features), `sidechain.analyze` went from 0.526 to 0.454 ms/call (0.132 → 0.113 ms/block). End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.400–1.692 / 1.589–2.144 ms → 1.516–1.650 / 1.779–2.084 ms, interleaved with 0.4.3. Peak transient allocation stayed at 414 KiB.
- `scipy.fft.rfft` and `X.real**2 + X.imag**2` were measured and not adopted. `scipy.fft` official-failed (0 flips; howling-run LSD up to 0.76 dB, 1 run > 0.5 dB; non-howling max |ΔLSD| 4.85e-13). The power formula official-passed (max howling-run LSD 0.417 dB) but moved 7 howling runs by more than 1e-6 dB, so the spectrum stays `np.fft.rfft` and `np.abs(X)**2`.
- A unit test pins candidates and features to the previous `analyze` within 1e-9. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.3 — 2026-11-28

Faster LTP pitch search at 48 kHz (issue #18). No intentional change in behaviour.

- The lag search used `np.correlate(seg, cur, "valid")` (768 × 841 at 48 kHz). It now uses `scipy.fft` with a precomputed `next_fast_len` size (2376) at 48 kHz, and keeps `np.correlate` at 16 kHz, where the FFT path was measured slower (0.32×).
- Interleaved micro-benchmark of the search itself at 48 kHz (seed 18, 8 pairs): `np.correlate` 53.94–60.07 µs (median 56.74) → 43.00–59.96 µs (median 45.46), 1.25×, max abs difference 6.4e-14. End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.504–1.543 / 1.768–1.976 ms → 1.571–1.604 / 1.865–1.974 ms, interleaved with 0.4.2. The combined `lpc+ltp` stage in the profiler was also within noise.
- A unit test pins the 48 kHz path to `np.correlate` within 1e-12 and checks that the chosen lag matches; the 16 kHz path stays bit-exact. Quality gate on all 575 held-out steady scenarios (SIMULATED, 16 kHz, so the `np.correlate` path): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.2 — 2026-11-28

Real-time callback hygiene (issue #17). No change in DSP behaviour.

- The `nullyn rt` callback now copies each float32 input column into a preallocated float64 buffer (`np.copyto`) instead of `astype` on a strided view, writes the output channel in place, and records callback times in a fixed-size ring (trailing 4096 blocks) instead of an unbounded Python list.
- Optional `--gc-freeze` freezes the Python GC after a warm-up block, and `--priority` asks for `nice -10`. Both are laptop hints, not required for correct audio. GC on/off/freeze was previously measured as no gain on the shared box (median 0.765 / p99 3.45 ms vs off 0.779 / 3.99 and freeze 0.813 / 3.87).
- With a dummy engine (so only the wrapper is measured), tracemalloc peak over 200 callbacks of 192 samples went from 3500 bytes to 308 bytes. Wrapper wall time on this box was 7.29 µs → 12.13 µs; that is not a claimed speed-up. End to end, 48 kHz closed-loop p95/p99 is within the box's noise: 1.594–1.611 / 1.870–1.902 ms → 1.583–1.627 / 1.931–2.076 ms, interleaved with 0.4.1. The engine's own allocations are unchanged (peak 414 KiB) and are out of scope for this issue.
- Bit-exact: a unit test pins the new callback's output to the previous `astype` path. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.1 — 2026-11-28

Notch bank bookkeeping without per-hit allocations (issue #14). No change in behaviour.

- `NotchBank` preallocates `max_notches` rows for `sos` and `zi` and keeps a running active count. `hit` and `tick` update those buffers in place (no `np.vstack` / `np.delete`), and `process` rebuilds only the rows whose frequency or gain changed, with a vectorised RBJ coefficient routine.
- At 48 kHz, `NotchBank.process` went from 0.033–0.034 ms to 0.024 ms per block in the stage profiler. End to end, 48 kHz closed-loop p95/p99 is within the box's noise in this session: 1.279–1.294 / 1.447–1.485 ms → 1.238–1.278 / 1.342–1.467 ms, interleaved with 0.4.0. Peak transient allocation in the benchmark stayed at 414 KiB (the canceller still dominates that tracer).
- Bit-exact: a new test drives the preallocated bank and the previous vstack/delete bank with the same hit/tick/process sequence, including evictions and releases, and checks output, state and coefficients for exact equality. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.4.0 — 2026-11-28

Optional numba backend for the notch biquad cascade (issue #13). No change in behaviour when the extra is installed.

- New optional extra: `pip install nullyn[fast]` (numba). `nullyn._accel` uses a compiled DF2T biquad cascade in place of `scipy.signal.sosfilt` when numba is present, and falls back to SciPy when it is not. The kernels are compiled at engine (and canceller / notch-bank) construction so the first audio callback does not pay JIT time (`cache=True`, no `fastmath`).
- At 48 kHz, `NotchBank.process` went from 0.078–0.080 ms to 0.032–0.034 ms per block (about 2.4×). Micro-benchmarks on a 192-sample block: 19.23 → 3.37 µs at 4 notches (5.70×), 20.89 → 7.88 µs at 12 (2.65×), 25.62 → 13.23 µs at 24 (1.94×). End to end, 48 kHz closed-loop p95 1.325–1.333 → 1.266–1.275 ms, p99 1.469–1.647 → 1.394–1.424 ms, interleaved with 0.3.3 in the same session.
- A numba Levinson-Durbin kernel is included and tested (15.22 → 0.83 µs, typical frames within ~2e-16 of `solve_toeplitz`) but is not used in `_update_lpc`. Replacing SciPy's solver moved LSD on already-howling quality-gate runs by up to 7.5 dB (0 howl flips; non-howling runs stayed within 3.5e-10 dB). The audio path keeps `solve_toeplitz` so the gate stays bit-exact.
- Bit-exact: new tests pin the cascade to `scipy.signal.sosfilt` (exact equality) and the Levinson kernel to `solve_toeplitz` (≤ 1e-12), and check that construction warms the kernels up. Quality gate on all 575 held-out steady scenarios (SIMULATED), with numba enabled: 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.3 — 2026-11-27

Cheaper canceller update (issue #11). No change in behaviour.

- The NLMS normaliser `Σ_p Xp` and `conj(X)` are computed once per block and shared by the slow and fast filters, instead of once per filter. The update writes into persistent scratch buffers and updates `W` in place (`rfft(n=2B)` zero-pads instead of concatenating zeros).
- At 48 kHz the update went from 0.217–0.239 ms to 0.167–0.171 ms per filter call, and the mean block from 0.971–1.034 ms to 0.847–0.870 ms (stage profiler). The peak transient allocation per block went from 799 KiB to 414 KiB at 48 kHz and from 270 KiB to 141 KiB at 16 kHz. End to end, p95/p99 is within the box's noise in this session: 48 kHz closed-loop p95 1.64–1.76 → 1.62–1.79 ms.
- Bit-exact: a new test checks the update against the 0.3.2 code. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.2 — 2026-11-26

Canceller history without per-block shifts (issue #10). No change in behaviour.

- The partition histories `X`, `Xw`, `Xp` and `Xp0` are now sliding (P, K) windows over buffers of 2P rows. A new block writes one row (O(K)) instead of shifting all P rows (O(P·K)), and the window is copied to the upper half once every P blocks. `self.X` etc. are still contiguous (P, K) arrays, so the filter and update code is unchanged.
- `push_ref` went from 0.068 ms to 0.038 ms per block at 48 kHz (1.8×, about −30 µs per block). End to end this is within the box's noise: 48 kHz closed-loop median 0.699–0.729 → 0.661–0.727 ms, p95 1.52–1.61 → 1.45–1.63 ms.
- Bit-exact: a new test checks the windows against the old shift register over 4P+3 blocks, including the sound-check phase. Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.1 — 2026-11-26

Faster side-chain features (issue #9). No change in behaviour.

- `SideChain._features` fits its two level slopes in closed form instead of with `np.polyfit`, reads the 8-frame history with one fancy-indexed slice instead of Python list comprehensions, and uses a small exact `np.std` replacement. Per candidate it went from 0.151 ms to 0.050 ms (3.0×), and the whole side-chain frame from 0.944 ms to 0.457 ms at 48 kHz.
- Benchmark (same seed, interleaved with 0.3.0): 48 kHz closed-loop p95 2.04–2.13 ms → 1.52–1.61 ms, p99 2.39–2.47 ms → 1.76–1.84 ms; 16 kHz p95 1.454 → 0.918 ms; notch-only 48 kHz p95 1.153 → 0.581 ms.
- Features match the old code to within 4e-14 (only the two slopes differ at all). Quality gate on all 575 held-out steady scenarios (SIMULATED): 0 howl flips, 0 dB LSD change, identical output fingerprint.

## 0.3.0 — 2026-11-26

Real-time CLI defaults that add no engine delay (issue #8). Minor bump: the `nullyn rt` default changes.

- With a reference channel, `nullyn rt` and `scripts/record_session.py` now default the callback block to the engine's 4 ms block (192 samples at 48 kHz) instead of 128. At 48 kHz a 128-sample callback made the engine FIFO add **128 samples (2.67 ms)** of delay; the default now adds **0**. Notch-only keeps 128.
- New `--latency` option (default `low`; `high` or seconds also work). It is passed to PortAudio, which defaulted to `high` before. The real-world effect depends on the driver and was not measured on hardware.
- The CLI prints the engine FIFO delay and warns when a `--blocksize` is not a multiple of the engine block. New `NullynEngine.fifo_delay_samples(n)` and `nullyn.engine.fifo_delay_samples(n, block)`.
- No DSP change: quality gate on all 575 held-out steady scenarios (SIMULATED) is identical to 0.2.1 (0 howl flips, 0 dB LSD change).

## 0.2.2 — 2026-11-26

Tagline update (GitHub issue #28).

- README now leads with the tagline “More gain. No feedback pain.”
- Package description in `pyproject.toml` includes the tagline. No algorithm or API changes.

## 0.2.1 — 2026-11-26

Faster LPC update in the closed-loop canceller (issue #7). No change in behaviour.

- `ClosedLoopAFC._update_lpc` now computes only the 17 autocorrelation lags it uses instead of all 6,143 (`np.correlate(..., "full")`): O(N_w·p) instead of O(N_w²). The autocorrelation step is 52× faster at 48 kHz, and the whole LPC/LTP update went from 1.02 ms to 0.27 ms per call.
- 48 kHz closed-loop benchmark (same seed, same box, interleaved runs): p95 per block 2.96–3.16 ms → 2.26–2.35 ms, p99 3.43–3.63 ms → 2.49–2.82 ms, blocks over the 4 ms budget 32–48 → 3–14 of 7,500. Median unchanged (~0.77 ms).
- Bit-exact: the quality gate on all 575 held-out steady scenarios (2,875 runs, SIMULATED) shows 0 howl flips, 0 dB LSD change and an identical output fingerprint (RMS and sampled values) on every run.

## Unreleased — performance tooling (issue #6)

No change to the `nullyn` package; tooling and docs only, so no version bump.

- `scripts/bench_latency.py`: seeded closed-loop latency benchmark at 48 kHz and 16 kHz (median, p95, p99, max, jitter, deadline misses, GC, transient allocation peak).
- `scripts/profile_hotspots.py`: per-stage timers and a cProfile mode.
- `scripts/quality_gate.py`: replays the SIMULATED held-out steady protocol with the package canceller and compares howl flags, LSD and output against a baseline. On v0.2.0 it reproduces the published counts exactly (331 / 1,725 matched runs, 4 / 690 static, 327 / 1,035 walking).
- `docs/performance.md`: per-block pipeline, time and space complexity per stage, and the v0.2.0 latency baseline. Tracking issue #27 lists the 20 performance steps in order.

## 0.2.0 — 2026-11-26

Closed-loop tracking for a moving microphone (GitHub issue #1).

- The canceller now runs a slow/accurate filter beside a faster one, detects a path change from a drop in ERLE, raises the fast step size, and backs off (plus a more aggressive notch fallback) when a stale prediction would make the residual louder than the mic. `tracking=False` restores the v0.1 canceller.
- SIMULATED, same 575 held-out scenarios, gains, and seeds as `summary.json` (07:46 CT). New closed-loop run 15:11 CT, America/Chicago. Walking howl fell from 37.6% to 31.6% (327 / 1,035 runs) but is still just above the classic notch's 30.7%. Static howl stayed at 0.6% (4 / 690; was 0.7%) with the same +15.5 dB headroom at ≤50% risk. Walking headroom rose from +2.5 dB to +3.0 dB. Overall matched howl fell from 22.8% to 19.2%; overall headroom rose from +4.0 dB to +6.0 dB.
- Per-block CPU at 48 kHz / 192 is still inside the 4.000 ms median budget (0.684–0.694 ms median, about 17% load, vs 0.356–0.394 ms in 0.1.0). The two-filter path is the reason for the increase. p95 on this shared VM can still meet or exceed the budget.
- README charts regenerated from the new closed-loop numbers (labelled SIMULATED, 15:11 CT) and the new CPU timings.

## 0.1.0 — 2026-11-26

Initial public release, maintained by Krish Moodbidri.

- Installable `nullyn` package with a streaming `process(mic_block, ref_block=None)` API, offline and real-time CLIs, a synthetic feedback demo, and tests.
- Notch layer steered by Nullyn AI v0 or a classic detector; optional closed-loop canceller in `nullyn.closedloop`.
- Algorithm paper in `paper/`.
- Released under the MIT License.
- README result charts of the simulated closed-loop steady protocol (`summary.json`, 07:46 CT, 26 Nov 2026) and the measured per-block CPU timings, plus a link to the project website at [nullyn.ai](https://nullyn.ai).
- Project status, collaborator help-wanted areas, and the v1 / v2 / v3 roadmap (no dates).
