"""Causal side-chain analysis: spectral peak candidates and per-candidate features.

Runs on the mic (or residual) signal every hop samples on a Hann window.
Nothing here touches the audio path; it only produces (frequency, features)
for each candidate peak, which a detector turns into notch decisions.

Window and hop lengths scale with sample rate so that a 64 ms window and
16 ms hop are used at any rate (1,024 / 256 samples at the 16 kHz research rate).
"""

from __future__ import annotations

import math

import numpy as np

from . import _accel
from ._accel import HAS_NUMBA
from .constants import RESEARCH_FS

# numpy.fft ``out=`` needs NumPy 2.0 (see closedloop/afc.py, issue #75).
_FFT_OUT = int(np.__version__.split(".")[0]) >= 2

NFFT_AT_16K = 1024  # 64 ms window at 16 kHz
HOP_AT_16K = 256    # 16 ms hop
NCAND = 5           # candidate peaks per frame
HIST = 64           # frames of history (~1 s)
FMIN, FMAX = 80.0, 7800.0

_J8 = np.arange(8)
_X4 = np.arange(4) - 1.5      # centred abscissae for the closed-form slopes
_X8 = np.arange(8) - 3.5
_D4 = float(_X4 @ _X4)
_D8 = float(_X8 @ _X8)

def _lv(P, j, nb):
    """Level at bin ``j``: max of the 3 bins around ``round(j)``, or -120 outside."""
    j = int(round(j))
    if j < 1 or j >= nb - 1:
        return -120.0
    return max(P[j - 1], P[j], P[j + 1])


def _sum_le7(x, n):
    """Sequential float64 sum. Matches ``ndarray.sum()`` for n < 8."""
    s = float(x[0])
    for i in range(1, n):
        s += float(x[i])
    return s


def _sum8(x0, x1, x2, x3, x4, x5, x6, x7):
    """NumPy pairwise sum of 8 float64 values (n < 8 is sequential; n == 8 uses 8 accumulators)."""
    return ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))


def _std_le7(x, n):
    """``np.std`` of n in 2..7, same operations as ``_var``: sum/n, subtract, square, sum/n, sqrt."""
    mean = _sum_le7(x, n) / n
    d0 = float(x[0]) - mean
    ss = d0 * d0
    for i in range(1, n):
        d = float(x[i]) - mean
        ss += d * d
    return math.sqrt(ss / n)


def _std8(x0, x1, x2, x3, x4, x5, x6, x7):
    """``np.std`` of 8 float64 values, with NumPy's pairwise sums."""
    mean = _sum8(x0, x1, x2, x3, x4, x5, x6, x7) / 8.0
    d0 = x0 - mean
    d1 = x1 - mean
    d2 = x2 - mean
    d3 = x3 - mean
    d4 = x4 - mean
    d5 = x5 - mean
    d6 = x6 - mean
    d7 = x7 - mean
    ss = _sum8(d0 * d0, d1 * d1, d2 * d2, d3 * d3, d4 * d4, d5 * d5, d6 * d6, d7 * d7)
    return math.sqrt(ss / 8.0)


def _argsort_top_peak_index(b, m, n_take):
    """``np.argsort(b[:m])[::-1][:n_take]`` as a list of Python ints."""
    take = m if n_take > m else n_take
    order = np.argsort(b[:m])
    return [int(order[m - 1 - j]) for j in range(take)]


def _top_peak_index(b, m, n_take):
    """Indices of the ``n_take`` largest entries of ``b[:m]``, descending.

    A single-pass top-``k`` scan with ``k = min(m, n_take + 1)`` is enough
    when those ``k`` values are strictly decreasing and contain no NaN.
    Ties among the top ``n_take`` values, a tie at the ``n_take`` /
    ``n_take + 1`` cutoff, or any NaN fall back to ``np.argsort`` so the
    order stays identical to ``np.argsort(b[:m])[::-1][:n_take]``. Ties
    strictly below the cutoff cannot change that prefix.
    """
    if n_take <= 0 or m <= 0:
        return []
    k = n_take + 1 if m > n_take else m
    take = m if n_take > m else n_take
    if isinstance(b, np.ndarray) and b.ndim == 1 and b.flags.c_contiguous:
        src = memoryview(b[:m])
    else:
        src = b
    t_val = [0.0] * k
    t_idx = [0] * k
    filled = 0
    for i in range(m):
        v = float(src[i])
        if v != v:
            return _argsort_top_peak_index(b, m, n_take)
        if filled < k:
            j = filled
            while j > 0 and t_val[j - 1] < v:
                t_val[j] = t_val[j - 1]
                t_idx[j] = t_idx[j - 1]
                j -= 1
            t_val[j] = v
            t_idx[j] = i
            filled += 1
        elif v > t_val[k - 1]:
            j = k - 1
            while j > 0 and t_val[j - 1] < v:
                t_val[j] = t_val[j - 1]
                t_idx[j] = t_idx[j - 1]
                j -= 1
            t_val[j] = v
            t_idx[j] = i
    for t in range(k - 1):
        if not (t_val[t] > t_val[t + 1]):
            return _argsort_top_peak_index(b, m, n_take)
    return t_idx[:take]


def _neigh_mean(neigh, n):
    """``np.mean`` of n in 1..10: NumPy sum divided by n."""
    if n < 8:
        s = _sum_le7(neigh, n)
    else:
        s = _sum8(float(neigh[0]), float(neigh[1]), float(neigh[2]), float(neigh[3]),
                  float(neigh[4]), float(neigh[5]), float(neigh[6]), float(neigh[7]))
        for i in range(8, n):
            s += float(neigh[i])
    return s / n


FEATURE_NAMES = [
    "papr", "pnpr", "phpr", "subhr", "ipmp", "slope4", "slope8", "fstd", "amstd",
    "dur", "birth_flux", "width", "logf", "lvl_vs_avg", "flux", "n_strong", "lvl_rel_max",
]


class SideChain:
    def __init__(self, fs=RESEARCH_FS, fmax=None):
        self.fs = float(fs)
        scale = self.fs / RESEARCH_FS
        self.nfft = int(round(NFFT_AT_16K * scale))
        if self.nfft % 2:
            self.nfft += 1
        self.hop = max(1, int(round(HOP_AT_16K * scale)))
        fmax = FMAX if fmax is None else fmax
        self.win = np.hanning(self.nfft)
        self.buf = np.zeros(self.nfft)
        self._ring = np.zeros(self.nfft)
        self._w = 0
        self.nb = self.nfft // 2 + 1
        self.kmin = max(2, int(FMIN / self.fs * self.nfft))
        self.kmax = min(int(fmax / self.fs * self.nfft), self.nb - 12)
        self.hist = np.full((HIST, self.nb), -120.0)
        self.pk_hist = np.zeros((HIST, self.nb), dtype=bool)
        self.fr_hist = np.zeros((HIST, self.nb))
        self.flux_hist = np.zeros(HIST)
        self.run = np.zeros(self.nb, dtype=int)
        self.birth_flux = np.zeros(self.nb)
        self.avg = np.full(self.nb, -120.0)
        self.t = 0
        self.pending = 0
        # Scratch for neighbour-or / neighbour-max without np.roll (issue #19).
        self._pad_bool = np.empty(self.nb + 2, dtype=bool)
        self._pad_int = np.empty(self.nb + 2, dtype=self.run.dtype)
        self._pad_f = np.empty(self.nb + 2, dtype=float)
        self._near_prev = np.empty(self.nb, dtype=bool)
        self._prev_run = np.empty(self.nb, dtype=self.run.dtype)
        self._bf = np.empty(self.nb, dtype=float)
        # Scratch for the spectrum and the flux / mean-power sums (issue #82):
        # the same ufuncs in the same order, writing into persistent buffers.
        self._wbuf = np.empty(self.nfft)
        self._Pbuf = np.empty(self.nb)
        self._tmp = np.empty(self.nb)
        self._Xbuf = np.empty(self.nb, dtype=complex) if _FFT_OUT else None
        # Scratch for the peak mask and run tracking (issue #94): run,
        # birth_flux and avg are updated in place instead of being rebuilt.
        self._ge = np.empty(self.nb, dtype=bool)
        # Scratch for the peak interpolation (issue #96 / #104): neighbour
        # bins of every peak, written with take into persistent buffers.
        self._s1 = np.empty(self.nb)
        self._sb = np.empty(self.nb, dtype=bool)
        self._km1 = np.empty(self.nb, dtype=np.intp)
        self._kp1 = np.empty(self.nb, dtype=np.intp)
        self._pa = np.empty(self.nb)
        self._pb = np.empty(self.nb)
        self._pc = np.empty(self.nb)
        # Scratch for _features: peak positions over 6 frames and the 10
        # bins around a candidate used for the peak-to-neighbour ratio.
        self._fpos = np.empty(8)
        self._neigh = np.empty(10)
        self._cont_prev = np.empty(self.nb, dtype=bool)
        self._born = np.empty(self.nb, dtype=bool)
        self._cont = np.empty(self.nb, dtype=bool)
        # Tiny scratch for the optional Numba top-k scan (issue #112).
        self._tops = np.empty(NCAND, dtype=np.intp)
        self._tk_val = np.empty(NCAND + 1, dtype=np.float64)
        self._tk_idx = np.empty(NCAND + 1, dtype=np.intp)
        # Compile SideChain kernels now so a standalone caller never pays
        # JIT time on the first audio callback.
        _accel.warmup()

    def reset(self):
        self.buf[:] = 0
        self._ring[:] = 0
        self._w = 0
        self.hist[:] = -120.0
        self.pk_hist[:] = False
        self.fr_hist[:] = 0
        self.flux_hist[:] = 0
        self.run[:] = 0
        self.birth_flux[:] = 0
        self.avg[:] = -120.0
        self.t = 0
        self.pending = 0

    def push(self, x):
        """Feed a block; returns a list of frames, each a list of candidates.

        The analysis window slides through ``x`` at hop intervals, so a long
        array and a sequence of short blocks produce the same frames.
        """
        out = []
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size == 0:
            return out
        n = x.size
        i = 0
        # Circular window: write incoming samples into a ring of length nfft
        # and assemble the FFT input only when a frame is due (issue #20).
        while i < n:
            until = self.hop - self.pending
            if until <= 0:
                until = self.hop
            take = min(n - i, until)
            self._write_ring(x[i:i + take])
            self.pending += take
            i += take
            if self.pending >= self.hop:
                self._assemble_window()
                out.append(self.analyze())
                self.pending -= self.hop
        return out

    def _write_ring(self, src):
        n = src.size
        if n == 0:
            return
        cap = self.nfft
        ring = self._ring
        if n >= cap:
            ring[:] = src[-cap:]
            self._w = 0
            return
        w = self._w
        end = w + n
        if end <= cap:
            ring[w:end] = src
            self._w = 0 if end == cap else end
        else:
            k = cap - w
            ring[w:] = src[:k]
            ring[:n - k] = src[k:]
            self._w = n - k

    def _assemble_window(self):
        """Copy the last nfft ring samples into self.buf, oldest first."""
        w = self._w
        if w == 0:
            np.copyto(self.buf, self._ring)
        else:
            self.buf[:-w] = self._ring[w:]
            self.buf[-w:] = self._ring[:w]

    def _neighbors_or(self, src):
        """src | roll(src, 1) | roll(src, -1), via a padded slice (issue #19)."""
        p = self._pad_bool
        p[0] = src[-1]
        p[1:-1] = src
        p[-1] = src[0]
        out = self._near_prev
        np.logical_or(p[1:-1], p[:-2], out=out)
        np.logical_or(out, p[2:], out=out)
        return out

    def _neighbors_max(self, src, pad, out):
        """max(src, roll(src, 1), roll(src, -1)), via a padded slice."""
        p = pad
        p[0] = src[-1]
        p[1:-1] = src
        p[-1] = src[0]
        np.maximum(p[1:-1], p[:-2], out=out)
        np.maximum(out, p[2:], out=out)
        return out

    def analyze(self):
        # P = 10 * log10(|rfft(buf * win)| ** 2 + 1e-12), evaluated in place.
        np.multiply(self.buf, self.win, out=self._wbuf)
        if _FFT_OUT:
            X = np.fft.rfft(self._wbuf, out=self._Xbuf)
        else:
            X = np.fft.rfft(self._wbuf)
        P = self._Pbuf
        np.abs(X, out=P)
        np.square(P, out=P)
        P += 1e-12
        np.log10(P, out=P)
        P *= 10
        prev = self.hist[(self.t - 1) % HIST]
        tmp = self._tmp
        np.subtract(P, prev, out=tmp)
        np.maximum(tmp, 0, out=tmp)
        flux = float(np.mean(tmp[self.kmin:self.kmax]))
        i = self.t % HIST
        self.hist[i] = P
        self.flux_hist[i] = flux
        lo, hi = self.kmin, self.kmax
        d = self.fr_hist[i]
        if HAS_NUMBA:
            # Single compiled pass: peak mask, parabolic offsets, packed
            # (k, P[k]), circular neighbour max/or, run and birth_flux.
            m = int(_accel._peaks_and_run_nb(
                P, lo, hi, self.nb, self.pk_hist[i], d,
                self.pk_hist[(self.t - 1) % HIST],
                self.run, self.birth_flux, flux,
                self._km1, self._pb, self._prev_run, self._bf,
            ))
            k = self._km1
        else:
            seg = P[lo - 1:hi + 2]
            # Write straight into this frame's history rows (issue #25) instead of
            # allocating fresh arrays and copying them in.
            is_pk = self.pk_hist[i]
            is_pk[:] = False
            mid = is_pk[lo:hi + 1]
            ge = self._ge[:mid.size]
            np.greater(seg[1:-1], seg[:-2], out=mid)
            np.greater_equal(seg[1:-1], seg[2:], out=ge)
            np.logical_and(mid, ge, out=mid)
            d[:] = 0.0
            k = np.nonzero(is_pk)[0]
            if len(k):
                # Parabolic peak interpolation, d = 0.5 * (a - c) / (a - 2 * b + c)
                # where |den| > 1e-9 and 0 elsewhere, evaluated in place on short
                # scratch arrays (same operations, same order). Neighbour bins
                # are gathered with take into persistent buffers (issue #104).
                m = len(k)
                km1 = self._km1[:m]
                kp1 = self._kp1[:m]
                a = self._pa[:m]
                b = self._pb[:m]
                c = self._pc[:m]
                np.subtract(k, 1, out=km1)
                np.add(k, 1, out=kp1)
                np.take(P, km1, out=a)
                np.take(P, k, out=b)
                np.take(P, kp1, out=c)
                den = self._s1[:m]
                np.multiply(b, 2, out=den)
                np.subtract(a, den, out=den)
                np.add(den, c, out=den)
                np.subtract(a, c, out=a)
                np.multiply(a, 0.5, out=a)
                np.divide(a, den, out=a)
                small = self._sb[:m]
                np.abs(den, out=den)
                np.greater(den, 1e-9, out=small)
                np.logical_not(small, out=small)
                np.putmask(a, small, 0.0)
                d[k] = a
            prev_pk = self.pk_hist[(self.t - 1) % HIST]
            near_prev = self._neighbors_or(prev_pk)
            prev_run = self._neighbors_max(self.run, self._pad_int, self._prev_run)
            bf = self._neighbors_max(self.birth_flux, self._pad_f, self._bf)
            # run = prev_run + 1 where a peak continues a neighbouring peak of the
            # previous frame, 1 where a peak is new, 0 elsewhere. prev_run and bf
            # are copies, so run and birth_flux can be overwritten in place.
            run = self.run
            cont_prev = self._cont_prev
            np.logical_and(is_pk, near_prev, out=cont_prev)
            run.fill(0)
            np.copyto(run, 1, where=is_pk)
            np.add(prev_run, 1, out=run, where=cont_prev)
            born = self._born
            np.equal(run, 1, out=born)
            np.logical_and(born, is_pk, out=born)
            cont = self._cont
            np.logical_not(born, out=cont)
            np.logical_and(cont, is_pk, out=cont)
            bfl = self.birth_flux
            bfl.fill(0.0)
            np.copyto(bfl, bf, where=cont)
            np.copyto(bfl, flux, where=born)
            m = len(k)
        pw = tmp[:hi - lo]
        np.divide(P[lo:hi], 10, out=pw)
        np.power(10, pw, out=pw)
        meanP = 10 * np.log10(np.mean(pw) + 1e-12)
        maxP = np.max(P[lo:hi])
        cands = []
        if m:
            # Top NCAND peaks by interpolated magnitude. A single-pass top-k
            # scan is used when the top NCAND+1 values are strictly decreasing;
            # ties or NaN fall back to np.argsort so the candidate order stays
            # identical to k[np.argsort(b)[::-1]][:NCAND].
            b = self._pb[:m]
            n_take = NCAND if m > NCAND else m
            if HAS_NUMBA:
                n_strong, need_fallback = _accel._topk_and_strong_nb(
                    self._pb, m, n_take, float(meanP),
                    self._tops, self._tk_val, self._tk_idx,
                )
                n_strong = int(n_strong)
                if need_fallback:
                    tops = _argsort_top_peak_index(b, m, n_take)
                else:
                    tops = self._tops
            else:
                np.greater(b, meanP + 20, out=self._sb[:m])
                n_strong = int(np.count_nonzero(self._sb[:m]))
                tops = _top_peak_index(b, m, n_take)
            for t in range(n_take):
                kk = int(k[tops[t]])
                if P[kk] < meanP + 6:
                    continue
                cands.append(self._features(kk, P, d[kk], meanP, maxP, flux, n_strong))
        # avg = 0.94 * avg + 0.06 * P: the same two products and one add.
        if self.t:
            self.avg *= 0.94
            np.multiply(P, 0.06, out=tmp)
            self.avg += tmp
        else:
            np.copyto(self.avg, P)
        self.t += 1
        return cands

    def _features(self, k, P, dk, meanP, maxP, flux, n_strong):
        nb = self.nb

        # neighbours k-8..k-4 and k+4..k+8, gathered into a scratch buffer
        lo_n, hi_n = P[max(k - 8, 0):max(k - 3, 0)], P[k + 4:k + 9]
        n1 = lo_n.shape[0]
        n_nb = n1 + hi_n.shape[0]
        neigh = self._neigh[:n_nb]
        neigh[:n1] = lo_n
        neigh[n1:] = hi_n
        np.divide(neigh, 10, out=neigh)
        np.power(10, neigh, out=neigh)
        # Mean matches np.mean; np.log10 stays (math.log10 is not bit-identical).
        pnpr = P[k] - 10 * np.log10(_neigh_mean(neigh, n_nb) + 1e-12)
        if HAS_NUMBA:
            # Core scan / harmonics / slopes / std / width in one compiled
            # kernel. np.log10 (pnpr) and np.log2 stay on NumPy.
            phpr, subhr, ipmp, slope4, slope8, fstd, amstd, width, f_hz = (
                _accel._extract_cand_core_nb(
                    int(k), P, float(dk), nb, self.hist, self.pk_hist,
                    self.fr_hist, int(self.t), HIST, self.fs, self.nfft,
                    self._fpos, _X4, _D4, _X8, _D8,
                )
            )
        else:
            kf = k + dk
            phpr = P[k] - max(_lv(P, 2 * kf, nb), _lv(P, 3 * kf, nb), _lv(P, 4 * kf, nb))
            subhr = P[k] - _lv(P, 0.5 * kf, nb)
            # Last 8 frames (newest first) of the bins around the candidate.
            # Direct scalar scan: no 8x3 gather buffers (issue #104).
            lo = 0 if k < 1 else k - 1
            hi = k + 2
            if hi > nb:
                hi = nb
            ncols = hi - lo
            newest = self.t % HIST
            hist = self.hist
            pk_hist = self.pk_hist
            fr_hist = self.fr_hist
            fpos = self._fpos
            nfp = 0
            ip_count = 0
            loc0 = loc1 = loc2 = loc3 = loc4 = loc5 = loc6 = loc7 = 0.0
            for r in range(8):
                ii = newest - r
                if ii < 0:
                    ii += HIST
                row = hist[ii]
                if ncols >= 3:
                    v0 = float(row[lo])
                    v1 = float(row[lo + 1])
                    v2 = float(row[lo + 2])
                    lvmax = v0 if v0 >= v1 else v1
                    if v2 > lvmax:
                        lvmax = v2
                elif ncols == 2:
                    v0 = float(row[lo])
                    v1 = float(row[lo + 1])
                    lvmax = v0 if v0 >= v1 else v1
                else:
                    lvmax = float(row[lo])
                if r == 0:
                    loc0 = lvmax
                elif r == 1:
                    loc1 = lvmax
                elif r == 2:
                    loc2 = lvmax
                elif r == 3:
                    loc3 = lvmax
                elif r == 4:
                    loc4 = lvmax
                elif r == 5:
                    loc5 = lvmax
                elif r == 6:
                    loc6 = lvmax
                else:
                    loc7 = lvmax
                if r < 6:
                    prow = pk_hist[ii]
                    cbest = -1
                    if ncols >= 1 and prow[lo]:
                        cbest = 0
                    elif ncols >= 2 and prow[lo + 1]:
                        cbest = 1
                    elif ncols >= 3 and prow[lo + 2]:
                        cbest = 2
                    if cbest >= 0:
                        if r < 5:
                            ip_count += 1
                        fpos[nfp] = (lo + cbest) + fr_hist[ii, lo + cbest]
                        nfp += 1
            ipmp = ip_count / 5.0
            # Least-squares slopes in closed form (same fit as np.polyfit(deg=1)).
            # loc is newest-first, so loc[3::-1] is oldest-to-newest of the last 4.
            slope4 = float(_X4[0]) * loc3
            slope4 = slope4 + float(_X4[1]) * loc2
            slope4 = slope4 + float(_X4[2]) * loc1
            slope4 = slope4 + float(_X4[3]) * loc0
            slope4 = slope4 / _D4
            slope8 = float(_X8[0]) * loc7
            slope8 = slope8 + float(_X8[1]) * loc6
            slope8 = slope8 + float(_X8[2]) * loc5
            slope8 = slope8 + float(_X8[3]) * loc4
            slope8 = slope8 + float(_X8[4]) * loc3
            slope8 = slope8 + float(_X8[5]) * loc2
            slope8 = slope8 + float(_X8[6]) * loc1
            slope8 = slope8 + float(_X8[7]) * loc0
            slope8 = slope8 / _D8
            fstd = _std_le7(fpos, nfp) if nfp > 1 else 1.0
            amstd = _std8(loc0, loc1, loc2, loc3, loc4, loc5, loc6, loc7)
            thr = P[k] - 6
            l = k
            while l > 1 and P[l - 1] > thr and k - l < 10:
                l -= 1
            r = k
            while r < nb - 2 and P[r + 1] > thr and r - k < 10:
                r += 1
            width = float(r - l + 1)
            f_hz = kf * self.fs / self.nfft
        return dict(k=k, f=f_hz, x=np.array([
            P[k] - meanP, pnpr, phpr, subhr, ipmp, slope4, slope8, fstd, amstd,
            min(self.run[k], HIST), self.birth_flux[k], width, np.log2(f_hz / 1000),
            P[k] - self.avg[k], flux, n_strong, P[k] - maxP,
        ]))
