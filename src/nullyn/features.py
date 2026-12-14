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

def _std(x):
    """np.std(x) for a short 1-D float array, without the ufunc-dispatch overhead.

    Same operations in the same order as NumPy's _var (sum/n, subtract,
    square, sum/n, sqrt), so the result is identical.
    """
    n = x.shape[0]
    d = x - x.sum() / n
    np.multiply(d, d, out=d)
    return math.sqrt(d.sum() / n)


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
        # Scratch for the peak interpolation, and for _features: the last 8 history rows of 3 bins, the peak positions and the 10 bins around a
        # candidate used for the peak-to-neighbour ratio.
        self._s1 = np.empty(self.nb)
        self._sb = np.empty(self.nb, dtype=bool)
        self._h8 = np.empty((8, 3))
        self._f8 = np.empty((8, 3))
        self._p8 = np.empty((8, 3), dtype=bool)
        self._fpos = np.empty(8)
        self._neigh = np.empty(10)
        self._cont_prev = np.empty(self.nb, dtype=bool)
        self._born = np.empty(self.nb, dtype=bool)
        self._cont = np.empty(self.nb, dtype=bool)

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
        d = self.fr_hist[i]
        d[:] = 0.0
        k = np.nonzero(is_pk)[0]
        if len(k):
            # Parabolic peak interpolation, d = 0.5 * (a - c) / (a - 2 * b + c)
            # where |den| > 1e-9 and 0 elsewhere, evaluated in place on short
            # scratch arrays (same operations, same order).
            m = len(k)
            a, b, c = P[k - 1], P[k], P[k + 1]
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
            del a, c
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
        pw = tmp[:hi - lo]
        np.divide(P[lo:hi], 10, out=pw)
        np.power(10, pw, out=pw)
        meanP = 10 * np.log10(np.mean(pw) + 1e-12)
        maxP = np.max(P[lo:hi])
        cands = []
        if len(k):
            order = k[np.argsort(b)[::-1]][:NCAND]
            n_strong = int(np.sum(b > meanP + 20))
            for kk in order:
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

    def _gather8(self, src, buf, newest, lo, hi):
        """Rows newest, newest-1, ... (8 of them, wrapping) of src[:, lo:hi]."""
        hi = min(hi, src.shape[1])
        out = buf[:, :hi - lo]
        n0 = min(newest + 1, 8)
        out[:n0] = src[newest::-1][:n0, lo:hi]
        if n0 < 8:
            out[n0:] = src[:HIST - (8 - n0) - 1:-1, lo:hi]
        return out

    def _features(self, k, P, dk, meanP, maxP, flux, n_strong):
        nb = self.nb

        def lv(j):
            j = int(round(j))
            if j < 1 or j >= nb - 1:
                return -120.0
            return max(P[j - 1], P[j], P[j + 1])

        # neighbours k-8..k-4 and k+4..k+8, gathered into a scratch buffer
        lo_n, hi_n = P[max(k - 8, 0):max(k - 3, 0)], P[k + 4:k + 9]
        n1 = lo_n.shape[0]
        neigh = self._neigh[:n1 + hi_n.shape[0]]
        neigh[:n1] = lo_n
        neigh[n1:] = hi_n
        np.divide(neigh, 10, out=neigh)
        np.power(10, neigh, out=neigh)
        pnpr = P[k] - 10 * np.log10(np.mean(neigh) + 1e-12)
        kf = k + dk
        phpr = P[k] - max(lv(2 * kf), lv(3 * kf), lv(4 * kf))
        subhr = P[k] - lv(0.5 * kf)
        # Last 8 frames (newest first) of the 3 bins around the candidate,
        # copied with two slices each (no fancy indexing, which allocates an
        # iterator buffer per call).
        lo, hi = max(k - 1, 0), k + 2
        newest = self.t % HIST
        loc_rows = self._gather8(self.hist, self._h8, newest, lo, hi)
        pk_rows = self._gather8(self.pk_hist, self._p8, newest, lo, hi)[:6]
        loc = loc_rows.max(axis=1)
        has_pk = pk_rows.any(axis=1)
        ipmp = np.count_nonzero(has_pk[:5]) / 5.0
        # Least-squares slopes in closed form (same fit as np.polyfit(deg=1)).
        slope4 = float(_X4 @ loc[3::-1]) / _D4
        slope8 = float(_X8 @ loc[::-1]) / _D8
        nfp = 0
        if has_pk.any():
            fr_rows = self._gather8(self.fr_hist, self._f8, newest, lo, hi)
            fpos = self._fpos
            for r in np.flatnonzero(has_pk).tolist():
                c = int(pk_rows[r].argmax())
                fpos[nfp] = (lo + c) + fr_rows[r, c]
                nfp += 1
        fpos = self._fpos[:nfp]
        fstd = _std(fpos) if nfp > 1 else 1.0
        amstd = _std(loc)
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
