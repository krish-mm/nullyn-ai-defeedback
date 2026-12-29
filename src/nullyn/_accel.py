"""Optional numba accelerators for Levinson-Durbin, the notch cascade, SideChain, and ClosedLoopAFC.

Numba is an optional extra (``pip install nullyn[fast]``). When it is not
installed, every public function here is a thin wrapper around the same SciPy
routines the package used before this module existed. When it is installed,
the implementations are compiled with ``cache=True`` and without ``fastmath``,
and :func:`warmup` must be called once at construction so the first audio
callback does not pay JIT time.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import signal
from scipy.linalg import solve_toeplitz

HAS_NUMBA = False
_NUMBA = None

# Set NULLYN_NUMBA=0 to force the SciPy path even when numba is installed.
if os.environ.get("NULLYN_NUMBA", "1") not in ("0", "false", "False"):
    try:
        from numba import njit as _NUMBA
        HAS_NUMBA = True
    except ImportError:
        HAS_NUMBA = False
        _NUMBA = None


def levinson_scipy(r):
    """LPC coefficients a[1:] from autocorrelation ``r`` of length p+1."""
    r = np.asarray(r, dtype=float).reshape(-1)
    return solve_toeplitz(r[:-1], -r[1:])


def sosfilt_scipy(sos, x, zi):
    """DF2T biquad cascade; same contract as ``scipy.signal.sosfilt``."""
    return signal.sosfilt(sos, x, zi=zi)


if HAS_NUMBA:
    @_NUMBA(cache=True, fastmath=False)
    def _levinson_nb(r):
        p = r.shape[0] - 1
        a = np.zeros(p + 1)
        a[0] = 1.0
        e = r[0]
        tmp = np.zeros(p + 1)
        for i in range(1, p + 1):
            acc = r[i]
            for j in range(1, i):
                acc += a[j] * r[i - j]
            k = -acc / e
            tmp[:i + 1] = a[:i + 1]
            for j in range(1, i):
                a[j] = tmp[j] + k * tmp[i - j]
            a[i] = k
            e *= (1.0 - k * k)
        return a[1:]

    @_NUMBA(cache=True, fastmath=False)
    def _sosfilt_nb(sos, x, zi):
        y = x.copy()
        for s in range(sos.shape[0]):
            b0 = sos[s, 0]
            b1 = sos[s, 1]
            b2 = sos[s, 2]
            a0 = sos[s, 3]
            a1 = sos[s, 4]
            a2 = sos[s, 5]
            if a0 != 1.0:
                inv = 1.0 / a0
                b0 *= inv
                b1 *= inv
                b2 *= inv
                a1 *= inv
                a2 *= inv
            z0 = zi[s, 0]
            z1 = zi[s, 1]
            for n in range(y.shape[0]):
                xn = y[n]
                yn = b0 * xn + z0
                z0 = b1 * xn - a1 * yn + z1
                z1 = b2 * xn - a2 * yn
                y[n] = yn
            zi[s, 0] = z0
            zi[s, 1] = z1
        return y

    @_NUMBA(cache=True, fastmath=False)
    def _sosfilt_inplace_nb(sos, x, out, zi):
        """Same DF2T cascade as ``_sosfilt_nb``, writing into ``out`` and ``zi``.

        ``out`` may alias ``x``. Samples are copied first so a later section
        always reads the previous section's output, matching ``y = x.copy()``.
        """
        n_samp = x.shape[0]
        for n in range(n_samp):
            out[n] = x[n]
        for s in range(sos.shape[0]):
            b0 = sos[s, 0]
            b1 = sos[s, 1]
            b2 = sos[s, 2]
            a0 = sos[s, 3]
            a1 = sos[s, 4]
            a2 = sos[s, 5]
            if a0 != 1.0:
                inv = 1.0 / a0
                b0 *= inv
                b1 *= inv
                b2 *= inv
                a1 *= inv
                a2 *= inv
            z0 = zi[s, 0]
            z1 = zi[s, 1]
            for n in range(n_samp):
                xn = out[n]
                yn = b0 * xn + z0
                z0 = b1 * xn - a1 * yn + z1
                z1 = b2 * xn - a2 * yn
                out[n] = yn
            zi[s, 0] = z0
            zi[s, 1] = z1
        return out

    @_NUMBA(cache=True, fastmath=False)
    def _peaks_and_run_nb(P, lo, hi, nb, is_pk, fr, prev_pk, run, birth_flux,
                          flux, k_out, b_out, prev_run, bf):
        """Peak mask, parabolic offsets, packed peaks, and run / birth_flux.

        ``den = (a - 2.0 * b) + c`` and ``((a - c) * 0.5) / den`` when
        ``abs(den) > 1e-9``, else ``0.0``. Neighbour max / or wrap circularly
        at bins 0 and ``nb - 1``. ``prev_run`` and ``bf`` are scratch of
        length ``nb``. Returns the peak count ``m``; ``k_out[:m]`` and
        ``b_out[:m]`` hold bin indices (ascending) and ``P[k]``.
        """
        for i in range(nb):
            is_pk[i] = False
            fr[i] = 0.0
        m = 0
        for k in range(lo, hi + 1):
            if P[k] > P[k - 1] and P[k] >= P[k + 1]:
                is_pk[k] = True
                a = P[k - 1]
                b = P[k]
                c = P[k + 1]
                den = (a - 2.0 * b) + c
                if abs(den) > 1e-9:
                    fr[k] = ((a - c) * 0.5) / den
                else:
                    fr[k] = 0.0
                k_out[m] = k
                b_out[m] = b
                m += 1
        for i in range(nb):
            im1 = nb - 1 if i == 0 else i - 1
            ip1 = 0 if i == nb - 1 else i + 1
            rv = run[i]
            if run[im1] > rv:
                rv = run[im1]
            if run[ip1] > rv:
                rv = run[ip1]
            prev_run[i] = rv
            fv = birth_flux[i]
            if birth_flux[im1] > fv:
                fv = birth_flux[im1]
            if birth_flux[ip1] > fv:
                fv = birth_flux[ip1]
            bf[i] = fv
        for i in range(nb):
            im1 = nb - 1 if i == 0 else i - 1
            ip1 = 0 if i == nb - 1 else i + 1
            near = prev_pk[i] or prev_pk[im1] or prev_pk[ip1]
            if is_pk[i]:
                if near:
                    run[i] = prev_run[i] + 1
                else:
                    run[i] = 1
                # born when run == 1 (new peak, or a neighbour whose run was 0)
                if run[i] == 1:
                    birth_flux[i] = flux
                else:
                    birth_flux[i] = bf[i]
            else:
                run[i] = 0
                birth_flux[i] = 0.0
        return m

    @_NUMBA(cache=True, fastmath=False)
    def _topk_and_strong_nb(b, m, n_take, mean_p, idx_out, t_val, t_idx):
        """Count ``b[j] > mean_p + 20`` and the top ``n_take`` indices.

        Returns ``(n_strong, need_fallback)``. ``need_fallback`` is True on
        any NaN or any tie inside or at the boundary of the top
        ``n_take + 1`` window, so the caller can use
        ``np.argsort(b)[::-1][:n_take]``. ``t_val`` / ``t_idx`` are scratch
        of length at least ``min(m, n_take + 1)``.
        """
        n_strong = 0
        need_fallback = False
        thr = mean_p + 20.0
        for j in range(m):
            v = b[j]
            if v != v:
                need_fallback = True
            elif v > thr:
                n_strong += 1
        if n_take <= 0 or m <= 0:
            return n_strong, need_fallback
        k = n_take + 1 if m > n_take else m
        take = m if n_take > m else n_take
        filled = 0
        for i in range(m):
            v = b[i]
            if v != v:
                need_fallback = True
                continue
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
        if filled < k:
            need_fallback = True
        else:
            for t in range(k - 1):
                if not (t_val[t] > t_val[t + 1]):
                    need_fallback = True
                    break
        if not need_fallback:
            for t in range(take):
                idx_out[t] = t_idx[t]
        return n_strong, need_fallback

    @_NUMBA(cache=True, fastmath=False)
    def _lv_nb(P, j, nb):
        """Level at bin ``j``: max of 3 bins around ``rint(j)``, or -120."""
        jj = int(np.rint(j))
        if jj < 1 or jj >= nb - 1:
            return -120.0
        a = P[jj - 1]
        b = P[jj]
        c = P[jj + 1]
        m = a
        if b > m:
            m = b
        if c > m:
            m = c
        return m

    @_NUMBA(cache=True, fastmath=False)
    def _sum_le7_nb(x, n):
        s = x[0]
        for i in range(1, n):
            s += x[i]
        return s

    @_NUMBA(cache=True, fastmath=False)
    def _sum8_nb(x0, x1, x2, x3, x4, x5, x6, x7):
        return ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))

    @_NUMBA(cache=True, fastmath=False)
    def _std_le7_nb(x, n):
        mean = _sum_le7_nb(x, n) / n
        d0 = x[0] - mean
        ss = d0 * d0
        for i in range(1, n):
            d = x[i] - mean
            ss += d * d
        return np.sqrt(ss / n)

    @_NUMBA(cache=True, fastmath=False)
    def _std8_nb(x0, x1, x2, x3, x4, x5, x6, x7):
        mean = _sum8_nb(x0, x1, x2, x3, x4, x5, x6, x7) / 8.0
        d0 = x0 - mean
        d1 = x1 - mean
        d2 = x2 - mean
        d3 = x3 - mean
        d4 = x4 - mean
        d5 = x5 - mean
        d6 = x6 - mean
        d7 = x7 - mean
        ss = _sum8_nb(d0 * d0, d1 * d1, d2 * d2, d3 * d3,
                      d4 * d4, d5 * d5, d6 * d6, d7 * d7)
        return np.sqrt(ss / 8.0)

    @_NUMBA(cache=True, fastmath=False)
    def _extract_cand_core_nb(k, P, dk, nb, hist, pk_hist, fr_hist, t, hist_len,
                              fs, nfft, fpos, x4, d4, x8, d8):
        """Core candidate features: history scan, harmonics, slopes, std, width.

        ``_lv`` uses ``int(np.rint(...))`` (IEEE-754 round-half-to-even).
        ``slope4`` / ``slope8`` are left-to-right float64 sums matching
        ``features.py``. ``np.log10`` / ``np.log2`` stay with the caller.
        """
        kf = k + dk
        lv2 = _lv_nb(P, 2.0 * kf, nb)
        lv3 = _lv_nb(P, 3.0 * kf, nb)
        lv4 = _lv_nb(P, 4.0 * kf, nb)
        harm = lv2
        if lv3 > harm:
            harm = lv3
        if lv4 > harm:
            harm = lv4
        phpr = P[k] - harm
        subhr = P[k] - _lv_nb(P, 0.5 * kf, nb)
        lo = 0 if k < 1 else k - 1
        hi = k + 2
        if hi > nb:
            hi = nb
        ncols = hi - lo
        newest = t % hist_len
        nfp = 0
        ip_count = 0
        loc0 = 0.0
        loc1 = 0.0
        loc2 = 0.0
        loc3 = 0.0
        loc4 = 0.0
        loc5 = 0.0
        loc6 = 0.0
        loc7 = 0.0
        for r in range(8):
            ii = newest - r
            if ii < 0:
                ii += hist_len
            if ncols >= 3:
                v0 = hist[ii, lo]
                v1 = hist[ii, lo + 1]
                v2 = hist[ii, lo + 2]
                lvmax = v0 if v0 >= v1 else v1
                if v2 > lvmax:
                    lvmax = v2
            elif ncols == 2:
                v0 = hist[ii, lo]
                v1 = hist[ii, lo + 1]
                lvmax = v0 if v0 >= v1 else v1
            else:
                lvmax = hist[ii, lo]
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
                cbest = -1
                if ncols >= 1 and pk_hist[ii, lo]:
                    cbest = 0
                elif ncols >= 2 and pk_hist[ii, lo + 1]:
                    cbest = 1
                elif ncols >= 3 and pk_hist[ii, lo + 2]:
                    cbest = 2
                if cbest >= 0:
                    if r < 5:
                        ip_count += 1
                    fpos[nfp] = (lo + cbest) + fr_hist[ii, lo + cbest]
                    nfp += 1
        ipmp = ip_count / 5.0
        slope4 = x4[0] * loc3
        slope4 = slope4 + x4[1] * loc2
        slope4 = slope4 + x4[2] * loc1
        slope4 = slope4 + x4[3] * loc0
        slope4 = slope4 / d4
        slope8 = x8[0] * loc7
        slope8 = slope8 + x8[1] * loc6
        slope8 = slope8 + x8[2] * loc5
        slope8 = slope8 + x8[3] * loc4
        slope8 = slope8 + x8[4] * loc3
        slope8 = slope8 + x8[5] * loc2
        slope8 = slope8 + x8[6] * loc1
        slope8 = slope8 + x8[7] * loc0
        slope8 = slope8 / d8
        if nfp > 1:
            fstd = _std_le7_nb(fpos, nfp)
        else:
            fstd = 1.0
        amstd = _std8_nb(loc0, loc1, loc2, loc3, loc4, loc5, loc6, loc7)
        thr = P[k] - 6.0
        left = k
        while left > 1 and P[left - 1] > thr and k - left < 10:
            left -= 1
        right = k
        while right < nb - 2 and P[right + 1] > thr and right - k < 10:
            right += 1
        width = float(right - left + 1)
        f_hz = kf * fs / nfft
        return phpr, subhr, ipmp, slope4, slope8, fstd, amstd, width, f_hz

    @_NUMBA(cache=True, fastmath=False)
    def afc_conj_into(Xs, out):
        """Complex conjugate of 2-D complex128 ``Xs`` into ``out``."""
        P = Xs.shape[0]
        K = Xs.shape[1]
        for p in range(P):
            for k in range(K):
                out[p, k] = np.conjugate(Xs[p, k])
        return out

    @_NUMBA(cache=True, fastmath=False)
    def afc_col_sum_f64_into(Xp, out):
        """Sequential column sum of 2-D float64 ``Xp`` along axis 0 into ``out``.

        Matches ``np.sum(Xp, axis=0)`` for the AFC partition counts used here
        (axis-0 reductions of a C-contiguous ``(P, K)`` array). The caller
        keeps ``np.sum`` when ``P > 128``.
        """
        P = Xp.shape[0]
        K = Xp.shape[1]
        for k in range(K):
            s = 0.0
            for p in range(P):
                s += Xp[p, k]
            out[k] = s
        return out

    @_NUMBA(cache=True, fastmath=False)
    def afc_nrm_add_into(nrm, add_val):
        """In-place ``nrm[k] = (nrm[k] + add_val) + 1e-12``."""
        K = nrm.shape[0]
        for k in range(K):
            nrm[k] = (nrm[k] + add_val) + 1e-12
        return nrm

    @_NUMBA(cache=True, fastmath=False)
    def afc_adapt_update_into(W, R, mu):
        """Fused ``W += mu * R`` without writing the scaled ``R`` back."""
        P = W.shape[0]
        K = W.shape[1]
        for p in range(P):
            for k in range(K):
                # Complex ``W + R * mu`` matches ``R *= mu; W += R`` bit for
                # bit, including signed zeros. Reconstructing from real/imag
                # in Numba can drop a -0.0 imaginary part.
                W[p, k] = W[p, k] + R[p, k] * mu
        return W

    @_NUMBA(cache=True, fastmath=False)
    def afc_yhat_sum_into(prod, out):
        """Sequential column sum of 2-D complex128 ``prod`` along axis 0."""
        P = prod.shape[0]
        K = prod.shape[1]
        for k in range(K):
            sr = 0.0
            si = 0.0
            for p in range(P):
                z = prod[p, k]
                sr += z.real
                si += z.imag
            out[k] = sr + 1j * si
        return out

    @_NUMBA(cache=True, fastmath=False)
    def afc_autocorr_lags_into(w, rr, ordp1):
        """LPC autocorrelation lags 0..ordp1-1 of window ``w`` into ``rr``.

        Each lag is ``np.dot(w[:n - k], w[k:])``, the same products as the
        Python loop in ``ClosedLoopAFC._update_lpc``.
        """
        n = w.shape[0]
        for k in range(ordp1):
            rr[k] = np.dot(w[:n - k], w[k:])
        return rr

    @_NUMBA(cache=True, fastmath=False)
    def afc_ltp_best_lag(seg, c, corr_len, sq):
        """Fused LTP energy / score scan. Returns ``(best_j, best_sc, best_den)``.

        ``sq[0] = 0.0`` and ``sq[1:]`` is the cumulative sum of ``seg[i]*seg[i]``.
        Lag ``j`` uses the reversed window energy
        ``d = (sq[idx + corr_len] - sq[idx]) + 1e-12`` with
        ``idx = (m_den - 1) - j``. Score is ``(cj * cj) / d`` when ``cj > 0``,
        else ``0.0``. The first strict argmax is kept.

        ``best_j == -1`` when ``m == 0`` or any NaN appears in ``c`` / ``d`` /
        the score, so the caller can fall back to the NumPy path (``np.argmax``
        returns the first NaN).
        """
        nseg = seg.shape[0]
        sq[0] = 0.0
        acc = 0.0
        for i in range(nseg):
            v = seg[i]
            acc = acc + v * v
            sq[i + 1] = acc
        m_den = (nseg + 1) - corr_len
        nc = c.shape[0]
        m = nc if nc < m_den else m_den
        if m <= 0 or m_den <= 0:
            return -1, 0.0, 0.0
        best_j = 0
        best_sc = 0.0
        best_den = 0.0
        saw_nan = False
        for j in range(m):
            idx = (m_den - 1) - j
            d = (sq[idx + corr_len] - sq[idx]) + 1e-12
            cj = c[j]
            if cj != cj or d != d:
                saw_nan = True
            if cj > 0.0:
                sc = (cj * cj) / d
            else:
                sc = 0.0
            if sc != sc:
                saw_nan = True
            if j == 0:
                best_sc = sc
                best_den = d
            elif sc > best_sc:
                best_j = j
                best_sc = sc
                best_den = d
        if saw_nan:
            return -1, best_sc, best_den
        return best_j, best_sc, best_den
else:
    _levinson_nb = None
    _sosfilt_nb = None
    _sosfilt_inplace_nb = None
    _peaks_and_run_nb = None
    _topk_and_strong_nb = None
    _lv_nb = None
    _sum_le7_nb = None
    _sum8_nb = None
    _std_le7_nb = None
    _std8_nb = None
    _extract_cand_core_nb = None
    afc_conj_into = None
    afc_col_sum_f64_into = None
    afc_nrm_add_into = None
    afc_adapt_update_into = None
    afc_yhat_sum_into = None
    afc_autocorr_lags_into = None
    afc_ltp_best_lag = None


def levinson(r):
    """LPC coefficients a[1:] from autocorrelation ``r`` of length p+1."""
    r = np.ascontiguousarray(r, dtype=np.float64).reshape(-1)
    if HAS_NUMBA:
        return _levinson_nb(r)
    return levinson_scipy(r)


def sosfilt(sos, x, zi):
    """DF2T biquad cascade with state ``zi``, matching ``scipy.signal.sosfilt``."""
    if not HAS_NUMBA:
        return sosfilt_scipy(sos, x, zi)
    sos = np.ascontiguousarray(sos, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    z = np.array(zi, dtype=np.float64, copy=True, order="C")
    y = _sosfilt_nb(sos, x, z)
    return y, z


def _c_f64(a, ndim=None):
    """``a`` as C-contiguous float64, copying only when it is not already."""
    if isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous:
        if ndim is None or a.ndim == ndim:
            return a
    out = np.ascontiguousarray(a, dtype=np.float64)
    if ndim == 1:
        return out.reshape(-1)
    return out


def sosfilt_into(sos, x, out, zi):
    """DF2T cascade that writes samples into ``out`` and updates ``zi`` in place.

    Same values as :func:`sosfilt`. ``out`` may alias ``x``. When numba is
    available the compiled kernel runs on C-contiguous float64 buffers and
    skips copies for arrays that already satisfy that. The SciPy fallback
    writes the SciPy result into ``out`` and ``zi``.
    """
    sos_arr = np.asarray(sos)
    x_1d = np.asarray(x, dtype=np.float64).reshape(-1)
    out_arr = out if isinstance(out, np.ndarray) else np.asarray(out)
    out_1d = out_arr.reshape(-1)
    if x_1d.size == 0:
        return out
    if sos_arr.ndim == 2 and sos_arr.shape[0] == 0:
        np.copyto(out_1d, x_1d)
        return out
    if not HAS_NUMBA:
        y, z = sosfilt_scipy(sos, x, zi)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        np.copyto(out_1d, y)
        np.copyto(zi, z)
        return out
    sos_c = _c_f64(sos)
    x_c = _c_f64(x_1d, ndim=1)
    zi_c = zi
    zi_copy = False
    if not (isinstance(zi, np.ndarray) and zi.dtype == np.float64 and zi.flags.c_contiguous):
        zi_c = np.array(zi, dtype=np.float64, copy=True, order="C")
        zi_copy = True
    out_c = out_1d
    out_copy = False
    if not (out_1d.dtype == np.float64 and out_1d.flags.c_contiguous):
        out_c = np.empty(x_c.shape[0], dtype=np.float64)
        out_copy = True
    _sosfilt_inplace_nb(sos_c, x_c, out_c, zi_c)
    if out_copy:
        np.copyto(out_1d, out_c)
    if zi_copy:
        np.copyto(zi, zi_c)
    return out


def warmup():
    """Compile the numba kernels (if any) so the first callback is not a JIT."""
    if not HAS_NUMBA:
        return
    r = np.zeros(17, dtype=np.float64)
    r[0] = 1.0001
    r[1] = 0.5
    _levinson_nb(r)
    sos = np.zeros((4, 6), dtype=np.float64)
    sos[:, 0] = 1.0
    sos[:, 3] = 1.0
    x = np.zeros(192, dtype=np.float64)
    zi = np.zeros((4, 2), dtype=np.float64)
    _sosfilt_nb(sos, x, zi)
    out = np.zeros(192, dtype=np.float64)
    zi2 = np.zeros((4, 2), dtype=np.float64)
    _sosfilt_inplace_nb(sos, x, out, zi2)
    nb = 33
    hist_len = 64
    P = np.linspace(-80.0, -20.0, nb).astype(np.float64)
    P[10] = -10.0
    is_pk = np.zeros(nb, dtype=np.bool_)
    fr = np.zeros(nb, dtype=np.float64)
    prev_pk = np.zeros(nb, dtype=np.bool_)
    run = np.zeros(nb, dtype=int)
    birth_flux = np.zeros(nb, dtype=np.float64)
    k_out = np.empty(nb, dtype=np.intp)
    b_out = np.empty(nb, dtype=np.float64)
    prev_run = np.empty(nb, dtype=int)
    bf = np.empty(nb, dtype=np.float64)
    _peaks_and_run_nb(P, 2, 20, nb, is_pk, fr, prev_pk, run, birth_flux,
                      0.1, k_out, b_out, prev_run, bf)
    b = np.array([3.0, 1.0, 2.5, 0.5, 4.0, 2.0], dtype=np.float64)
    idx_out = np.empty(5, dtype=np.intp)
    t_val = np.empty(6, dtype=np.float64)
    t_idx = np.empty(6, dtype=np.intp)
    _topk_and_strong_nb(b, 6, 5, -40.0, idx_out, t_val, t_idx)
    hist = np.full((hist_len, nb), -120.0, dtype=np.float64)
    pk_hist = np.zeros((hist_len, nb), dtype=np.bool_)
    fr_hist = np.zeros((hist_len, nb), dtype=np.float64)
    hist[0] = P
    pk_hist[0, 10] = True
    fpos = np.empty(8, dtype=np.float64)
    x4 = np.arange(4, dtype=np.float64) - 1.5
    x8 = np.arange(8, dtype=np.float64) - 3.5
    d4 = float(x4 @ x4)
    d8 = float(x8 @ x8)
    _lv_nb(P, 10.0, nb)
    _extract_cand_core_nb(10, P, 0.0, nb, hist, pk_hist, fr_hist, 0, hist_len,
                          16000.0, 1024, fpos, x4, d4, x8, d8)
    Xs = np.zeros((4, 8), dtype=np.complex128)
    Xs[0, 0] = 1.0 + 2.0j
    cXs = np.empty_like(Xs)
    afc_conj_into(Xs, cXs)
    Xp = np.ones((4, 8), dtype=np.float64)
    nrm = np.empty(8, dtype=np.float64)
    afc_col_sum_f64_into(Xp, nrm)
    afc_nrm_add_into(nrm, 0.01)
    W = np.zeros((4, 8), dtype=np.complex128)
    R = np.ones((4, 8), dtype=np.complex128)
    afc_adapt_update_into(W, R, 0.02)
    prod = np.ones((4, 8), dtype=np.complex128)
    yacc = np.empty(8, dtype=np.complex128)
    afc_yhat_sum_into(prod, yacc)
    w1024 = np.linspace(-0.2, 0.3, 1024).astype(np.float64)
    w3072 = np.linspace(-0.15, 0.25, 3072).astype(np.float64)
    rr = np.empty(17, dtype=np.float64)
    afc_autocorr_lags_into(w1024, rr, 17)
    afc_autocorr_lags_into(w3072, rr, 17)
    seg = np.linspace(-0.2, 0.3, 24).astype(np.float64)
    corr_len = 8
    c = np.linspace(-0.1, 0.4, len(seg) - corr_len + 1).astype(np.float64)
    sq = np.zeros(len(seg) + 1, dtype=np.float64)
    afc_ltp_best_lag(seg, c, corr_len, sq)
    # _update_lpc passes c = correlation[::-1], a reversed (negative-stride)
    # view, which Numba compiles as a separate signature. Compile it here so
    # the first LPC/LTP update does not JIT inside the audio callback.
    afc_ltp_best_lag(seg, c[::-1], corr_len, sq)
