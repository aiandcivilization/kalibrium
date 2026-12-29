"""Shared optional Numba ``@njit`` kernels for ``kalibrium`` / ``kalibrium``.

Every kernel degrades cleanly to ``None`` when ``numba`` is not installed so
core dependencies remain lightweight (``numpy``, ``polars``, ``scipy`` only).
Callers check :func:`get_kernels` and fall back to pure NumPy transparently.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

METRIC_CODES: dict[str, int] = {
    "accuracy": 0,
    "precision_macro": 1,
    "recall_macro": 2,
    "f1_macro": 3,
    "f1_weighted": 4,
    "balanced_accuracy": 5,
    "cohen_kappa": 6,
}

_CACHE: dict[str, Any] | None = None
_CHECKED = False


def get_kernels() -> dict[str, Any] | None:
    """Return compiled Numba kernels dict, or ``None`` if Numba is unavailable."""
    global _CACHE, _CHECKED
    if _CHECKED:
        return _CACHE
    _CHECKED = True
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        _CACHE = None
        return None

    njit = numba.njit
    prange = numba.prange

    @njit(cache=True, fastmath=False)
    def pinball_loss_nb(truth: np.ndarray, pred: np.ndarray, quantile: float) -> float:
        n = truth.size
        if n == 0:
            return 0.0
        q_minus = quantile - 1.0
        total = 0.0
        for i in range(n):
            d = truth[i] - pred[i]
            a = quantile * d
            b = q_minus * d
            total += a if a >= b else b
        return total / n

    @njit(cache=True, fastmath=False)
    def winkler_score_nb(
        truth: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        alpha: float,
    ) -> float:
        n = truth.size
        if n == 0:
            return 0.0
        penalty = 2.0 / alpha
        total = 0.0
        for i in range(n):
            lo = lower[i]
            hi = upper[i]
            y = truth[i]
            s = hi - lo
            if y < lo:
                s += penalty * (lo - y)
            elif y > hi:
                s += penalty * (y - hi)
            total += s
        return total / n

    @njit(cache=True, fastmath=False)
    def _single_confusion_metric_nb(mat: np.ndarray, metric_code: int) -> float:
        k = mat.shape[0]
        total = 0.0
        tp_sum = 0.0
        row_sum = np.zeros(k, dtype=np.float64)
        col_sum = np.zeros(k, dtype=np.float64)
        for i in range(k):
            for j in range(k):
                v = mat[i, j]
                row_sum[i] += v
                col_sum[j] += v
                total += v
            tp_sum += mat[i, i]
        if total <= 0.0:
            return 0.0
        accuracy = tp_sum / total
        if metric_code == 0:
            return accuracy

        n_present = 0
        n_true = 0
        support = 0.0
        prec_sum = 0.0
        rec_sum = 0.0
        f1_sum = 0.0
        f1_wsum = 0.0
        rec_true_sum = 0.0
        expected = 0.0

        for i in range(k):
            r = row_sum[i]
            c = col_sum[i]
            tp = mat[i, i]
            if r > 0.0 or c > 0.0:
                n_present += 1
                support += r
                prec = tp / c if c > 0.0 else 0.0
                rec = tp / r if r > 0.0 else 0.0
                denom_f1 = r + c
                f1 = (2.0 * tp) / denom_f1 if denom_f1 > 0.0 else 0.0
                prec_sum += prec
                rec_sum += rec
                f1_sum += f1
                f1_wsum += f1 * r
            if r > 0.0:
                n_true += 1
                rec_true_sum += tp / r
            expected += r * c

        if metric_code == 1:
            return prec_sum / n_present if n_present > 0 else 0.0
        if metric_code == 2:
            return rec_sum / n_present if n_present > 0 else 0.0
        if metric_code == 3:
            return f1_sum / n_present if n_present > 0 else 0.0
        if metric_code == 4:
            return f1_wsum / support if support > 0.0 else 0.0
        if metric_code == 5:
            return rec_true_sum / n_true if n_true >= 2 else accuracy
        if n_present < 2:
            return 0.0
        exp_prob = expected / (total * total)
        return (accuracy - exp_prob) / (1.0 - exp_prob) if exp_prob < 1.0 else 0.0

    @njit(cache=True, parallel=True, fastmath=False)
    def confusion_metric_batch_nb(
        resamples: np.ndarray, metric_code: int
    ) -> np.ndarray:
        n_boot = resamples.shape[0]
        out = np.empty(n_boot, dtype=np.float64)
        for b in prange(n_boot):
            out[b] = _single_confusion_metric_nb(resamples[b], metric_code)
        return out

    @njit(cache=True, fastmath=False)
    def bin_stats_nb(
        scores: np.ndarray, correct: np.ndarray, edges: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_bins = edges.size - 1
        count = np.zeros(n_bins, dtype=np.float64)
        hits = np.zeros(n_bins, dtype=np.float64)
        mass = np.zeros(n_bins, dtype=np.float64)
        n = scores.size
        for i in range(n):
            s = scores[i]
            # Equivalent to np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
            lo = 0
            hi = edges.size
            while lo < hi:
                mid = (lo + hi) >> 1
                if edges[mid] <= s:
                    lo = mid + 1
                else:
                    hi = mid
            idx = lo - 1
            if idx < 0:
                idx = 0
            elif idx >= n_bins:
                idx = n_bins - 1
            count[idx] += 1.0
            hits[idx] += correct[i]
            mass[idx] += s
        accuracy = np.full(n_bins, np.nan, dtype=np.float64)
        confidence = np.full(n_bins, np.nan, dtype=np.float64)
        for b in range(n_bins):
            if count[b] > 0.0:
                accuracy[b] = hits[b] / count[b]
                confidence[b] = mass[b] / count[b]
        return count, accuracy, confidence

    @njit(cache=True, fastmath=False)
    def rolling_conformal_cqr_nb(
        y: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        day_mask: np.ndarray,
        window: int,
        alpha: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causal split-CQR adjustment using only strictly past ``window`` rows."""
        n = y.size
        out_lo = lo.copy()
        out_hi = hi.copy()
        for i in range(n):
            if not day_mask[i]:
                out_lo[i] = 0.0
                out_hi[i] = 0.0
                continue
            start = i - window
            if start < 0:
                start = 0
            # Collect past daytime conformity scores strictly before i.
            m = 0
            buf = np.empty(i - start, dtype=np.float64)
            for j in range(start, i):
                if day_mask[j]:
                    s_lo = lo[j] - y[j]
                    s_hi = y[j] - hi[j]
                    buf[m] = s_lo if s_lo >= s_hi else s_hi
                    m += 1
            if m < 5:
                continue
            scores = np.sort(buf[:m])
            q_rank = int(np.ceil((m + 1) * (1.0 - alpha))) - 1
            if q_rank < 0:
                q_rank = 0
            elif q_rank >= m:
                q_rank = m - 1
            pad = scores[q_rank]
            new_lo = lo[i] - pad
            new_hi = hi[i] + pad
            if new_lo < 0.0:
                new_lo = 0.0
            if new_hi < new_lo:
                new_hi = new_lo
            out_lo[i] = new_lo
            out_hi[i] = new_hi
        return out_lo, out_hi

    @njit(cache=True, fastmath=False)
    def rolling_conformal_cqr_asym_nb(
        y: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        active_mask: np.ndarray,
        window: int,
        alpha: float,
        has_clip_min: bool,
        clip_min: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Asymmetric causal rolling split-CQR using strictly past ``window`` rows.

        Fits separate lower (``lo - y``) and upper (``y - hi``) tail adjustments
        at level ``1 - alpha / 2`` so skewed distributions (e.g. balancing prices
        and signed energy activations) stay well calibrated on both tails.
        """
        n = y.size
        out_lo = lo.copy()
        out_hi = hi.copy()
        tail_level = 1.0 - alpha * 0.5
        for i in range(n):
            if not active_mask[i]:
                continue
            start = i - window
            if start < 0:
                start = 0
            span = i - start
            if span < 5:
                continue
            buf_lo = np.empty(span, dtype=np.float64)
            buf_hi = np.empty(span, dtype=np.float64)
            m = 0
            for j in range(start, i):
                if active_mask[j]:
                    buf_lo[m] = lo[j] - y[j]
                    buf_hi[m] = y[j] - hi[j]
                    m += 1
            if m < 5:
                continue
            s_lo = np.sort(buf_lo[:m])
            s_hi = np.sort(buf_hi[:m])
            q_rank = int(np.ceil((m + 1) * tail_level)) - 1
            if q_rank < 0:
                q_rank = 0
            elif q_rank >= m:
                q_rank = m - 1
            new_lo = lo[i] - s_lo[q_rank]
            new_hi = hi[i] + s_hi[q_rank]
            if has_clip_min and new_lo < clip_min:
                new_lo = clip_min
            if new_hi < new_lo:
                new_hi = new_lo
            out_lo[i] = new_lo
            out_hi[i] = new_hi
        return out_lo, out_hi

    _CACHE = {
        "pinball_loss_nb": pinball_loss_nb,
        "winkler_score_nb": winkler_score_nb,
        "confusion_metric_batch_nb": confusion_metric_batch_nb,
        "bin_stats_nb": bin_stats_nb,
        "rolling_conformal_cqr_nb": rolling_conformal_cqr_nb,
        "rolling_conformal_cqr_asym_nb": rolling_conformal_cqr_asym_nb,
    }
    return _CACHE


def numba_available() -> bool:
    """Return ``True`` when the shared Numba kernels compiled successfully."""
    return get_kernels() is not None
