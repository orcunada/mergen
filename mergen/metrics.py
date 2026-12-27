"""
Evaluation metrics, reported so that they cannot disagree with each other.

An F1 beside a confusion matrix implying a different F1, an EER in a table
beside a different EER in a figure, a specificity beside a different one: each
is the same failure, numbers for one experiment computed at different times by
different code.

The fix here is structural. ``evaluate`` takes labels and scores once and
derives *every* reported quantity from that single pass, including the point
estimate's confidence interval and the n it rests on. Report what it returns
verbatim; do not recompute a number by hand for a table.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Sequence

import numpy as np

Z_95 = 1.959963984540054  # two-sided normal quantile for 95%


# --------------------------------------------------------------------------
# interval estimation
# --------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    The interval is deliberately asymmetric about the point estimate, and
    that is what keeps it usable at the boundary: 942/942 returns
    (0.9959, 1.0000) instead of running above one, so the estimate sits at
    the top of its own interval rather than in the middle of it. Checked
    against hand-worked cases: 29/30 -> (0.8333, 0.9941), where the estimate
    96.7% is not the midpoint 91.4%, and 47/50 -> (0.8379, 0.9794).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes={successes} outside [0, {n}]")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_interval(
    values: Sequence[float],
    statistic=np.mean,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI, for statistics with no closed form (AUC, EER)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("empty sample")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    draws = np.sort([statistic(arr[i]) for i in idx])
    lo = float(np.quantile(draws, alpha / 2))
    hi = float(np.quantile(draws, 1 - alpha / 2))
    return lo, hi


# --------------------------------------------------------------------------
# score-based metrics
# --------------------------------------------------------------------------

def roc_curve(labels: np.ndarray, scores: np.ndarray):
    """Empirical ROC. Returns (fpr, tpr, thresholds), thresholds descending."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    y, s = labels[order], scores[order]

    distinct = np.flatnonzero(np.diff(s))
    cut = np.r_[distinct, y.size - 1]

    tps = np.cumsum(y)[cut]
    fps = 1 + cut - tps
    n_pos, n_neg = y.sum(), y.size - y.sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "ROC needs both classes present. A set containing only "
            "AI-generated audio has no negatives, so specificity and EER are "
            "undefined on it."
        )
    return (
        np.r_[0.0, fps / n_neg],
        np.r_[0.0, tps / n_pos],
        np.r_[np.inf, s[cut]],
    )


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC via the Mann-Whitney statistic, with mid-ranks for ties."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes present")

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1)
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(uniq.size)
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]

    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def equal_error_rate(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """EER and the threshold at which it is attained.

    Interpolates where FPR and FNR cross, so the value is not quantised to the
    sample grid. An EER of exactly 0.00 alongside an AUC of 0.50 is
    arithmetically impossible; if you see that pair, the two numbers came from
    different runs.
    """
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    sign = np.flatnonzero(np.diff(np.sign(diff)))
    if sign.size == 0:
        i = int(np.argmin(np.abs(diff)))
        return float((fpr[i] + fnr[i]) / 2), float(thr[i])
    i = int(sign[0])
    d0, d1 = diff[i], diff[i + 1]
    t = 0.0 if d1 == d0 else d0 / (d0 - d1)
    eer = float(fpr[i] + t * (fpr[i + 1] - fpr[i]))
    # thr[0] is +inf by construction (the "predict nothing" point); interpolating
    # against it would yield nan, so fall back to the finite endpoint.
    if np.isfinite(thr[i]) and np.isfinite(thr[i + 1]):
        thresh = float(thr[i] + t * (thr[i + 1] - thr[i]))
    else:
        thresh = float(thr[i + 1] if np.isfinite(thr[i + 1]) else thr[i])
    return eer, thresh


# --------------------------------------------------------------------------
# the single reporting object
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Report:
    """Every reported quantity for one evaluation, from one pass over the data."""

    n: int
    n_real: int
    n_fake: int
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float          # = TPR = sensitivity
    specificity: float     # = TNR
    f1: float
    fpr: float
    auc: float | None
    eer: float | None
    eer_threshold: float | None
    accuracy_ci: tuple[float, float]
    recall_ci: tuple[float, float]
    specificity_ci: tuple[float, float]

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json(self, path) -> None:
        import pathlib
        pathlib.Path(path).write_text(
            json.dumps(self.as_dict(), indent=2), encoding="utf-8"
        )

    def table_row(self, name: str) -> str:
        """One report-ready line, with n and CI attached to the estimate."""
        lo, hi = self.recall_ci
        return (
            f"{name}: TPR {self.recall:.1%} "
            f"(95% Wilson CI {lo:.1%}-{hi:.1%}, n={self.n_fake}); "
            f"specificity {self.specificity:.1%} "
            f"(CI {self.specificity_ci[0]:.1%}-{self.specificity_ci[1]:.1%}, "
            f"n={self.n_real})"
        )

    def __str__(self) -> str:
        auc = "n/a" if self.auc is None else f"{self.auc:.4f}"
        eer = "n/a" if self.eer is None else f"{self.eer:.4f}"
        return (
            f"n = {self.n}  (real {self.n_real}, fake {self.n_fake})\n"
            f"threshold          {self.threshold:.6g}\n"
            f"confusion          TP {self.tp}  FP {self.fp}  "
            f"TN {self.tn}  FN {self.fn}\n"
            f"accuracy           {self.accuracy:.4%}  "
            f"CI [{self.accuracy_ci[0]:.4%}, {self.accuracy_ci[1]:.4%}]\n"
            f"precision          {self.precision:.4%}\n"
            f"recall / TPR       {self.recall:.4%}  "
            f"CI [{self.recall_ci[0]:.4%}, {self.recall_ci[1]:.4%}]\n"
            f"specificity / TNR  {self.specificity:.4%}  "
            f"CI [{self.specificity_ci[0]:.4%}, {self.specificity_ci[1]:.4%}]\n"
            f"FPR                {self.fpr:.4%}\n"
            f"F1                 {self.f1:.4%}\n"
            f"AUC                {auc}\n"
            f"EER                {eer}"
        )


def evaluate(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> Report:
    """Derive every reported metric for one experiment from one pass.

    ``labels``: 1 = AI-generated, 0 = human.
    ``scores``: higher = more likely AI-generated.

    AUC and EER are returned as None when only one class is present, rather
    than being silently computed on an undefined quantity.
    """
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"labels {y.shape} and scores {s.shape} differ")
    if y.size == 0:
        raise ValueError("empty evaluation set")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")

    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))

    n_fake, n_real = tp + fn, tn + fp
    n = n_fake + n_real

    def ratio(num: int, den: int) -> float:
        return float(num / den) if den else float("nan")

    accuracy = ratio(tp + tn, n)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, n_fake)
    specificity = ratio(tn, n_real)
    f1 = (0.0 if not (precision > 0 and recall > 0)
          else 2 * precision * recall / (precision + recall))

    both = n_fake > 0 and n_real > 0
    auc = auc_score(y, s) if both else None
    if both:
        eer, eer_thr = equal_error_rate(y, s)
    else:
        eer = eer_thr = None

    nan_ci = (float("nan"), float("nan"))
    return Report(
        n=n, n_real=n_real, n_fake=n_fake, threshold=float(threshold),
        tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=accuracy, precision=precision, recall=recall,
        specificity=specificity, f1=f1, fpr=ratio(fp, n_real),
        auc=auc, eer=eer, eer_threshold=eer_thr,
        accuracy_ci=wilson_interval(tp + tn, n) if n else nan_ci,
        recall_ci=wilson_interval(tp, n_fake) if n_fake else nan_ci,
        specificity_ci=wilson_interval(tn, n_real) if n_real else nan_ci,
    )


def select_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    objective: str = "balanced_accuracy",
) -> float:
    """Choose an operating point. Call this on the DEV partition only.

    The failure this guards against is an operating point chosen on the samples
    later reported as held-out. Keeping selection in its own function, called
    with dev data, is what makes the separation legible in the code and
    therefore defensible in the paper.
    """
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0 or (1 - y).sum() == 0:
        raise ValueError("threshold selection needs both classes")

    best, best_t = -np.inf, float(np.median(s))
    for t in np.unique(s):
        r = evaluate(y, s, threshold=float(t))
        if objective == "balanced_accuracy":
            val = (r.recall + r.specificity) / 2
        elif objective == "f1":
            val = r.f1
        elif objective == "youden":
            val = r.recall + r.specificity - 1
        else:
            raise ValueError(f"unknown objective {objective!r}")
        if val > best:
            best, best_t = val, float(t)
    return best_t
