"""
Baselines, so that ANFIS has to earn its place in the paper.

Whether the fuzzy layer earns its place is a measurement, not a preference. A
crisp threshold ensemble over the same 32 features is a real competitor, and
so is a logistic regression: if either matches ANFIS, the contribution is the
feature set rather than the neuro-fuzzy architecture, and the paper has to say
so.

Every model here takes the **same** feature matrix, the **same** splits and
the same ``metrics.evaluate``. The only thing that varies is the decision
function. That is what makes the comparison a comparison.

Four models, in increasing order of what they are allowed to do:

``MajorityBaseline``        predicts the training majority class. The floor.
                            A 96% accuracy means nothing until this is
                            printed next to it.
``ThresholdRuleEnsemble``   one threshold per feature, voted. This is an
                            honest reconstruction of the crisp specialist
                            rules a detector of this kind reduces to, and it
                            is fully interpretable without any fuzzy layer.
``LogisticBaseline``        linear, L2-regularised.
``GradientBoostingBaseline``  non-linear, non-parametric. The strong baseline.

``Standardiser`` exists so that scaling and PCA are fitted on the training
fold and nowhere else. Fitting them on all the data before splitting leaks the
test distribution into the fit, and it is a single line to get wrong.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Protocol, Sequence

import numpy as np

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import metrics  # noqa: E402


# ---------------------------------------------------------------------------
# preprocessing, fitted on the training fold only
# ---------------------------------------------------------------------------

class Standardiser:
    """Z-score, optionally followed by PCA. Fit once, on train.

    ``explained_variance_ratio_`` is recorded so that a claim about explained
    variance has a source. A sum of random-forest importances is not variance
    explained by anything, so a variance claim must come from here instead.
    """

    def __init__(self, *, n_components: int | None = None) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardiser":
        x = np.asarray(x, dtype=float)
        self.mean_ = x.mean(axis=0)
        self.scale_ = np.where(x.std(axis=0) < 1e-12, 1.0, x.std(axis=0))
        z = (x - self.mean_) / self.scale_
        if self.n_components:
            # SVD rather than an eigendecomposition of the covariance: same
            # result, better conditioned.
            _, s, vt = np.linalg.svd(z, full_matrices=False)
            var = s ** 2 / max(z.shape[0] - 1, 1)
            self.components_ = vt[:self.n_components]
            self.explained_variance_ratio_ = (var / var.sum())[:self.n_components]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Standardiser is not fitted")
        z = (np.asarray(x, dtype=float) - self.mean_) / self.scale_
        return z if self.components_ is None else z @ self.components_.T

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def variance_statement(self) -> str:
        """The sentence that may legitimately replace the 71.7% claim."""
        if self.explained_variance_ratio_ is None:
            return "No PCA was applied; no variance-explained figure applies."
        r = self.explained_variance_ratio_
        return (f"The first {r.size} principal components retain "
                f"{r.sum():.1%} of the standardised feature variance "
                f"(component-wise: "
                + ", ".join(f"{v:.1%}" for v in r[:5])
                + ("..." if r.size > 5 else "") + ").")


# ---------------------------------------------------------------------------
# a common interface
# ---------------------------------------------------------------------------

class Model(Protocol):
    name: str

    def fit(self, x: np.ndarray, y: Sequence[int], *,
            feature_names: Sequence[str] = ...) -> "Model": ...

    def decision_function(self, x: np.ndarray) -> np.ndarray: ...


class MajorityBaseline:
    """Constant prediction. Exists to be printed next to every other number.

    A corpus with 49,074 AI songs against 8,000 human tracks is 86% AI; a
    detector reporting 86% accuracy on it has learned nothing. A paper that
    does not state the class balance of its evaluation set leaves the reader
    unable to compute that floor, so it is printed here instead.
    """

    name = "majority"

    def __init__(self) -> None:
        self.rate_ = 0.5

    def fit(self, x, y, *, feature_names=()):
        self.rate_ = float(np.mean(np.asarray(y, dtype=float)))
        return self

    def decision_function(self, x):
        return np.full(np.asarray(x).shape[0], self.rate_)


@dataclasses.dataclass(frozen=True)
class _Stump:
    feature: int
    threshold: float
    direction: int          # +1: above threshold votes positive; -1: below
    balanced_accuracy: float
    name: str = ""
    positive_name: str = "label=1"

    def vote(self, x: np.ndarray) -> np.ndarray:
        col = x[:, self.feature]
        return ((col >= self.threshold) if self.direction > 0
                else (col < self.threshold)).astype(float)

    def __str__(self) -> str:
        op = ">=" if self.direction > 0 else "<"
        return (f"IF {self.name or f'f{self.feature}'} {op} "
                f"{self.threshold:+.4f} THEN {self.positive_name}   "
                f"(balanced accuracy {self.balanced_accuracy:.3f})")


class ThresholdRuleEnsemble:
    """One crisp threshold per feature, majority-voted.

    This is deliberately the simplest thing that resembles a hand-built
    threshold detector. Each candidate threshold is chosen on the training
    fold by balanced accuracy, the top ``n_rules`` features are kept, and the
    score is the fraction of rules voting "AI-generated".

    It has no fuzzy layer, no learned weights and no non-linearity beyond the
    thresholds themselves, and it prints its own rule base. If this is close
    to ANFIS, that is the finding.
    """

    name = "threshold-rules"

    def __init__(self, *, n_rules: int = 8, n_thresholds: int = 64,
                 positive_name: str = "label=1") -> None:
        self.n_rules = n_rules
        self.n_thresholds = n_thresholds
        # What class 1 is called in the printed rule base. Not cosmetic: the
        # positive class is "AI-generated" in the detection experiment but
        # "Udio" in the generator-attribution one, and a rule base that
        # mislabels its own consequent is worse than one with no text at all.
        self.positive_name = positive_name
        self.rules_: list[_Stump] = []

    def fit(self, x, y, *, feature_names=()):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y).astype(int)
        names = tuple(feature_names) or tuple(f"f{i}" for i in range(x.shape[1]))
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("threshold rules need both classes in training")

        best: list[_Stump] = []
        for j in range(x.shape[1]):
            col = x[:, j]
            qs = np.unique(np.quantile(
                col, np.linspace(0.02, 0.98, self.n_thresholds)
            ))
            top = None
            for t in qs:
                above = col >= t
                for direction in (1, -1):
                    pred = above if direction > 0 else ~above
                    tpr = float((pred & (y == 1)).sum()) / n_pos
                    tnr = float((~pred & (y == 0)).sum()) / n_neg
                    ba = (tpr + tnr) / 2
                    if top is None or ba > top.balanced_accuracy:
                        top = _Stump(j, float(t), direction, ba, names[j],
                                     self.positive_name)
            if top is not None:
                best.append(top)

        best.sort(key=lambda s: -s.balanced_accuracy)
        self.rules_ = best[:self.n_rules]
        return self

    def decision_function(self, x):
        if not self.rules_:
            raise RuntimeError("model is not fitted")
        x = np.asarray(x, dtype=float)
        return np.mean([r.vote(x) for r in self.rules_], axis=0)

    def rule_base(self) -> str:
        return "\n".join(f"  R{i}: {r}" for i, r in enumerate(self.rules_))


class LogisticBaseline:
    """L2-regularised logistic regression on the same 32 features."""

    name = "logistic"

    def __init__(self, *, c: float = 1.0, max_iter: int = 2000,
                 seed: int = 0) -> None:
        self.c = c
        self.max_iter = max_iter
        self.seed = seed
        self._model = None

    def fit(self, x, y, *, feature_names=()):
        from sklearn.linear_model import LogisticRegression
        self._names = tuple(feature_names)
        self._model = LogisticRegression(
            C=self.c, max_iter=self.max_iter, random_state=self.seed,
        ).fit(np.asarray(x, dtype=float), np.asarray(y).astype(int))
        return self

    def decision_function(self, x):
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict_proba(np.asarray(x, dtype=float))[:, 1]

    def coefficients(self) -> str:
        """Signed weights, largest first -- the linear model's own explanation."""
        if self._model is None:
            raise RuntimeError("model is not fitted")
        w = self._model.coef_[0]
        names = self._names or tuple(f"f{i}" for i in range(w.size))
        order = np.argsort(-np.abs(w))
        return "\n".join(f"  {names[j]:<24} {w[j]:+.4f}" for j in order)


class GradientBoostingBaseline:
    """Histogram gradient boosting. The baseline that is hard to beat."""

    name = "gradient-boosting"

    def __init__(self, *, max_iter: int = 300, learning_rate: float = 0.1,
                 max_depth: int | None = None, seed: int = 0) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed
        self._model = None

    def fit(self, x, y, *, feature_names=()):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self._model = HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=self.learning_rate,
            max_depth=self.max_depth, random_state=self.seed,
        ).fit(np.asarray(x, dtype=float), np.asarray(y).astype(int))
        return self

    def decision_function(self, x):
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict_proba(np.asarray(x, dtype=float))[:, 1]


# ---------------------------------------------------------------------------
# honest feature importance
# ---------------------------------------------------------------------------

def permutation_importance(
    model: Model, x: np.ndarray, y: Sequence[int],
    *, feature_names: Sequence[str] = (), n_repeats: int = 10, seed: int = 0,
) -> list[tuple[str, float, float]]:
    """Drop in AUC when one feature is shuffled. Run on DEV, not train.

    A sum of random-forest importances is sometimes reported as "variance
    explained". It is not: the two answer different questions and only one of
    them is usually the question asked. Permutation importance measures that
    one, namely how much worse the model gets without the feature.

    Returns (name, mean drop, std) sorted by mean drop, descending.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y).astype(int)
    names = tuple(feature_names) or tuple(f"f{i}" for i in range(x.shape[1]))
    rng = np.random.default_rng(seed)
    base = metrics.auc_score(y, model.decision_function(x))

    out = []
    for j in range(x.shape[1]):
        drops = []
        for _ in range(n_repeats):
            xp = x.copy()
            xp[:, j] = rng.permutation(xp[:, j])
            drops.append(base - metrics.auc_score(y, model.decision_function(xp)))
        out.append((names[j], float(np.mean(drops)), float(np.std(drops))))
    out.sort(key=lambda r: -r[1])
    return out


# ---------------------------------------------------------------------------
# the comparison
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Row:
    name: str
    threshold: float
    dev: metrics.Report
    test: metrics.Report
    fit_seconds: float
    predict_ms_per_sample: float


def compare(
    models: Sequence[Model],
    x_train: np.ndarray, y_train: Sequence[int],
    x_dev: np.ndarray, y_dev: Sequence[int],
    x_test: np.ndarray, y_test: Sequence[int],
    *,
    feature_names: Sequence[str] = (),
    objective: str = "balanced_accuracy",
) -> list[Row]:
    """Fit on train, pick the threshold on dev, report on test. Once.

    The discipline is the whole point. The failure it guards against is an
    operating point chosen on the samples later reported as held out. Here the
    only call that ever sees ``y_test`` is the final ``evaluate``, after the
    threshold is already fixed.
    """
    for part, yy in (("train", y_train), ("dev", y_dev), ("test", y_test)):
        arr = np.asarray(yy).astype(int)
        if arr.size == 0:
            raise ValueError(f"the {part} partition is empty")
        if arr.sum() == 0 or arr.sum() == arr.size:
            raise ValueError(
                f"the {part} partition contains one class only "
                f"({int(arr.sum())} fake / {int(arr.size - arr.sum())} real). "
                f"Specificity, AUC and EER are undefined on it and an "
                f"accuracy computed on it is just the base rate, which is "
                f"how a table comes to report an AUC of 0.50 beside an EER of "
                f"0.00. Fix the split, do not report the table."
            )

    rows: list[Row] = []
    for m in models:
        t0 = time.perf_counter()
        m.fit(x_train, y_train, feature_names=feature_names)
        fit_s = time.perf_counter() - t0

        s_dev = m.decision_function(x_dev)
        thr = metrics.select_threshold(y_dev, s_dev, objective=objective)

        t0 = time.perf_counter()
        s_test = m.decision_function(x_test)
        predict_ms = (time.perf_counter() - t0) * 1000.0 / max(len(s_test), 1)

        rows.append(Row(
            name=getattr(m, "name", type(m).__name__),
            threshold=thr,
            dev=metrics.evaluate(y_dev, s_dev, threshold=thr),
            test=metrics.evaluate(y_test, s_test, threshold=thr),
            fit_seconds=fit_s,
            predict_ms_per_sample=predict_ms,
        ))
    return rows


def comparison_table(rows: Sequence[Row]) -> str:
    """The ablation table, test partition only.

    Latency is reported per sample with the excerpt length stated elsewhere in
    the run log. Throughput is derived here from the measured latency rather
    than reported separately, because two figures for one quantity can
    disagree and a derived one cannot.
    """
    head = (f"{'model':<20} {'acc':>7} {'TPR':>7} {'TNR':>7} {'F1':>7} "
            f"{'AUC':>7} {'EER':>7} {'thr':>8} {'fit s':>8} {'ms/smp':>8} "
            f"{'smp/s':>9}")
    lines = [head, "-" * len(head)]
    for r in rows:
        t = r.test
        auc = "n/a" if t.auc is None else f"{t.auc:.4f}"
        eer = "n/a" if t.eer is None else f"{t.eer:.4f}"
        sps = ("n/a" if r.predict_ms_per_sample <= 0
               else f"{1000.0 / r.predict_ms_per_sample:,.0f}")
        lines.append(
            f"{r.name:<20} {t.accuracy:>6.2%} {t.recall:>6.2%} "
            f"{t.specificity:>6.2%} {t.f1:>6.2%} {auc:>7} {eer:>7} "
            f"{r.threshold:>8.4f} {r.fit_seconds:>8.2f} "
            f"{r.predict_ms_per_sample:>8.4f} {sps:>9}"
        )
    lines.append("")
    lines.append("n (test) = "
                 + ", ".join(f"{r.name}: {r.test.n} "
                             f"(real {r.test.n_real}, fake {r.test.n_fake})"
                             for r in rows[:1]))
    return "\n".join(lines)


def default_models(*, seed: int = 0) -> list[Model]:
    return [
        MajorityBaseline(),
        ThresholdRuleEnsemble(n_rules=8),
        LogisticBaseline(seed=seed),
        GradientBoostingBaseline(seed=seed),
    ]


__all__ = [
    "Standardiser", "Model", "MajorityBaseline", "ThresholdRuleEnsemble",
    "LogisticBaseline", "GradientBoostingBaseline", "permutation_importance",
    "compare", "comparison_table", "default_models", "Row",
]
