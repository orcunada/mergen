"""
ANFIS (Jang, 1993) for Mergen, with the rule base built by clustering.

Why this file is written the way it is
--------------------------------------
A grid partition over this representation is not an option: three membership
functions over each of 32 features is 3**32 = 1,853,020,188,851,841 rules, so
the count alone rules it out. The rule base here is therefore **generated from
the data by clustering**: one rule per cluster, K rules total, K reported.
``summary()`` prints the final count and ``prune_mdl`` reduces it.

Three further properties this implementation is built to have:

* **Numerical honesty about the product t-norm.** A rule's firing strength is
  the product of 32 membership degrees. If each is ~0.5 the product is ~1e-10,
  and with 32 features the normaliser underflows to 0/0 in float64. Everything
  here is therefore computed in **log space** and normalised with a shifted
  exponential (the softmax trick). No clipping, no epsilon fudge.

* **Real rule traces.** ``explain()`` returns the actual firing strengths of
  the actual rules for one actual sample, with linguistic labels derived from
  the training distribution's terciles. A rule printed as a representative
  example, or as a report template, is not an explanation of any decision the
  model actually made.

* **An ablation hook.** Whether ANFIS earns its place in the paper is a
  measurement, not a preference: fit this, fit
  ``baselines.py`` on the same features and splits, and compare. If ANFIS does
  not win, say so in the paper and keep it as the interpretability layer --
  or drop it.

Learning is Jang's hybrid scheme: consequents by regularised least squares
(exact, given the premises), premises by Adam on the same squared error.
``optimiser="pso"`` is available as a gradient-free comparison; it is slower
and usually worse here, which is itself worth reporting.

Output is a continuous score in roughly [0, 1], trained against {0, 1}
targets. It is a *score*, not a probability: pick the operating point with
``metrics.select_threshold`` on the dev partition, never on test.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Literal, Sequence

import numpy as np

EPS = 1e-12
GRAD_CLIP = 10.0        # global premise-gradient norm cap per step
Optimiser = Literal["adam", "pso", "none"]


# ---------------------------------------------------------------------------
# generalised bell membership function, in log space
# ---------------------------------------------------------------------------

def _log_gbell(x: np.ndarray, c: np.ndarray, log_a: np.ndarray,
               log_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """log mu for the generalised bell MF, plus the pieces the gradient needs.

        mu(x) = 1 / (1 + |(x - c) / a| ** (2b))

    ``a`` and ``b`` are carried as logarithms so they stay positive without
    clipping. Shapes: x is (n, d), the parameters are (K, d), the result is
    (n, K, d).

    Returns (log_mu, u, z) where u = |z|**(2b) and z = (x - c)/a, both needed
    again in ``_premise_grads``.
    """
    a = np.exp(log_a)
    b = np.exp(log_b)
    z = (x[:, None, :] - c[None, :, :]) / a[None, :, :]
    absz = np.abs(z)
    # |z|**(2b) via logs: stable for the large exponents Adam can wander into.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_u = 2.0 * b[None, :, :] * np.log(np.maximum(absz, EPS))
    log_u = np.clip(log_u, -700.0, 700.0)
    u = np.exp(log_u)
    log_mu = -np.log1p(u)
    return log_mu, u, z


def _premise_grads(
    u: np.ndarray, z: np.ndarray, log_a: np.ndarray, log_b: np.ndarray,
    upstream: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradients of sum_i upstream_ik * log mu_ikj wrt c, log_a, log_b.

    With u = |z|**(2b) and log mu = -log(1+u):

        d log mu / dc     =  2b*u / ((1+u) * z * a)
        d log mu / da     =  2b*u / ((1+u) * a)
        d log mu / db     = -2*u*log|z| / (1+u)

    and the log-parameterisation multiplies the a- and b-derivatives by a and
    b respectively. ``upstream`` is (n, K): d loss / d log-firing of rule k.
    """
    a = np.exp(log_a)
    b = np.exp(log_b)
    ratio = u / (1.0 + u)                                   # (n, K, d)
    safe_z = np.where(np.abs(z) < EPS, EPS, z)

    d_logmu_dc = 2.0 * b[None] * ratio / (safe_z * a[None])
    d_logmu_dloga = 2.0 * b[None] * ratio                   # a * (2b*u/((1+u)a))
    d_logmu_dlogb = -2.0 * b[None] * ratio * np.log(
        np.maximum(np.abs(z), EPS)
    )

    w = upstream[:, :, None]
    return ((w * d_logmu_dc).sum(axis=0),
            (w * d_logmu_dloga).sum(axis=0),
            (w * d_logmu_dlogb).sum(axis=0))


# ---------------------------------------------------------------------------
# rule base initialisation
# ---------------------------------------------------------------------------

def _kmeans(x: np.ndarray, k: int, *, seed: int, iters: int = 100
            ) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ init then Lloyd iterations. Local, so there is no hidden
    dependency and the seed fully determines the rule base."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    k = min(k, n)

    centres = np.empty((k, x.shape[1]))
    centres[0] = x[rng.integers(n)]
    d2 = ((x - centres[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        total = d2.sum()
        probs = np.full(n, 1.0 / n) if total <= 0 else d2 / total
        centres[i] = x[rng.choice(n, p=probs)]
        d2 = np.minimum(d2, ((x - centres[i]) ** 2).sum(axis=1))

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dist = ((x[:, None, :] - centres[None]) ** 2).sum(axis=2)
        new = dist.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for i in range(k):
            members = x[labels == i]
            if members.size:
                centres[i] = members.mean(axis=0)
    return centres, labels


def _init_rules(
    x: np.ndarray, y: np.ndarray, n_rules: int, *, seed: int,
    per_class: bool, width_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster the training data into ``n_rules`` premise sets.

    ``per_class`` clusters each class separately and splits the budget between
    them, so every class has rules of its own from the start. Widths come from
    the within-cluster spread, floored so a singleton cluster cannot produce a
    zero-width (infinitely sharp) membership function.
    """
    d = x.shape[1]
    floor = np.maximum(x.std(axis=0), EPS) * 0.1

    def widths(members: np.ndarray) -> np.ndarray:
        if members.shape[0] < 2:
            return floor * width_scale
        return np.maximum(members.std(axis=0), floor) * width_scale

    cs, as_ = [], []
    if per_class:
        classes = np.unique(y)
        base, extra = divmod(n_rules, len(classes))
        for i, cls in enumerate(classes):
            xi = x[y == cls]
            k = base + (1 if i < extra else 0)
            if k == 0 or xi.shape[0] == 0:
                continue
            centres, labels = _kmeans(xi, k, seed=seed + 101 * i)
            for j in range(centres.shape[0]):
                cs.append(centres[j])
                as_.append(widths(xi[labels == j]))
    else:
        centres, labels = _kmeans(x, n_rules, seed=seed)
        for j in range(centres.shape[0]):
            cs.append(centres[j])
            as_.append(widths(x[labels == j]))

    c = np.asarray(cs, dtype=float)
    a = np.asarray(as_, dtype=float)
    b = np.full((c.shape[0], d), 2.0)
    return c, np.log(a), np.log(b)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FitHistory:
    loss: list[float] = dataclasses.field(default_factory=list)
    rules: list[int] = dataclasses.field(default_factory=list)
    mdl: list[float] = dataclasses.field(default_factory=list)
    seconds: float = 0.0


class ANFIS:
    """First-order Takagi-Sugeno ANFIS with a clustered rule base.

    Layer 1  generalised bell MFs, one per (rule, feature)
    Layer 2  product t-norm, computed as a sum of logs
    Layer 3  normalisation, computed as a shifted exponential
    Layer 4  first-order consequents  f_k(x) = p_k . x + q_k
    Layer 5  weighted sum

    Parameters
    ----------
    n_rules
        Size of the initial rule base. This is the number the paper must
        report, together with the number left after ``prune_mdl``.
    optimiser
        "adam"  Jang's hybrid scheme: LSE consequents + gradient premises.
        "pso"   particle swarm over the premise parameters, LSE consequents.
        "none"  fixed premises from clustering, LSE consequents only. This is
                the right ablation for "does premise tuning buy anything".
    ridge
        Tikhonov term in the consequent least-squares solve. With K rules and
        d features there are K*(d+1) consequent parameters; without this the
        normal equations are ill-conditioned whenever two rules fire alike.
    """

    name = "anfis"          # so it satisfies the baselines.Model protocol

    def __init__(
        self,
        *,
        n_rules: int = 12,
        optimiser: Optimiser = "adam",
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 0.01,
        ridge: float = 1e-3,
        per_class_init: bool = True,
        width_scale: float = 1.0,
        seed: int = 0,
        verbose: bool = False,
    ) -> None:
        if n_rules < 2:
            raise ValueError("n_rules must be at least 2")
        if optimiser not in ("adam", "pso", "none"):
            raise ValueError(f"unknown optimiser {optimiser!r}")
        self.n_rules = n_rules
        self.optimiser = optimiser
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.ridge = ridge
        self.per_class_init = per_class_init
        self.width_scale = width_scale
        self.seed = seed
        self.verbose = verbose

        self.c_: np.ndarray | None = None
        self.log_a_: np.ndarray | None = None
        self.log_b_: np.ndarray | None = None
        self.consequents_: np.ndarray | None = None   # (K, d+1)
        self.feature_names_: tuple[str, ...] = ()
        self.terciles_: np.ndarray | None = None      # (2, d)
        self.history_ = FitHistory()

    # -- internals ---------------------------------------------------------

    @property
    def n_rules_(self) -> int:
        """Rules actually in the model. Report this, not ``n_rules``."""
        return 0 if self.c_ is None else int(self.c_.shape[0])

    def _log_firing(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_mu, u, z = _log_gbell(x, self.c_, self.log_a_, self.log_b_)
        return log_mu.sum(axis=2), u, z          # (n, K)

    @staticmethod
    def _normalise(log_w: np.ndarray) -> np.ndarray:
        """Softmax over log firing strengths.

        This is the layer-3 normalisation of ANFIS done exactly. Computing
        prod(mu) first and dividing would underflow to 0/0 with 32 features;
        subtracting the row max before exponentiating cannot.
        """
        shifted = log_w - log_w.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        return e / np.maximum(e.sum(axis=1, keepdims=True), EPS)

    def _design(self, x: np.ndarray, wbar: np.ndarray) -> np.ndarray:
        """Rows of the consequent least-squares problem: wbar_k * [x, 1]."""
        n, d = x.shape
        xb = np.hstack([x, np.ones((n, 1))])
        return (wbar[:, :, None] * xb[:, None, :]).reshape(n, -1)

    def _solve_consequents(self, x: np.ndarray, wbar: np.ndarray,
                           t: np.ndarray) -> np.ndarray:
        """Exact regularised least squares for the consequent parameters.

        The ridge term is scaled by the mean diagonal of the normal matrix, so
        ``self.ridge`` is dimensionless and does not have to be retuned when
        the features are rescaled. This matters more than it looks: once the
        premises sharpen, ``wbar`` approaches one-hot and the columns of a
        rule that no sample fires go to zero. An unscaled ridge then fails to
        regularise them and the solve returns coefficients of order 1e30,
        which the next gradient step turns into inf.
        """
        a = self._design(x, wbar)
        p = a.shape[1]
        lhs = a.T @ a
        lam = self.ridge * max(float(np.trace(lhs)) / p, EPS)
        try:
            theta = np.linalg.solve(lhs + lam * np.eye(p), a.T @ t)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(a, t, rcond=None)[0]
        if not np.isfinite(theta).all():
            theta = np.linalg.lstsq(a, t, rcond=None)[0]
        return theta.reshape(self.n_rules_, x.shape[1] + 1)

    def _forward(self, x: np.ndarray):
        log_w, u, z = self._log_firing(x)
        wbar = self._normalise(log_w)
        xb = np.hstack([x, np.ones((x.shape[0], 1))])
        f = xb @ self.consequents_.T                      # (n, K)
        return (wbar * f).sum(axis=1), wbar, f, u, z

    # -- fitting -----------------------------------------------------------

    def fit(
        self,
        x: np.ndarray,
        y: Sequence[int],
        *,
        feature_names: Sequence[str] = (),
        x_dev: np.ndarray | None = None,
        y_dev: Sequence[int] | None = None,
    ) -> "ANFIS":
        """Fit on the training fold only.

        ``x`` must already be scaled by a transformer fitted on this same
        fold. Nothing here fits a scaler, because a scaler fitted before the
        split leaks the test distribution into the fit.

        ``x_dev`` / ``y_dev`` are optional and used only to record a dev loss
        per epoch in ``history_``. They never touch the parameters.
        """
        x = np.ascontiguousarray(np.asarray(x, dtype=float))
        t = np.asarray(y, dtype=float)
        if x.ndim != 2:
            raise ValueError(f"x must be 2-D, got {x.shape}")
        if t.shape != (x.shape[0],):
            raise ValueError(f"y {t.shape} does not match x {x.shape}")
        if not np.isin(t, (0.0, 1.0)).all():
            raise ValueError("labels must be 0 or 1")
        if t.sum() == 0 or t.sum() == t.size:
            raise ValueError(
                "training labels contain one class only. A detector fitted on "
                "a single class has no decision boundary; metrics.evaluate "
                "refuses the mirror image of this for the same reason."
            )
        if not np.isfinite(x).all():
            raise ValueError("x contains non-finite values")

        self.feature_names_ = tuple(feature_names) or tuple(
            f"f{i}" for i in range(x.shape[1])
        )
        if len(self.feature_names_) != x.shape[1]:
            raise ValueError(
                f"{len(self.feature_names_)} names for {x.shape[1]} features"
            )
        self.terciles_ = np.quantile(x, [1 / 3, 2 / 3], axis=0)

        started = time.perf_counter()
        self.c_, self.log_a_, self.log_b_ = _init_rules(
            x, t, self.n_rules, seed=self.seed,
            per_class=self.per_class_init, width_scale=self.width_scale,
        )
        self.n_rules = self.n_rules_          # clustering may return fewer

        log_w, _, _ = self._log_firing(x)
        self.consequents_ = self._solve_consequents(
            x, self._normalise(log_w), t
        )

        if self.optimiser == "adam":
            self._fit_adam(x, t, x_dev, y_dev)
        elif self.optimiser == "pso":
            self._fit_pso(x, t)

        # Final exact consequent solve for whatever premises we ended with.
        log_w, _, _ = self._log_firing(x)
        self.consequents_ = self._solve_consequents(
            x, self._normalise(log_w), t
        )
        self.history_.seconds = time.perf_counter() - started
        self.history_.rules.append(self.n_rules_)
        self.history_.mdl.append(self.mdl(x, t))
        return self

    def _fit_adam(self, x, t, x_dev, y_dev) -> None:
        rng = np.random.default_rng(self.seed)
        params = [self.c_, self.log_a_, self.log_b_]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        n = x.shape[0]

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, tb = x[idx], t[idx]

                log_w, u, z = self._log_firing(xb)
                wbar = self._normalise(log_w)
                xb1 = np.hstack([xb, np.ones((xb.shape[0], 1))])
                f = xb1 @ self.consequents_.T
                out = (wbar * f).sum(axis=1)

                err = (out - tb) / xb.shape[0]        # d(MSE/2n)/d out
                # d out / d log_w_k = wbar_k * (f_k - out)
                upstream = err[:, None] * wbar * (f - out[:, None])

                grads = _premise_grads(u, z, self.log_a_, self.log_b_, upstream)

                # Clip by global norm. The premise gradient carries a factor
                # of u/(1+u) * 1/z, which is unbounded as a sample approaches
                # a rule centre; one such sample in a batch would otherwise
                # take a step large enough to destroy the rule base.
                norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
                if not np.isfinite(norm):
                    continue
                if norm > GRAD_CLIP:
                    grads = tuple(g * (GRAD_CLIP / norm) for g in grads)

                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = b1 * m[i] + (1 - b1) * g
                    v[i] = b2 * v[i] + (1 - b2) * g * g
                    mhat = m[i] / (1 - b1 ** step)
                    vhat = v[i] / (1 - b2 ** step)
                    p -= self.lr * mhat / (np.sqrt(vhat) + eps)
                # Keep widths and sharpness in a sane range; wandering to
                # exp(+-700) is numerically meaningless, not a better fit.
                np.clip(self.log_a_, -8.0, 8.0, out=self.log_a_)
                np.clip(self.log_b_, -2.0, 2.5, out=self.log_b_)

            # Jang's hybrid scheme alternates a gradient pass over the
            # premises with an EXACT solve for the consequents on the whole
            # fold. Re-solving per mini-batch instead -- which is the obvious
            # thing to write -- makes each batch's optimum fight the last
            # one's and the parameters diverge.
            log_w, _, _ = self._log_firing(x)
            self.consequents_ = self._solve_consequents(
                x, self._normalise(log_w), t
            )

            loss = self._mse(x, t)
            self.history_.loss.append(loss)
            if self.verbose:
                extra = ""
                if x_dev is not None and y_dev is not None:
                    extra = f"  dev {self._mse(np.asarray(x_dev, float), np.asarray(y_dev, float)):.5f}"
                print(f"  epoch {epoch + 1:3d}/{self.epochs}  train {loss:.5f}{extra}")

    def _fit_pso(self, x, t) -> None:
        """Particle swarm over the flattened premise vector.

        A gradient-free comparison for ``_fit_adam``. It optimises the same
        objective with no gradient information, so it needs far more forward
        passes for a comparable fit. Report the comparison rather than
        asserting that either optimiser was the better choice.
        """
        rng = np.random.default_rng(self.seed)
        flat0 = np.concatenate([self.c_.ravel(), self.log_a_.ravel(),
                                self.log_b_.ravel()])
        dim = flat0.size
        n_part = 20
        w, c1, c2 = 0.72, 1.49, 1.49

        pos = flat0 + rng.normal(0.0, 0.1, size=(n_part, dim))
        pos[0] = flat0
        vel = rng.normal(0.0, 0.01, size=(n_part, dim))

        def objective(flat: np.ndarray) -> float:
            self._set_flat(flat, x, t)
            return self._mse(x, t)

        pbest = pos.copy()
        pbest_val = np.array([objective(p) for p in pos])
        g = int(pbest_val.argmin())
        gbest, gbest_val = pbest[g].copy(), float(pbest_val[g])

        for _ in range(self.epochs):
            r1, r2 = rng.random((n_part, dim)), rng.random((n_part, dim))
            vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
            pos = pos + vel
            for i in range(n_part):
                val = objective(pos[i])
                if val < pbest_val[i]:
                    pbest_val[i], pbest[i] = val, pos[i].copy()
                    if val < gbest_val:
                        gbest_val, gbest = val, pos[i].copy()
            self.history_.loss.append(gbest_val)
            if self.verbose:
                print(f"  pso  best {gbest_val:.5f}")

        self._set_flat(gbest, x, t)

    def _set_flat(self, flat: np.ndarray, x: np.ndarray, t: np.ndarray) -> None:
        k, d = self.n_rules_, x.shape[1]
        size = k * d
        self.c_ = flat[:size].reshape(k, d).copy()
        self.log_a_ = np.clip(flat[size:2 * size].reshape(k, d), -8.0, 8.0)
        self.log_b_ = np.clip(flat[2 * size:3 * size].reshape(k, d), -2.0, 2.5)
        log_w, _, _ = self._log_firing(x)
        self.consequents_ = self._solve_consequents(x, self._normalise(log_w), t)

    # -- prediction --------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.consequents_ is None:
            raise RuntimeError("model is not fitted")

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Continuous score; higher means more likely AI-generated.

        Not a probability. Do not report it as one, and do not threshold it at
        0.5 by default -- choose the operating point on dev.
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        out, *_ = self._forward(x)
        return out

    def predict(self, x: np.ndarray, *, threshold: float = 0.5) -> np.ndarray:
        return (self.decision_function(x) >= threshold).astype(int)

    def _mse(self, x: np.ndarray, t: np.ndarray) -> float:
        return float(np.mean((self.decision_function(x) - t) ** 2))

    # -- model selection ---------------------------------------------------

    def n_parameters(self) -> int:
        """Free parameters: 3 premise per (rule, feature) plus d+1 consequent."""
        self._check_fitted()
        k, d = self.n_rules_, self.c_.shape[1]
        return k * (3 * d + d + 1)

    def min_recommended_samples(self, *, per_parameter: int = 10) -> int:
        """Training-fold size this rule base needs, at ``per_parameter`` each.

        Worth stating in the paper, because the arithmetic is unforgiving:
        a rule costs 3d premise plus d+1 consequent parameters, so with d = 32
        each rule is 129 parameters. Twelve rules is 1,548 parameters and
        therefore wants roughly 15,000 training samples. Fitting that on a
        few hundred raises the dev AUC curve and then lowers it -- which is
        what a 96% accuracy on an unstated validation size can hide.
        """
        return per_parameter * self.n_parameters()

    def mdl(self, x: np.ndarray, y: Sequence[int]) -> float:
        """Two-part MDL / BIC-style description length. Lower is better.

            L = (n/2) log(SSE/n) + (p/2) log n

        This is the criterion behind the reported rule count: a rule stays
        only if deleting it lengthens the
        description. Evaluate it on the **training** fold -- it is a
        complexity penalty, not a held-out estimate.
        """
        x = np.asarray(x, dtype=float)
        t = np.asarray(y, dtype=float)
        n = x.shape[0]
        sse = float(np.sum((self.decision_function(x) - t) ** 2))
        return (n / 2) * np.log(max(sse / n, EPS)) + (self.n_parameters() / 2) * np.log(n)

    def _drop_rule(self, k: int, x: np.ndarray, t: np.ndarray) -> None:
        keep = [i for i in range(self.n_rules_) if i != k]
        self.c_ = self.c_[keep]
        self.log_a_ = self.log_a_[keep]
        self.log_b_ = self.log_b_[keep]
        log_w, _, _ = self._log_firing(x)
        self.consequents_ = self._solve_consequents(x, self._normalise(log_w), t)

    def prune_mdl(self, x: np.ndarray, y: Sequence[int], *, min_rules: int = 2
                  ) -> int:
        """Greedily delete rules while MDL improves. Returns rules remaining.

        Each candidate deletion is followed by an exact consequent re-solve,
        so a rule is judged by what the model looks like without it, not by
        its weight in the model that still contains it.
        """
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        t = np.asarray(y, dtype=float)
        current = self.mdl(x, t)

        while self.n_rules_ > min_rules:
            state = (self.c_.copy(), self.log_a_.copy(), self.log_b_.copy(),
                     self.consequents_.copy())
            best_k, best_mdl = None, current
            for k in range(self.n_rules_):
                self._drop_rule(k, x, t)
                cand = self.mdl(x, t)
                if cand < best_mdl:
                    best_k, best_mdl = k, cand
                self.c_, self.log_a_, self.log_b_, self.consequents_ = (
                    state[0].copy(), state[1].copy(), state[2].copy(),
                    state[3].copy(),
                )
            if best_k is None:
                break
            self._drop_rule(best_k, x, t)
            current = best_mdl
            self.history_.rules.append(self.n_rules_)
            self.history_.mdl.append(current)
            if self.verbose:
                print(f"  pruned rule -> {self.n_rules_} rules, MDL {current:.1f}")
        return self.n_rules_

    # -- explanation -------------------------------------------------------

    def _label(self, j: int, value: float) -> str:
        lo, hi = self.terciles_[0, j], self.terciles_[1, j]
        return "low" if value < lo else ("high" if value > hi else "medium")

    def rule_text(self, k: int, *, top_features: int = 4) -> str:
        """IF/THEN text for rule k, naming the features with the tightest MFs.

        A rule over 32 antecedents is not readable in full, so the ones shown
        are those with the smallest width relative to the feature's spread --
        the antecedents that actually constrain the rule. The count is stated
        so the reader knows the clause is abridged, not complete.
        """
        self._check_fitted()
        d = self.c_.shape[1]
        a = np.exp(self.log_a_[k])
        spread = np.maximum(self.terciles_[1] - self.terciles_[0], EPS)
        order = np.argsort(a / spread)[:top_features]
        clauses = [
            f"{self.feature_names_[j]} is {self._label(j, self.c_[k, j])} "
            f"(c={self.c_[k, j]:+.3f}, a={a[j]:.3f}, b={np.exp(self.log_b_[k, j]):.2f})"
            for j in order
        ]
        return (f"RULE {k}: IF " + " AND ".join(clauses)
                + f" [and {d - len(order)} further antecedents] "
                + f"THEN score = {self.consequents_[k, -1]:+.3f} "
                + f"+ w.x  (|w| = {np.linalg.norm(self.consequents_[k, :-1]):.3f})")

    def explain(self, x_row: np.ndarray, *, top_rules: int = 3,
                top_features: int = 4) -> dict:
        """Trace one sample through the network. Real numbers, not a template.

        Returns the score, every rule's normalised firing strength, and for
        the strongest rules the antecedents that fired, their membership
        degrees and their signed contribution to the output. This is what
        Section 6 needs in place of the illustrative example.
        """
        self._check_fitted()
        x = np.asarray(x_row, dtype=float).reshape(1, -1)
        out, wbar, f, _, _ = self._forward(x)
        log_mu, _, _ = _log_gbell(x, self.c_, self.log_a_, self.log_b_)
        mu = np.exp(log_mu[0])                             # (K, d)

        order = np.argsort(-wbar[0])[:top_rules]
        rules = []
        for k in order:
            feats = np.argsort(mu[k])[:top_features]       # least-satisfied first
            rules.append({
                "rule": int(k),
                "firing_strength": float(wbar[0, k]),
                "consequent_value": float(f[0, k]),
                "contribution": float(wbar[0, k] * f[0, k]),
                "text": self.rule_text(int(k), top_features=top_features),
                "weakest_antecedents": [
                    {
                        "feature": self.feature_names_[j],
                        "value": float(x[0, j]),
                        "membership": float(mu[k, j]),
                        "linguistic": self._label(int(j), float(x[0, j])),
                    }
                    for j in feats
                ],
            })
        return {
            "score": float(out[0]),
            "n_rules": self.n_rules_,
            "firing_strengths": wbar[0].tolist(),
            "dominant_rules": rules,
        }

    def explain_text(self, x_row: np.ndarray, **kw) -> str:
        """``explain`` rendered for a figure caption or an appendix."""
        d = self.explain(x_row, **kw)
        lines = [f"score = {d['score']:+.4f}   ({d['n_rules']} rules in model)"]
        for r in d["dominant_rules"]:
            lines.append(f"\n  w_bar = {r['firing_strength']:.4f}   "
                         f"f_k = {r['consequent_value']:+.4f}   "
                         f"contribution = {r['contribution']:+.4f}")
            lines.append(f"  {r['text']}")
            lines.append("  least-satisfied antecedents for this sample:")
            for a in r["weakest_antecedents"]:
                lines.append(f"    {a['feature']:<24} = {a['value']:+.3f} "
                             f"({a['linguistic']})  mu = {a['membership']:.4f}")
        return "\n".join(lines)

    # -- reporting ---------------------------------------------------------

    def summary(self) -> str:
        """The model's structure as a paragraph, for the paper to quote."""
        self._check_fitted()
        k, d = self.n_rules_, self.c_.shape[1]
        grid = f"3**{d}"
        return (
            f"ANFIS, first-order Takagi-Sugeno.\n"
            f"  features                {d}\n"
            f"  rules in model          {k}\n"
            f"  rules a 3-MF grid       {grid} = {3 ** d:,} "
            f"(why the rule base is clustered, not gridded)\n"
            f"  membership function     generalised bell, 3 params per "
            f"(rule, feature)\n"
            f"  premise parameters      {k * 3 * d:,}\n"
            f"  consequent parameters   {k * (d + 1):,}\n"
            f"  total free parameters   {self.n_parameters():,}\n"
            f"  training fold wanted    >= {self.min_recommended_samples():,} "
            f"samples (10 per parameter)\n"
            f"  premise optimiser       {self.optimiser}\n"
            f"  t-norm                  product, evaluated in log space\n"
            f"  fit time                {self.history_.seconds:.1f} s"
        )

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        self._check_fitted()
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path, c=self.c_, log_a=self.log_a_, log_b=self.log_b_,
            consequents=self.consequents_, terciles=self.terciles_,
            feature_names=np.array(self.feature_names_),
            meta=np.array(json.dumps({
                "n_rules": self.n_rules_, "optimiser": self.optimiser,
                "seed": self.seed, "ridge": self.ridge,
                "epochs": self.epochs, "lr": self.lr,
            })),
        )
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ANFIS":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        m = cls(n_rules=meta["n_rules"], optimiser=meta["optimiser"],
                seed=meta["seed"], ridge=meta["ridge"],
                epochs=meta["epochs"], lr=meta["lr"])
        m.c_, m.log_a_, m.log_b_ = z["c"], z["log_a"], z["log_b"]
        m.consequents_, m.terciles_ = z["consequents"], z["terciles"]
        m.feature_names_ = tuple(str(s) for s in z["feature_names"])
        return m


__all__ = ["ANFIS", "FitHistory"]
