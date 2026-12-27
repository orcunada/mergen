"""
Self-checks for anfis.py and baselines.py.

Kept separate from test_mergen.py because these need scikit-learn while that
suite needs librosa; either can be run without installing the other's
dependency.

Three of the checks below exist because of failure modes specific to this
method rather than because of ordinary code hygiene:

* ``test_log_space_normalisation_survives_32_features`` -- the product of 32
  membership degrees underflows float64. Any implementation that forms the
  product before normalising returns 0/0 here, which is why everything in
  ``anfis.py`` is computed in log space.
* ``test_grid_partition_rule_count_is_impossible`` -- fixes the 3**32 figure
  in a test, so the number in the paper cannot drift from the number in the
  code.
* ``test_explanations_are_sample_specific_not_a_template`` -- two different
  samples must produce different traces. A rule trace that comes out the same
  whatever it is given is a report template rather than an explanation, and
  nothing in the output distinguishes the two unless it is asserted.

Known noise on this platform: NumPy 2.x built against Apple's Accelerate BLAS
emits "RuntimeWarning: divide by zero encountered in matmul" for ordinary
finite matrix products -- ``a @ a`` on random data at n >= 50 reproduces it
with no division anywhere in sight. It is a BLAS floating-point-flag artifact,
not a defect in this code, and it is deliberately NOT suppressed inside the
library, because silencing it would also silence real warnings.

Run:  python mergen/test_models.py
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import anfis, baselines, metrics  # noqa: E402


# --------------------------------------------------------------------------
# synthetic problems
# --------------------------------------------------------------------------

def _two_blobs(n=600, d=8, *, seed=0, sep=2.0):
    """Linearly separable-ish Gaussian blobs. Every model should do well."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = (np.arange(n) % 2).astype(int)
    x[y == 1, 0] += sep
    x[y == 1, 1] -= sep * 0.5
    return x, y


def _xor(n=800, d=6, *, seed=0):
    """Needs a non-linearity: no single threshold or linear weight solves it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)
    return x, y


def _split(x, y, *, frac=(0.6, 0.2), seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(x.shape[0])
    a = int(frac[0] * x.shape[0])
    b = a + int(frac[1] * x.shape[0])
    tr, dv, te = idx[:a], idx[a:b], idx[b:]
    return (x[tr], y[tr]), (x[dv], y[dv]), (x[te], y[te])


# --------------------------------------------------------------------------
# membership functions and the log-space t-norm
# --------------------------------------------------------------------------

def test_gbell_peaks_at_centre_and_is_symmetric():
    c = np.array([[0.0]])
    log_a = np.log(np.array([[1.0]]))
    log_b = np.log(np.array([[2.0]]))
    x = np.array([[0.0], [1.0], [-1.0], [5.0]])
    mu = np.exp(anfis._log_gbell(x, c, log_a, log_b)[0])[:, 0, 0]
    assert abs(mu[0] - 1.0) < 1e-12               # peak at c
    assert abs(mu[1] - 0.5) < 1e-12               # mu(c+a) = 1/2 exactly
    assert abs(mu[1] - mu[2]) < 1e-12             # symmetric
    # At x = c + 5a with b = 2 the generalised bell gives exactly 1/(1+5**4).
    assert abs(mu[3] - 1.0 / 626.0) < 1e-12       # decays, never hits zero
    assert mu[3] > 0.0


def test_log_firing_matches_direct_product_when_product_is_representable():
    """With few features the two agree; this pins the log path to the maths."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 4))
    c = rng.normal(size=(3, 4))
    log_a, log_b = np.zeros((3, 4)), np.log(np.full((3, 4), 2.0))
    log_mu, _, _ = anfis._log_gbell(x, c, log_a, log_b)
    direct = np.prod(np.exp(log_mu), axis=2)
    assert np.allclose(np.exp(log_mu.sum(axis=2)), direct, rtol=1e-10)


def test_log_space_normalisation_survives_32_features():
    """The product of 32 memberships underflows; the normalisation must not.

    This is the numerical failure mode a 32-feature product t-norm has, and
    the reason every firing strength in this module is a log.
    """
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 32)) * 5.0
    c = rng.normal(size=(10, 32)) * 5.0
    log_a = np.log(np.full((10, 32), 0.01))
    log_b = np.log(np.full((10, 32), 2.0))
    log_mu, _, _ = anfis._log_gbell(x, c, log_a, log_b)
    log_w = log_mu.sum(axis=2)

    # The naive route really does collapse: individual firing strengths go to
    # exactly zero in float64, and for some samples EVERY rule does, so the
    # normaliser is 0/0 and the layer has no output at all.
    naive = np.exp(log_w)
    assert (naive == 0.0).any(), "expected individual firing strengths to underflow"
    assert (naive.sum(axis=1) == 0.0).any(), "expected a 0/0 normaliser"
    assert log_w.min() < np.log(np.finfo(float).tiny)

    wbar = anfis.ANFIS._normalise(log_w)
    assert np.isfinite(wbar).all()
    assert np.allclose(wbar.sum(axis=1), 1.0, atol=1e-12)
    assert (wbar >= 0).all()


def test_premise_gradients_match_finite_differences():
    """Analytic premise gradients vs central differences, consequents fixed.

    This is the check that matters most in the file: a wrong sign or a missing
    chain-rule factor here still trains, just to a worse optimum, and nothing
    else would catch it.
    """
    rng = np.random.default_rng(7)
    n, d, k = 24, 5, 3
    x = rng.normal(size=(n, d))
    t = (np.arange(n) % 2).astype(float)

    m = anfis.ANFIS(n_rules=k, optimiser="none", seed=0)
    m.c_ = rng.normal(size=(k, d))
    m.log_a_ = rng.normal(scale=0.2, size=(k, d))
    m.log_b_ = np.log(np.full((k, d), 2.0)) + rng.normal(scale=0.1, size=(k, d))
    m.n_rules = k
    log_w, _, _ = m._log_firing(x)
    m.consequents_ = m._solve_consequents(x, m._normalise(log_w), t)
    fixed = m.consequents_.copy()

    def loss() -> float:
        out, *_ = m._forward(x)
        return float(np.sum((out - t) ** 2) / (2 * n))

    log_w, u, z = m._log_firing(x)
    wbar = m._normalise(log_w)
    xb = np.hstack([x, np.ones((n, 1))])
    f = xb @ fixed.T
    out = (wbar * f).sum(axis=1)
    err = (out - t) / n
    upstream = err[:, None] * wbar * (f - out[:, None])
    g_c, g_la, g_lb = anfis._premise_grads(u, z, m.log_a_, m.log_b_, upstream)

    h = 1e-6
    for arr, grad, label in ((m.c_, g_c, "c"), (m.log_a_, g_la, "log_a"),
                             (m.log_b_, g_lb, "log_b")):
        for (i, j) in ((0, 0), (1, 2), (2, 4), (0, 3)):
            orig = arr[i, j]
            arr[i, j] = orig + h
            m.consequents_ = fixed
            up = loss()
            arr[i, j] = orig - h
            m.consequents_ = fixed
            dn = loss()
            arr[i, j] = orig
            numeric = (up - dn) / (2 * h)
            scale = max(abs(numeric), abs(grad[i, j]), 1e-7)
            assert abs(numeric - grad[i, j]) / scale < 2e-4, (
                f"{label}[{i},{j}]: analytic {grad[i, j]:.8e} vs "
                f"numeric {numeric:.8e}"
            )


# --------------------------------------------------------------------------
# rule base
# --------------------------------------------------------------------------

def test_grid_partition_rule_count_is_impossible():
    """3 MFs over 32 features is 3**32 rules. Pinned so the paper cannot drift."""
    assert 3 ** 32 == 1_853_020_188_851_841
    x, y = _two_blobs(n=200, d=32)
    m = anfis.ANFIS(n_rules=10, optimiser="none", seed=0).fit(x, y)
    assert m.n_rules_ == 10
    assert m.n_rules_ < 3 ** 32 / 1e12
    assert "1,853,020,188,851,841" in m.summary()


def test_rule_count_is_reported_and_parameters_add_up():
    x, y = _two_blobs(n=200, d=8)
    m = anfis.ANFIS(n_rules=6, optimiser="none", seed=0).fit(x, y)
    k, d = m.n_rules_, 8
    assert m.n_parameters() == k * (3 * d + d + 1)
    assert f"rules in model          {k}" in m.summary()


def test_clustered_rules_respect_the_requested_budget_per_class():
    x, y = _two_blobs(n=300, d=6)
    m = anfis.ANFIS(n_rules=7, per_class_init=True, optimiser="none",
                    seed=0).fit(x, y)
    assert m.n_rules_ == 7      # 4 + 3 across the two classes


# --------------------------------------------------------------------------
# learning
# --------------------------------------------------------------------------

def test_consequent_solve_is_a_stationary_point():
    """The LSE solve must make the consequent gradient vanish (up to ridge)."""
    rng = np.random.default_rng(3)
    x, y = _two_blobs(n=300, d=6, seed=3)
    m = anfis.ANFIS(n_rules=5, optimiser="none", ridge=1e-9, seed=0).fit(x, y)
    log_w, _, _ = m._log_firing(x)
    wbar = m._normalise(log_w)
    a = m._design(x, wbar)
    resid = a @ m.consequents_.ravel() - y.astype(float)
    assert np.abs(a.T @ resid).max() < 1e-4 * max(1.0, np.abs(a).max())
    del rng


def test_anfis_learns_a_separable_problem_without_beating_a_linear_model():
    """On a linear problem ANFIS should come close to logistic, not beat it.

    Asserting that it wins here would be asserting something false. A fuzzy
    rule base buys local non-linear regions (see the XOR case below); on data
    a single hyperplane already separates, it can only pay for them. The
    paper's comparison table has to be allowed to say this.
    """
    x, y = _two_blobs(n=3000, d=8, seed=11)
    (xt, yt), (xd, yd), (xe, ye) = _split(x, y, seed=11)
    sc = baselines.Standardiser().fit(xt)
    xt_s, xe_s = sc.transform(xt), sc.transform(xe)

    fuz = anfis.ANFIS(n_rules=6, epochs=15, seed=0).fit(xt_s, yt)
    lin = baselines.LogisticBaseline().fit(xt_s, yt)
    auc_fuz = metrics.auc_score(ye, fuz.decision_function(xe_s))
    auc_lin = metrics.auc_score(ye, lin.decision_function(xe_s))
    assert auc_fuz > 0.90, f"AUC {auc_fuz:.4f}"
    assert auc_fuz <= auc_lin + 0.02
    assert auc_lin - auc_fuz < 0.05, f"lin {auc_lin:.4f} vs fuz {auc_fuz:.4f}"
    del xd, yd


def test_parameter_count_sets_a_floor_on_the_training_fold():
    """A rule costs 4d+1 parameters. With 32 features that is 129 per rule.

    Deterministic arithmetic rather than an empirical overfitting check, so
    the number the paper quotes is the number the code enforces.
    """
    x, y = _two_blobs(n=400, d=32, seed=0)
    m = anfis.ANFIS(n_rules=12, optimiser="none", seed=0).fit(x, y)
    assert m.n_parameters() == 12 * (4 * 32 + 1) == 1548
    assert m.min_recommended_samples() == 15_480
    assert m.min_recommended_samples() > x.shape[0] * 30   # this fold is far too small
    assert "15,480" in m.summary()


def test_anfis_beats_a_linear_model_on_xor():
    """The one thing a fuzzy rule base should buy: local, non-linear regions."""
    x, y = _xor(n=900, d=6, seed=5)
    (xt, yt), (xd, yd), (xe, ye) = _split(x, y, seed=5)
    sc = baselines.Standardiser().fit(xt)
    xt_s, xe_s = sc.transform(xt), sc.transform(xe)

    lin = baselines.LogisticBaseline().fit(xt_s, yt)
    fuz = anfis.ANFIS(n_rules=8, epochs=25, seed=0).fit(xt_s, yt)
    auc_lin = metrics.auc_score(ye, lin.decision_function(xe_s))
    auc_fuz = metrics.auc_score(ye, fuz.decision_function(xe_s))
    assert auc_lin < 0.65, f"logistic should fail XOR, got {auc_lin:.3f}"
    assert auc_fuz > auc_lin + 0.15, f"anfis {auc_fuz:.3f} vs lin {auc_lin:.3f}"
    del xd, yd


def test_training_loss_decreases():
    x, y = _two_blobs(n=400, d=6, seed=2)
    m = anfis.ANFIS(n_rules=6, epochs=12, seed=0).fit(x, y)
    assert len(m.history_.loss) == 12
    assert m.history_.loss[-1] < m.history_.loss[0]
    assert all(np.isfinite(m.history_.loss))


def test_pso_runs_and_produces_a_finite_model():
    """PSO is in the paper, so it must at least work. It is not the default."""
    x, y = _two_blobs(n=200, d=5, seed=4)
    m = anfis.ANFIS(n_rules=4, optimiser="pso", epochs=4, seed=0).fit(x, y)
    s = m.decision_function(x)
    assert np.isfinite(s).all()
    assert len(m.history_.loss) == 4


def test_single_class_training_is_refused():
    x = np.random.default_rng(0).normal(size=(50, 4))
    for bad in (np.zeros(50, int), np.ones(50, int)):
        try:
            anfis.ANFIS(n_rules=4, optimiser="none").fit(x, bad)
        except Exception:
            pass
        else:
            raise AssertionError("single-class fit should not silently succeed")


# --------------------------------------------------------------------------
# MDL pruning
# --------------------------------------------------------------------------

def test_prune_mdl_reduces_rules_without_worsening_description_length():
    x, y = _two_blobs(n=500, d=6, seed=8)
    m = anfis.ANFIS(n_rules=12, epochs=8, seed=0).fit(x, y)
    before_rules, before_mdl = m.n_rules_, m.mdl(x, y)
    after_rules = m.prune_mdl(x, y)
    assert after_rules <= before_rules
    assert m.mdl(x, y) <= before_mdl + 1e-6
    assert m.n_rules_ == after_rules
    assert f"rules in model          {after_rules}" in m.summary()


def test_pruning_keeps_the_model_usable():
    x, y = _two_blobs(n=500, d=6, seed=9)
    m = anfis.ANFIS(n_rules=10, epochs=8, seed=0).fit(x, y)
    m.prune_mdl(x, y)
    s = m.decision_function(x)
    assert s.shape == (x.shape[0],) and np.isfinite(s).all()
    assert metrics.auc_score(y, s) > 0.9


# --------------------------------------------------------------------------
# explanation
# --------------------------------------------------------------------------

def test_explanation_firing_strengths_are_a_real_distribution():
    x, y = _two_blobs(n=300, d=10, seed=6)
    m = anfis.ANFIS(n_rules=6, epochs=8, seed=0).fit(
        x, y, feature_names=[f"feat_{i}" for i in range(10)]
    )
    d = m.explain(x[0])
    assert len(d["firing_strengths"]) == m.n_rules_
    assert abs(sum(d["firing_strengths"]) - 1.0) < 1e-9
    assert all(v >= 0 for v in d["firing_strengths"])
    assert d["n_rules"] == m.n_rules_
    contribs = [r["contribution"] for r in d["dominant_rules"]]
    assert all(np.isfinite(contribs))


def test_explanations_are_sample_specific_not_a_template():
    """Two samples from opposite classes must trace differently.

    An explanation layer that emits one trace whatever it is handed is a
    report template wearing an explanation's clothes. This asserts that the
    traces here depend on the sample that produced them.
    """
    x, y = _two_blobs(n=400, d=10, seed=12)
    names = [f"feat_{i}" for i in range(10)]
    m = anfis.ANFIS(n_rules=8, epochs=10, seed=0).fit(x, y, feature_names=names)
    a = m.explain(x[np.flatnonzero(y == 0)[0]])
    b = m.explain(x[np.flatnonzero(y == 1)[0]])
    assert a["score"] != b["score"]
    assert a["firing_strengths"] != b["firing_strengths"]
    assert (a["dominant_rules"][0]["rule"] != b["dominant_rules"][0]["rule"]
            or a["dominant_rules"][0]["firing_strength"]
            != b["dominant_rules"][0]["firing_strength"])
    txt = m.explain_text(x[0])
    assert "score =" in txt and "w_bar =" in txt
    assert any(n in txt for n in names)


def test_rule_text_names_real_features_and_states_it_is_abridged():
    x, y = _two_blobs(n=200, d=12, seed=13)
    # Zero-padded so no name is a substring of another; "feat_1" inside
    # "feat_10" would make the count below meaningless.
    names = [f"feat_{i:02d}" for i in range(12)]
    m = anfis.ANFIS(n_rules=4, optimiser="none", seed=0).fit(
        x, y, feature_names=names
    )
    t = m.rule_text(0, top_features=3)
    assert t.startswith("RULE 0: IF")
    assert "and 9 further antecedents" in t    # abridgement is disclosed
    assert sum(n in t for n in names) == 3
    assert t.count(" AND ") == 2
    assert any(f" is {lab}" in t for lab in ("low", "medium", "high"))


def test_feature_name_count_is_validated():
    x, y = _two_blobs(n=100, d=5, seed=0)
    try:
        anfis.ANFIS(n_rules=3, optimiser="none").fit(x, y, feature_names=["a", "b"])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched feature_names should raise")


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------

def test_save_load_roundtrip_is_exact():
    x, y = _two_blobs(n=300, d=7, seed=14)
    names = [f"feat_{i}" for i in range(7)]
    m = anfis.ANFIS(n_rules=5, epochs=6, seed=0).fit(x, y, feature_names=names)
    with tempfile.TemporaryDirectory() as dd:
        p = m.save(pathlib.Path(dd) / "m.npz")
        back = anfis.ANFIS.load(p)
    assert np.allclose(m.decision_function(x), back.decision_function(x))
    assert back.feature_names_ == tuple(names)
    assert back.n_rules_ == m.n_rules_


def test_seed_determines_the_model():
    x, y = _two_blobs(n=300, d=6, seed=15)
    a = anfis.ANFIS(n_rules=6, epochs=6, seed=42).fit(x, y)
    b = anfis.ANFIS(n_rules=6, epochs=6, seed=42).fit(x, y)
    c = anfis.ANFIS(n_rules=6, epochs=6, seed=43).fit(x, y)
    assert np.allclose(a.decision_function(x), b.decision_function(x))
    assert not np.allclose(a.decision_function(x), c.decision_function(x))


# --------------------------------------------------------------------------
# preprocessing: scaler statistics must not cross the split
# --------------------------------------------------------------------------

def test_standardiser_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    xt = rng.normal(loc=0.0, scale=1.0, size=(200, 4))
    xd = rng.normal(loc=50.0, scale=9.0, size=(200, 4))   # wildly different
    sc = baselines.Standardiser().fit(xt)
    zt = sc.transform(xt)
    assert abs(zt.mean()) < 0.05 and abs(zt.std() - 1.0) < 0.1
    zd = sc.transform(xd)
    # If dev statistics had leaked in, zd would also be centred. It must not be.
    assert zd.mean() > 10.0


def test_pca_variance_is_a_real_variance_figure():
    """Explained variance has to come from the decomposition, not elsewhere.

    A sum of feature importances is not variance explained by anything, and
    the two are easy to confuse because both are percentages that add up.
    This pins the figure to what the PCA actually decomposes.
    """
    rng = np.random.default_rng(0)
    base = rng.normal(size=(400, 2))
    x = np.hstack([base, base @ rng.normal(size=(2, 6))])   # rank 2
    sc = baselines.Standardiser(n_components=2).fit(x)
    assert sc.explained_variance_ratio_.sum() > 0.99
    assert "variance" in sc.variance_statement()
    assert baselines.Standardiser().fit(x).variance_statement().startswith(
        "No PCA"
    )


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

def test_majority_baseline_is_at_chance():
    x, y = _two_blobs(n=200, d=4, seed=0)
    m = baselines.MajorityBaseline().fit(x, y)
    assert abs(metrics.auc_score(y, m.decision_function(x)) - 0.5) < 1e-9


def test_threshold_rules_recover_a_planted_rule():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 6))
    y = (x[:, 3] > 1.0).astype(int)
    m = baselines.ThresholdRuleEnsemble(n_rules=1).fit(
        x, y, feature_names=[f"feat_{i}" for i in range(6)]
    )
    assert m.rules_[0].feature == 3
    assert m.rules_[0].direction == 1
    assert abs(m.rules_[0].threshold - 1.0) < 0.3
    assert "feat_3" in m.rule_base()


def test_threshold_rules_need_both_classes():
    x = np.random.default_rng(0).normal(size=(50, 4))
    try:
        baselines.ThresholdRuleEnsemble().fit(x, np.zeros(50, int))
    except ValueError:
        pass
    else:
        raise AssertionError("single-class fit should raise")


def test_logistic_reports_its_own_coefficients():
    x, y = _two_blobs(n=400, d=5, seed=0)
    names = [f"feat_{i}" for i in range(5)]
    m = baselines.LogisticBaseline().fit(x, y, feature_names=names)
    txt = m.coefficients()
    assert txt.splitlines()[0].split()[0] in ("feat_0", "feat_1")  # the real signal
    assert len(txt.splitlines()) == 5


def test_permutation_importance_finds_the_informative_feature():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 5))
    y = (x[:, 2] + 0.2 * rng.normal(size=500) > 0).astype(int)
    names = [f"feat_{i}" for i in range(5)]
    m = baselines.LogisticBaseline().fit(x, y, feature_names=names)
    imp = baselines.permutation_importance(
        m, x, y, feature_names=names, n_repeats=5
    )
    assert imp[0][0] == "feat_2"
    assert imp[0][1] > 0.1
    assert len(imp) == 5


# --------------------------------------------------------------------------
# the comparison harness
# --------------------------------------------------------------------------

def test_compare_picks_the_threshold_on_dev_not_test():
    x, y = _two_blobs(n=600, d=6, seed=20)
    (xt, yt), (xd, yd), (xe, ye) = _split(x, y, seed=20)
    sc = baselines.Standardiser().fit(xt)
    model = baselines.LogisticBaseline()
    rows = baselines.compare(
        [model], sc.transform(xt), yt, sc.transform(xd), yd,
        sc.transform(xe), ye,
    )
    r = rows[0]
    expected = metrics.select_threshold(
        yd, model.decision_function(sc.transform(xd))
    )
    assert r.threshold == expected
    assert r.dev.threshold == r.test.threshold == expected
    assert r.test.n == len(ye)


def test_comparison_table_throughput_is_consistent_with_latency():
    """Latency and throughput are two views of one measurement.

    Deriving one from the other in the table is what stops them from
    disagreeing.
    """
    x, y = _two_blobs(n=400, d=5, seed=21)
    (xt, yt), (xd, yd), (xe, ye) = _split(x, y, seed=21)
    rows = baselines.compare([baselines.LogisticBaseline()],
                             xt, yt, xd, yd, xe, ye)
    table = baselines.comparison_table(rows)
    assert "ms/smp" in table and "smp/s" in table
    r = rows[0]
    printed = int(table.splitlines()[2].split()[-1].replace(",", ""))
    assert abs(printed - 1000.0 / r.predict_ms_per_sample) <= 1
    assert abs(1000.0 / 0.08 - 12_500) < 1e-9       # the paper's own arithmetic


def test_anfis_satisfies_the_model_protocol_used_by_compare():
    x, y = _two_blobs(n=400, d=6, seed=22)
    (xt, yt), (xd, yd), (xe, ye) = _split(x, y, seed=22)
    sc = baselines.Standardiser().fit(xt)
    models = [*baselines.default_models(seed=0),
              anfis.ANFIS(n_rules=6, epochs=6, seed=0)]
    rows = baselines.compare(
        models, sc.transform(xt), yt, sc.transform(xd), yd,
        sc.transform(xe), ye,
        feature_names=[f"feat_{i}" for i in range(6)],
    )
    assert [r.name for r in rows] == [
        "majority", "threshold-rules", "logistic", "gradient-boosting", "anfis"
    ]
    assert all(np.isfinite(r.test.accuracy) for r in rows)
    # The floor must be printed, and must be beaten.
    floor = next(r for r in rows if r.name == "majority")
    assert floor.test.auc is not None and abs(floor.test.auc - 0.5) < 1e-9
    best = max(r.test.auc for r in rows)
    assert best > 0.9


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
