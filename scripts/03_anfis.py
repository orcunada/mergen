#!/usr/bin/env python3
"""
The explanation layer, measured as an explanation rather than as a classifier.

Calling ANFIS a transparent explanation layer that accompanies an ensemble's
decision, and then reporting its standalone accuracy, does not fit together.
If the ensemble decides and ANFIS explains, but the two disagree on some
fraction of cases, then that fraction of the explanations justify a decision
that was never made. For a system argued on EU AI Act transparency grounds
that is the whole problem, not a footnote.

So two things are measured here, and they answer different questions:

``standalone``
    ANFIS fitted on the true labels, scored like any other classifier, on the
    same partition and with the same metrics as every other model here.

``surrogate``
    ANFIS fitted on the *ensemble's decisions* instead of the ground truth --
    ordinary model distillation. The quantity reported is **fidelity**: how
    often the explanation layer reaches the same verdict as the model it is
    explaining. Fidelity is the property an explanation has to have. Accuracy
    is the property the thing being explained has to have. Conflating them is
    what produced the contradiction above.

Also reported, because a reader is entitled to both: how many rules survive
MDL pruning, and the actual IF-THEN text of those rules. The re-run found 24
initial rules pruned to 2. Two rules over 32 features is not a rule base a
domain expert can read for insight; it is closer to a linear model with a
switch, and the paper should say so rather than let "fuzzy rule base" imply
more.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import anfis, metrics  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

_exp = import_module("02_experiments")
Data, partition, make_models, VIEWS, SEED = (
    _exp.Data, _exp.partition, _exp.make_models, _exp.VIEWS, _exp.SEED)

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"

# 24 initial rules, before MDL pruning. PSO is the optimiser of record; it is
# slow, so "adam" is available for iteration and whichever was used is
# recorded in the output.
N_RULES = 24


def fit_anfis(Xtr, ytr, Xdv, ydv, names, optimiser, seed=SEED):
    from sklearn.preprocessing import StandardScaler

    # The scaler is fitted on the training fold and nowhere else; ANFIS.fit
    # deliberately refuses to fit one itself for exactly this reason.
    scaler = StandardScaler().fit(Xtr)
    model = anfis.ANFIS(n_rules=N_RULES, optimiser=optimiser, seed=seed)
    model.fit(scaler.transform(Xtr), ytr, feature_names=names,
              x_dev=scaler.transform(Xdv), y_dev=ydv)
    before = model.n_rules_
    model.prune_mdl(scaler.transform(Xtr), ytr)
    return model, scaler, before


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--optimiser", default="adam", choices=("adam", "pso", "none"))
    ap.add_argument("--out", type=pathlib.Path, default=RESULTS / "anfis.json")
    args = ap.parse_args()

    data = Data()
    parts = partition(data)
    out = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "optimiser": args.optimiser, "n_rules_initial": N_RULES,
           "seed": SEED}

    for view in VIEWS:
        X = data.X[view]
        Xtr, ytr = X[parts["train"]], data.label[parts["train"]]
        Xdv, ydv = X[parts["dev"]], data.label[parts["dev"]]
        Xte, yte = X[parts["test"]], data.label[parts["test"]]
        names = data.feature_names

        # the model being explained
        gb = make_models()["GradientBoosting"]
        gb.fit(Xtr, ytr)
        s_dev_gb = gb.predict_proba(Xdv)[:, 1]
        thr_gb = metrics.select_threshold(ydv, s_dev_gb)
        gb_test = (gb.predict_proba(Xte)[:, 1] >= thr_gb).astype(int)
        gb_train = (gb.predict_proba(Xtr)[:, 1] >= thr_gb).astype(int)
        gb_rep = metrics.evaluate(yte, gb.predict_proba(Xte)[:, 1],
                                  threshold=thr_gb)

        block: dict = {"ensemble": gb_rep.as_dict()}

        # (a) standalone: fitted on the truth
        t0 = time.time()
        m_std, sc_std, before_std = fit_anfis(Xtr, ytr, Xdv, ydv, names,
                                              args.optimiser)
        s_dev = m_std.decision_function(sc_std.transform(Xdv))
        thr = metrics.select_threshold(ydv, s_dev)
        s_te = m_std.decision_function(sc_std.transform(Xte))
        rep = metrics.evaluate(yte, s_te, threshold=thr)
        block["standalone"] = {
            **rep.as_dict(),
            "n_rules_before_pruning": int(before_std),
            "n_rules_after_pruning": int(m_std.n_rules_),
            "fit_seconds": round(time.time() - t0, 1),
            "rules": [m_std.rule_text(k) for k in range(m_std.n_rules_)],
        }

        # (b) surrogate: fitted on the ensemble's decisions
        t0 = time.time()
        if len(set(gb_train.tolist())) < 2:
            block["surrogate"] = {"error": "ensemble predicted one class on train"}
        else:
            m_sur, sc_sur, before_sur = fit_anfis(
                Xtr, gb_train, Xdv, (s_dev_gb >= thr_gb).astype(int), names,
                args.optimiser)
            s_dev_sur = m_sur.decision_function(sc_sur.transform(Xdv))
            # the surrogate's operating point is chosen to match the ensemble,
            # not to maximise accuracy against the truth
            thr_sur = metrics.select_threshold((s_dev_gb >= thr_gb).astype(int),
                                               s_dev_sur)
            pred_sur = (m_sur.decision_function(sc_sur.transform(Xte))
                        >= thr_sur).astype(int)

            agree = int((pred_sur == gb_test).sum())
            lo, hi = metrics.wilson_interval(agree, len(gb_test))
            # fidelity broken out by what the ensemble decided: a surrogate
            # that agrees on every negative and half the positives has a high
            # overall fidelity and is useless where it matters
            pos = gb_test == 1
            fid_pos = float((pred_sur[pos] == 1).mean()) if pos.any() else float("nan")
            fid_neg = (float((pred_sur[~pos] == 0).mean())
                       if (~pos).any() else float("nan"))
            block["surrogate"] = {
                "fidelity": agree / len(gb_test),
                "fidelity_ci": [lo, hi],
                "n": int(len(gb_test)),
                "fidelity_on_ensemble_positive": fid_pos,
                "fidelity_on_ensemble_negative": fid_neg,
                "accuracy_vs_truth": float((pred_sur == yte).mean()),
                "n_rules_before_pruning": int(before_sur),
                "n_rules_after_pruning": int(m_sur.n_rules_),
                "fit_seconds": round(time.time() - t0, 1),
                "rules": [m_sur.rule_text(k) for k in range(m_sur.n_rules_)],
                "example_explanation": m_sur.explain(
                    sc_sur.transform(Xte[:1])[0]),
            }

        out[view] = block
        std = block["standalone"]
        print(f"[{view}]")
        print(f"  ensemble            acc {gb_rep.accuracy:.4f}  "
              f"TPR {gb_rep.recall:.4f}")
        print(f"  ANFIS standalone    acc {std['accuracy']:.4f}  "
              f"TPR {std['recall']:.4f}  "
              f"rules {std['n_rules_before_pruning']}->"
              f"{std['n_rules_after_pruning']}")
        sur = block.get("surrogate", {})
        if "fidelity" in sur:
            print(f"  ANFIS surrogate     fidelity {sur['fidelity']:.4f} "
                  f"[{sur['fidelity_ci'][0]:.4f}, {sur['fidelity_ci'][1]:.4f}]"
                  f"  on AI {sur['fidelity_on_ensemble_positive']:.4f}"
                  f"  on human {sur['fidelity_on_ensemble_negative']:.4f}")
        print(flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float),
                        encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
