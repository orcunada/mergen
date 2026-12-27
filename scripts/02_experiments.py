#!/usr/bin/env python3
"""
Every number the paper reports, produced in one pass and written to one file.

An F1 beside a confusion matrix implying a different F1, an EER beside a
figure showing a different EER, a specificity beside a figure showing a
different one: all three are the same failure, numbers for one experiment
computed at different times by different code. The
fix is structural -- this script is the only place that computes a reported
quantity, ``results/numbers.json`` is the only place one is stored, and the
LaTeX tables are generated from that file rather than typed.

The experiments, and what each one is for:

``main``
    The protocol as usually described, on both feature views.
    ``raw44`` reproduces the headline figures. ``match16`` repeats them with
    the bona-fide class put through the AI class's channel. The difference
    between the two is the paper's central result either way: if TPR holds,
    the fingerprint is real; if it collapses, the headline number was reading
    the recording channel and not the generator.

``band``
    The confound localiser. Seven descriptors of where the spectrum stops,
    no timbral information at all. On the pilot, AI music sits at a
    band-above-8-kHz ratio of 3.4e-07 and GTZAN at 2.1e-02 -- five orders of
    magnitude apart on a single feature, with nyquist_hz literally equal to
    the label. If this classifier scores highly on ``raw44`` and at chance on
    ``match16``, the control worked and both numbers belong in the paper.

``transfer``
    Train on Suno only, test on Udio. The independent re-run measured 21%,
    which is what withdrew the universal-fingerprint claim.

``no_music``
    Drop human music from the bona-fide class. The re-run measured music
    specificity collapsing to 35.7%: without human music the model learns
    "music = fake", which for a copyright tool is the error that matters.

``codec_swap``
    The control's own control, and the experiment that decides how much the
    controlled numbers are worth. ``match16`` equalises sample rate and bit
    rate, but the bona-fide side still carries LAME while the AI side carries
    the generator's own encoder, and a model strong enough to read that
    difference would score well under the control while knowing nothing about
    any generator. Here a model fitted on ``match16`` is scored on ``alt16``,
    where the bona-fide side went through Ogg Vorbis at the same bit rate and
    the AI side is byte-identical to before. TPR cannot move -- the positive
    rows are literally the same -- so the quantity being measured is
    specificity, and a collapse in it means the model was reading the negative
    class's codec. Both directions are run, because a one-way result could be
    an artifact of which codec happened to be the training one.

``generator_id``
    Suno against Udio, with no bona-fide audio anywhere in it. Both classes
    were born inside the same 16 kHz MPEG-2 Layer III channel, so there is no
    recording channel to separate them and the band probe confirms it by
    scoring at or below chance. Whatever separates them is the generator. The
    experiment exists because the codec swap, strong as it is, cannot rule out
    one last reading: AI audio can never be obtained before its encoder
    touched it, so "carries a generator's encoder" and "carries any other
    codec" remain confounded in every bona-fide comparison. This one has no
    bona-fide side at all, so that confound cannot be present, and a model
    that succeeds here is reading something the generators themselves put
    there.

``importance``
    Permutation importance on the primary model. Reported because a reader
    is entitled to know whether the decision rests on MFCCs or on rolloff.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import corpora, metrics, splits  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features_v3"
RESULTS = ROOT / "results"
FIGURE_DATA = RESULTS / "figure_data.json"
MANIFEST = ROOT / "manifest" / "splits.json"

SEED = 20261119
TRAIN_FRACTION = 0.65      # of bona-fide groups; the rest is test
DEV_FRACTION = 0.25        # of the training pool, group-disjoint
VIEWS = ("raw44", "match16")

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

class Data:
    """Every clip, every view, with the arrays kept parallel by construction."""

    def __init__(self, root: pathlib.Path = FEATURES) -> None:
        files = sorted(root.glob("*.npz"))
        if not files:
            raise SystemExit(f"no feature files in {root}; run 01_build_features.py")
        parts = [np.load(f, allow_pickle=False) for f in files]
        self.X = {
            "raw44": np.vstack([p["X_raw44"] for p in parts]),
            "match16": np.vstack([p["X_match16"] for p in parts]),
        }
        # Older feature files predate the codec-swap view. Loading what is
        # there and letting exp_codec_swap say so is better than failing the
        # whole run over one experiment's input.
        if all("X_alt16" in p for p in parts):
            self.X["alt16"] = np.vstack([p["X_alt16"] for p in parts])
        self.band = {
            "raw44": np.vstack([p["X_band"] for p in parts]),
            "match16": np.vstack([p["X_band16"] for p in parts]),
        }
        for key in ("uid", "group", "label", "domain", "corpus",
                    "split_hint", "generator"):
            setattr(self, key, np.concatenate([p[key] for p in parts]))
        self.label = self.label.astype(int)
        self.feature_names = list(parts[0]["feature_names"])
        self.band_names = list(parts[0]["band_feature_names"])
        self.meta = json.loads(str(parts[0]["meta"][0]))
        self.n = len(self.uid)

    def mask(self, **kw) -> np.ndarray:
        m = np.ones(self.n, bool)
        for key, val in kw.items():
            arr = getattr(self, key)
            vals = val if isinstance(val, (list, tuple, set)) else [val]
            m &= np.isin(arr, list(vals))
        return m


def partition(data: Data, seed: int = SEED) -> dict[str, np.ndarray]:
    """train / dev / test, group-disjoint, honouring the AI class's roles.

    The AI side was partitioned when it was selected: ``plan_sonics`` cut song
    ids by a hash, so a song's role is fixed by the seed alone and a re-run
    cannot move a song from test into train. The bona-fide side is assigned
    here by the same group-isolating rule, with the group being a speaker or
    an excerpt rather than a file.

    ``dev`` exists so that the operating point is chosen somewhere other than
    the set reported as held out.

    Roles are assigned by hashing each group's own name, not by shuffling the
    list of groups. The difference matters more than it looks. With a shuffle,
    a group's role depends on how many other groups there are and on their
    order, so one extra 78 RPM transfer -- or one utterance that upstream
    truncated -- moves unrelated speakers and songs across the train/test
    line and every number in the paper shifts. An earlier version did shuffle,
    and two rebuilds of the same protocol disagreed by fourteen points on
    cross-generator TPR for that reason alone. Hashing the name makes a
    group's role a property of the group, so a rebuild that changes one corpus
    leaves the rest of the partition exactly where it was.
    """
    role = np.array(["" for _ in range(data.n)], dtype=object)

    ai = data.label == 1
    role[ai & (data.split_hint == "train")] = "trainpool"
    role[ai & np.isin(data.split_hint, ["test", "untouched"])] = "test"
    # "heldout" is deliberately left unassigned: those generators belong to no
    # partition, so no model can be fitted or thresholded on them and
    # exp_heldout is the only thing that ever reads them.

    bona = ~ai
    salt = str(seed)
    for i in np.flatnonzero(bona):
        g = str(data.group[i])
        role[i] = ("trainpool" if corpora._stable_unit(g, salt) < TRAIN_FRACTION
                   else "test")

    # carve dev out of the training pool, still group-disjoint, and again by
    # the group's own name so the dev/train line does not move either
    for i in np.flatnonzero(role == "trainpool"):
        g = str(data.group[i])
        role[i] = ("dev" if corpora._stable_unit(g, salt + "|dev") < DEV_FRACTION
                   else "train")

    parts = {p: (role == p) for p in ("train", "dev", "test")}

    # the leakage assertion, executed rather than asserted in prose
    for a in parts:
        for b in parts:
            if a >= b:
                continue
            shared = set(data.group[parts[a]]) & set(data.group[parts[b]])
            if shared:
                raise splits.LeakageError(
                    f"{len(shared)} groups appear in both {a} and {b}: "
                    f"{sorted(shared)[:5]}"
                )
    return parts


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

def make_models(seed: int = SEED):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Scaling lives inside the Pipeline so it is fitted on the training fold
    # only and cannot see dev or test.
    return {
        "GradientBoosting": Pipeline([
            ("scale", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=seed)),
        ]),
        "RandomForest": Pipeline([
            ("scale", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=500, random_state=seed,
                                           n_jobs=-1)),
        ]),
        "Logistic": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
        ]),
    }


def fit_score(model, Xtr, ytr, Xev):
    model.fit(Xtr, ytr)
    return model.predict_proba(Xev)[:, 1]


def report_block(data: Data, test_mask: np.ndarray, scores: np.ndarray,
                 threshold: float) -> dict:
    """The per-domain breakdown, one line per evaluation domain.

    Each line carries its own n and its own Wilson interval, computed from the
    same pass as the point estimate. Deriving the interval and the point
    estimate from a single call is what keeps one model's interval from being
    paired with another model's estimate.
    """
    y = data.label[test_mask]
    out = {"overall": metrics.evaluate(y, scores, threshold=threshold).as_dict()}

    def slice_report(name, sub):
        if sub.sum() == 0:
            return
        yy, ss = y[sub], scores[sub]
        if len(set(yy.tolist())) == 1:
            # one-class slices (e.g. Suno-only) have no specificity or AUC;
            # report the rate and its interval, and nothing that is undefined
            lo, hi = metrics.wilson_interval(int((ss >= threshold).sum()), len(ss))
            out[name] = {
                "n": int(len(ss)),
                "label": int(yy[0]),
                "rate": float((ss >= threshold).mean()),
                "ci": [lo, hi],
            }
        else:
            out[name] = metrics.evaluate(yy, ss, threshold=threshold).as_dict()

    dom = data.domain[test_mask]
    gen = data.generator[test_mask]
    hint = data.split_hint[test_mask]
    slice_report("bona_fide_speech", (y == 0) & (dom == "speech"))
    slice_report("bona_fide_music", (y == 0) & (dom == "music"))
    slice_report("suno_v3", (y == 1) & (gen == "chirp-v3"))
    slice_report("udio_120s", (y == 1) & (gen == "udio-120s"))
    slice_report("udio_untouched", (y == 1) & (hint == "untouched"))
    return out


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

def exp_main(data: Data, parts: dict, out: dict) -> None:
    for view in VIEWS:
        X = data.X[view]
        for name, model in make_models().items():
            t0 = time.time()
            s_dev = fit_score(model, X[parts["train"]], data.label[parts["train"]],
                              X[parts["dev"]])
            thr = metrics.select_threshold(data.label[parts["dev"]], s_dev)
            s_test = model.predict_proba(X[parts["test"]])[:, 1]
            block = report_block(data, parts["test"], s_test, thr)
            block["threshold_source"] = "dev"
            block["fit_seconds"] = round(time.time() - t0, 2)
            out.setdefault("main", {}).setdefault(view, {})[name] = block
            r = block["overall"]
            print(f"  main/{view:8s} {name:17s} acc {r['accuracy']:.4f}  "
                  f"TPR {r['recall']:.4f}  spec {r['specificity']:.4f}  "
                  f"AUC {r['auc']:.4f}", flush=True)


def exp_band(data: Data, parts: dict, out: dict) -> None:
    """Can the channel alone do the job?

    Four cells, and all four are needed. The two views answer different
    questions -- ``raw44`` how large the shortcut is, ``match16`` whether the
    control closed it -- and each is run twice, once with ``nyquist_hz`` among
    the features and once without.

    Dropping ``nyquist_hz`` matters because keeping it makes the test nearly
    tautological: the corpora differ in sample rate, so that one number *is*
    the label, and that objection would be right. The claim worth making is
    that the shortcut survives its removal -- that the spectrum's shape, not
    just its declared ceiling, carries the class.
    """
    nyq = data.band_names.index("nyquist_hz")
    for view in VIEWS:
        B_full = data.band[view]
        for feats, fname in ((slice(None), "with_nyquist"),
                             ([i for i in range(B_full.shape[1]) if i != nyq],
                              "without_nyquist")):
            B = B_full[:, feats]
            names = ([data.band_names[i] for i in range(B_full.shape[1])]
                     if fname == "with_nyquist"
                     else [n for n in data.band_names if n != "nyquist_hz"])
            for scope, keep in (("music_only", data.domain == "music"),
                                ("all", np.ones(data.n, bool))):
                tr, dv, te = (parts["train"] & keep, parts["dev"] & keep,
                              parts["test"] & keep)
                if len(set(data.label[tr].tolist())) < 2 or te.sum() == 0:
                    continue
                model = make_models()["GradientBoosting"]
                s_dev = fit_score(model, B[tr], data.label[tr], B[dv])
                thr = metrics.select_threshold(data.label[dv], s_dev)
                s_te = model.predict_proba(B[te])[:, 1]
                rep = metrics.evaluate(data.label[te], s_te, threshold=thr)
                out.setdefault("band", {}).setdefault(view, {}) \
                   .setdefault(fname, {})[scope] = {
                    **rep.as_dict(),
                    "n_features": int(B.shape[1]),
                    "feature_names": names,
                }
                print(f"  band/{view:8s}/{fname:16s}/{scope:10s} "
                      f"acc {rep.accuracy:.4f}  AUC {rep.auc:.4f}", flush=True)


def exp_transfer(data: Data, parts: dict, out: dict) -> None:
    """Suno-only training, Udio evaluation: the cross-generator question."""
    for view in VIEWS:
        X = data.X[view]
        drop_udio = ~(data.generator == "udio-120s")
        tr = parts["train"] & drop_udio
        dv = parts["dev"] & drop_udio
        te_udio = parts["test"] & (data.generator == "udio-120s")
        if tr.sum() == 0 or te_udio.sum() == 0:
            continue
        model = make_models()["GradientBoosting"]
        s_dev = fit_score(model, X[tr], data.label[tr], X[dv])
        thr = metrics.select_threshold(data.label[dv], s_dev)
        s_te = model.predict_proba(X[te_udio])[:, 1]
        hit = int((s_te >= thr).sum())
        lo, hi = metrics.wilson_interval(hit, len(s_te))
        out.setdefault("transfer", {})[view] = {
            "train": "suno-only", "test": "udio-120s",
            "n": int(len(s_te)), "tpr": hit / len(s_te), "ci": [lo, hi],
        }
        print(f"  transfer/{view:8s} Udio TPR {hit/len(s_te):.3f} "
              f"[{lo:.3f}, {hi:.3f}]  n={len(s_te)}", flush=True)


def exp_no_music(data: Data, parts: dict, out: dict) -> None:
    """Drop human music from training; measure what happens to human music."""
    for view in VIEWS:
        X = data.X[view]
        keep = ~((data.label == 0) & (data.domain == "music"))
        tr, dv = parts["train"] & keep, parts["dev"] & keep
        te_music = parts["test"] & (data.label == 0) & (data.domain == "music")
        if tr.sum() == 0 or te_music.sum() == 0:
            continue
        model = make_models()["GradientBoosting"]
        s_dev = fit_score(model, X[tr], data.label[tr], X[dv])
        thr = metrics.select_threshold(data.label[dv], s_dev)
        s_te = model.predict_proba(X[te_music])[:, 1]
        correct = int((s_te < thr).sum())
        lo, hi = metrics.wilson_interval(correct, len(s_te))
        out.setdefault("no_music", {})[view] = {
            "n": int(len(s_te)), "specificity": correct / len(s_te),
            "ci": [lo, hi],
        }
        print(f"  no_music/{view:8s} human-music specificity "
              f"{correct/len(s_te):.3f} [{lo:.3f}, {hi:.3f}]  n={len(s_te)}",
              flush=True)


def exp_heldout(data: Data, parts: dict, out: dict) -> None:
    """Generators that never appear in training, with the channel held fixed.

    This is the generalisation claim the paper can defend. A cross-*dataset*
    test changes the generator and the recording channel together, so a drop
    cannot be attributed to either; these clips are the same 16 kHz MPEG-2
    Layer III encoding as the training material and differ only in which
    model produced them. Whatever is measured here is about generators.

    Three conditions, deliberately: ``chirp-v3.5`` is a *later* Suno release
    than the trained-on ``chirp-v3``, ``chirp-v2-xxl-alpha`` an earlier line,
    and ``udio-30s`` a reconfigured Udio. A deployed detector is always behind
    the generator it has to catch, so the newer-version number is the one that
    describes deployment.
    """
    held = data.split_hint == "heldout"
    if held.sum() == 0:
        print("  no held-out generators in the feature set", flush=True)
        return
    for view in VIEWS:
        X = data.X[view]
        model = make_models()["GradientBoosting"]
        s_dev = fit_score(model, X[parts["train"]], data.label[parts["train"]],
                          X[parts["dev"]])
        thr = metrics.select_threshold(data.label[parts["dev"]], s_dev)
        per_gen = {}
        for gen in sorted(set(data.generator[held])):
            m = held & (data.generator == gen)
            s = model.predict_proba(X[m])[:, 1]
            hit = int((s >= thr).sum())
            lo, hi = metrics.wilson_interval(hit, len(s))
            per_gen[gen] = {"n": int(len(s)), "tpr": hit / len(s),
                            "ci": [lo, hi]}
            print(f"  heldout/{view:8s} {gen:20s} TPR {hit/len(s):.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  n={len(s)}", flush=True)
        s_all = model.predict_proba(X[held])[:, 1]
        hit = int((s_all >= thr).sum())
        lo, hi = metrics.wilson_interval(hit, len(s_all))
        out.setdefault("heldout", {})[view] = {
            "per_generator": per_gen,
            "pooled": {"n": int(len(s_all)), "tpr": hit / len(s_all),
                       "ci": [lo, hi]},
            "trained_on": ["chirp-v3", "udio-120s"],
        }


def exp_codec_swap(data: Data, parts: dict, out: dict) -> None:
    """Fit under one codec for the negative class, score under another.

    The AI rows are identical in the two views, so TPR is fixed by
    construction and only specificity can move. That is the whole design: it
    isolates the negative class's encoder as the single thing that changed,
    which no other experiment here does.
    """
    if "alt16" not in data.X:
        print("  no alt16 view in the feature set; re-run 01_build_features.py",
              flush=True)
        return

    y = data.label
    te = parts["test"]
    for fit_view, score_view in (("match16", "alt16"), ("alt16", "match16")):
        Xf, Xs = data.X[fit_view], data.X[score_view]
        model = make_models()["GradientBoosting"]
        s_dev = fit_score(model, Xf[parts["train"]], y[parts["train"]],
                          Xf[parts["dev"]])
        thr = metrics.select_threshold(y[parts["dev"]], s_dev)

        same = report_block(data, te, model.predict_proba(Xf[te])[:, 1], thr)
        swapped = report_block(data, te, model.predict_proba(Xs[te])[:, 1], thr)
        key = f"{fit_view}_to_{score_view}"
        out.setdefault("codec_swap", {})[key] = {
            "fit_view": fit_view,
            "score_view": score_view,
            "same_codec": same,
            "swapped_codec": swapped,
            "specificity_drop": (same["overall"]["specificity"]
                                 - swapped["overall"]["specificity"]),
            "recall_drop": (same["overall"]["recall"]
                            - swapped["overall"]["recall"]),
        }
        a, b = same["overall"], swapped["overall"]
        print(f"  codec_swap/{key:22s} spec {a['specificity']:.4f} -> "
              f"{b['specificity']:.4f}   acc {a['accuracy']:.4f} -> "
              f"{b['accuracy']:.4f}   TPR {a['recall']:.4f} -> "
              f"{b['recall']:.4f}", flush=True)


def exp_generator_id(data: Data, parts: dict, out: dict) -> None:
    """Tell two generators apart, with no bona-fide audio in the problem."""
    pair = ("chirp-v3", "udio-120s")
    ai = (data.label == 1) & np.isin(data.generator, list(pair))
    y = (data.generator == pair[1]).astype(int)

    for view in VIEWS:
        X = data.X[view]
        tr, dv, te = (parts["train"] & ai, parts["dev"] & ai,
                      parts["test"] & ai)
        if min(tr.sum(), dv.sum(), te.sum()) == 0:
            continue
        if len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2:
            continue
        model = make_models()["GradientBoosting"]
        s_dev = fit_score(model, X[tr], y[tr], X[dv])
        thr = metrics.select_threshold(y[dv], s_dev)
        rep = metrics.evaluate(y[te], model.predict_proba(X[te])[:, 1],
                               threshold=thr)

        # the same question put to the channel alone, as the control
        B = data.band[view]
        bmodel = make_models()["GradientBoosting"]
        b_dev = fit_score(bmodel, B[tr], y[tr], B[dv])
        bthr = metrics.select_threshold(y[dv], b_dev)
        brep = metrics.evaluate(y[te], bmodel.predict_proba(B[te])[:, 1],
                                threshold=bthr)

        out.setdefault("generator_id", {})[view] = {
            "classes": list(pair),
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "features": rep.as_dict(),
            "channel_only": brep.as_dict(),
        }
        print(f"  generator_id/{view:8s} 32 features acc {rep.accuracy:.4f} "
              f"AUC {rep.auc:.4f}   |   7 channel descriptors acc "
              f"{brep.accuracy:.4f} AUC {brep.auc:.4f}", flush=True)


def exp_importance(data: Data, parts: dict, out: dict) -> None:
    from sklearn.inspection import permutation_importance

    for view in VIEWS:
        X = data.X[view]
        model = make_models()["GradientBoosting"]
        model.fit(X[parts["train"]], data.label[parts["train"]])
        imp = permutation_importance(
            model, X[parts["dev"]], data.label[parts["dev"]],
            n_repeats=10, random_state=SEED, n_jobs=-1)
        order = np.argsort(-imp.importances_mean)
        out.setdefault("importance", {})[view] = [
            {"feature": data.feature_names[i],
             "mean": float(imp.importances_mean[i]),
             "std": float(imp.importances_std[i])}
            for i in order
        ]
        top = ", ".join(f"{data.feature_names[i]} {imp.importances_mean[i]:.3f}"
                        for i in order[:4])
        print(f"  importance/{view:8s} top: {top}", flush=True)


# --------------------------------------------------------------------------
# figure data
# --------------------------------------------------------------------------

def write_figure_data(data: Data, parts: dict, path: pathlib.Path) -> None:
    """Write what the figures need, so that drawing one fits no model.

    Two of the figures used to read ``data/features_v3`` directly and one of
    them refitted a random forest of its own to draw its ROC curve. Both are
    mistakes of the same kind as the ones this script exists to prevent: the
    feature directory is 656 MiB and is not distributed, so a clone of the
    repository could not redraw those two figures at all, and an AUC computed
    in the figure layer is a second, unaudited copy of a number the tables
    already report. Everything a figure needs is therefore measured here,
    beside the numbers, and written next to them.

    This file is deliberately *not* ``numbers.json``. It holds thousands of
    raw per-clip values, and scripts/06_audit.py checks the prose against
    every value in the file it reads -- give it this one and almost any
    number would find a coincidental match, which would turn the audit from
    a gate into a rubber stamp.
    """
    i8 = data.band_names.index("band_8k_ratio")
    groups = {
        "AI music": data.label == 1,
        "GTZAN": data.corpus == "gtzan",
        "78 RPM": data.corpus == "ia-78rpm",
        "speech": (data.label == 0) & (data.domain == "speech"),
    }
    fd = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "band_feature": data.band_names[i8],
        "channel": {
            name: {view: [float(f"{v:.6g}")
                          for v in data.band[view][mask, i8].tolist()]
                   for view in VIEWS}
            for name, mask in groups.items()
        },
        "roc": {},
    }

    # The same model, partition and dev-selected threshold as the ``main``
    # experiment's RandomForest row, so the curve and that row's AUC are one
    # measurement rather than two that happen to agree.
    y_dev = data.label[parts["dev"]]
    y_test = data.label[parts["test"]]
    for view in VIEWS:
        X = data.X[view]
        model = make_models()["RandomForest"]
        model.fit(X[parts["train"]], data.label[parts["train"]])
        thr = metrics.select_threshold(
            y_dev, model.predict_proba(X[parts["dev"]])[:, 1])
        s_test = model.predict_proba(X[parts["test"]])[:, 1]
        fpr, tpr, _ = metrics.roc_curve(y_test, s_test)
        rep = metrics.evaluate(y_test, s_test, threshold=thr)
        fd["roc"][view] = {
            "model": "RandomForest",
            "auc": float(metrics.auc_score(y_test, s_test)),
            "threshold": float(thr),
            "threshold_source": "dev",
            "fpr": [float(f"{v:.6g}") for v in fpr.tolist()],
            "tpr": [float(f"{v:.6g}") for v in tpr.tolist()],
            "operating_point": {"fpr": float(rep.fpr),
                                "tpr": float(rep.recall)},
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fd, indent=2), encoding="utf-8")
    kb = path.stat().st_size // 1024
    print(f"wrote {path} ({kb} KB)")


EXPERIMENTS = {
    "main": exp_main,
    "band": exp_band,
    "transfer": exp_transfer,
    "no_music": exp_no_music,
    "heldout": exp_heldout,
    "codec_swap": exp_codec_swap,
    "generator_id": exp_generator_id,
    "importance": exp_importance,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None,
                    help="comma-separated: " + ",".join(EXPERIMENTS))
    ap.add_argument("--out", type=pathlib.Path,
                    default=RESULTS / "numbers.json")
    ap.add_argument("--features", type=pathlib.Path, default=FEATURES,
                    help="feature directory to read; a second build can be "
                         "scored without disturbing the first")
    ap.add_argument("--figure-data", type=pathlib.Path, default=None,
                    help="where the per-clip values the figures need go; "
                         "defaults to figure_data.json beside --out")
    args = ap.parse_args()

    data = Data(args.features)
    parts = partition(data)
    print(f"{data.n} clips | train {parts['train'].sum()} "
          f"dev {parts['dev'].sum()} test {parts['test'].sum()}")
    for p in parts:
        m = parts[p]
        print(f"  {p:5s} AI {int((data.label[m]==1).sum()):5d}  "
              f"bona {int((data.label[m]==0).sum()):5d}  "
              f"groups {len(set(data.group[m])):5d}")

    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "ingest_meta": data.meta,
        "n_clips": data.n,
        "partition": {p: {
            "n": int(parts[p].sum()),
            "n_ai": int((data.label[parts[p]] == 1).sum()),
            "n_bona": int((data.label[parts[p]] == 0).sum()),
            "n_groups": len(set(data.group[parts[p]])),
        } for p in parts},
        "group_isolation_verified": True,
        # The dataset paragraph quotes these; recording them here is what lets
        # scripts/06_audit.py trace them instead of trusting the prose.
        "corpora": {
            name: {
                "n": int((data.corpus == name).sum()),
                "label": int(data.label[data.corpus == name][0]),
                "domain": str(data.domain[data.corpus == name][0]),
                "n_groups": len(set(data.group[data.corpus == name])),
            }
            for name in sorted(set(data.corpus.tolist()))
        },
    }

    chosen = args.only.split(",") if args.only else list(EXPERIMENTS)
    unknown = [k for k in chosen if k not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiment(s) {unknown}; "
                         f"choose from {', '.join(EXPERIMENTS)}")
    for key in chosen:
        print(f"\n[{key}]", flush=True)
        EXPERIMENTS[key](data, parts, out)

    # A partial run must not throw away the sections it did not compute. The
    # audit would catch the damage -- the prose quotes all of them, so the
    # build would stop -- but only after the file was already overwritten.
    # Merging is safe exactly when the two runs describe the same experiment,
    # which is what the keys below establish; when they do not, refusing is
    # the only honest option, because a numbers.json holding two partitions
    # at once would look consistent and be wrong.
    if args.only and args.out.exists():
        prior = json.loads(args.out.read_text())
        shared = ("seed", "n_clips", "partition", "ingest_meta")
        mismatch = [k for k in shared if prior.get(k) != out.get(k)]
        if mismatch:
            raise SystemExit(
                f"{args.out} was produced under a different setup "
                f"({', '.join(mismatch)} differ), so the sections this run "
                f"did not recompute cannot be kept. Re-run without --only.")
        merged = dict(prior)
        merged.update(out)
        kept = [k for k in prior if k not in out]
        out = merged
        if kept:
            print(f"\nkept from the previous run: {', '.join(kept)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")

    # Written unconditionally, including under --only: it depends on the
    # partition rather than on any one experiment, so letting it go stale
    # beside a fresh numbers.json would be the worse failure.
    figure_data = args.figure_data or (
        FIGURE_DATA if args.out.resolve() == (RESULTS / "numbers.json").resolve()
        else args.out.with_name("figure_data.json"))
    write_figure_data(data, parts, figure_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
