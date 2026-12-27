#!/usr/bin/env python3
"""
A published detector under the same controls, with its own released weights.

The comparison uses Naver's implementation at a pinned commit and the released
ASVspoof-LA weights, checksum-verified (see ``mergen/aasist.py``), on the same
clips, the same partition and the same controls as everything else in the
paper. A self-written reimplementation cannot answer the question: one that
scores at chance is indistinguishable from a domain-mismatch finding, and
nothing measured afterwards can separate the two.

Four questions, in the order they have to be asked:

``zero_shot``
    The released weights, untouched, on our test set. This is the only honest
    version of "how does a state-of-the-art speech-deepfake detector do on
    AI-generated music", and it is a transfer question, not a detection one:
    AASIST was trained on ASVspoof speech, so a poor score here says something
    about transfer and nothing about the architecture.

``finetuned``
    The released weights fine-tuned on our training split, per view, with
    AASIST's own optimiser configuration. This is the comparison that matters:
    a published architecture, properly trained, put through the channel-matched
    and codec-swapped controls. If it behaves like the hand-crafted features
    it is more evidence that the task is a channel-reading task; if it behaves
    like our own convolutional baseline, the paper's thesis holds with a second
    independent model behind it.

``scratch``
    The same architecture at random initialisation, trained on the same split.
    Without this, any difference between zero-shot and fine-tuned could be read
    either as the value of ASVspoof pretraining or as the value of the
    architecture, and the two have different consequences for a reader.

``heldout``
    Generators that appear in no training split, scored under the control, so
    that the channel is held constant and only the generator differs.

The codec swap is run in both directions, as in the feature pipeline: a model
fitted on the MP3-matched view is scored on the Vorbis-matched one and the
reverse. The AI rows are byte-identical between those two views, so TPR cannot
move and a change in specificity is attributable to the negative class's
encoder alone.

One difference from the rest of the paper, stated here because it would
otherwise be invisible: AASIST reads 64 600 samples at 16 kHz, about 4.04 s,
where the convolutional baseline reads the whole 10 s clip. The window is the
detector's own released contract and shortening our clips to match it
everywhere would weaken every other experiment, so the asymmetry is kept and
reported rather than hidden. It favours the convolutional baseline, which is
the direction that costs this paper's argument something rather than the
direction that flatters it.

Usage::

    python scripts/09_build_waveforms.py --workers 6     # once, ~1 h
    python scripts/10_aasist.py --only zero_shot
    python scripts/10_aasist.py --epochs 10
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mergen import aasist, metrics  # noqa: E402

WAVEFORMS = ROOT / "data" / "waveforms_v1"
RESULTS = ROOT / "results"
SEED = 20261204
VIEWS = ("raw16", "match16", "alt16")


def _experiments_module():
    """02_experiments, for the partition and the reporting block.

    Imported rather than reimplemented: a second copy of the partition is a
    second thing that can disagree with the paper, and the whole point of this
    script is to be comparable to the numbers already in it.
    """
    path = ROOT / "scripts" / "02_experiments.py"
    spec = importlib.util.spec_from_file_location("_experiments", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_experiments"] = mod
    spec.loader.exec_module(mod)
    return mod


class WaveData:
    """The cached detector windows, one view held in memory at a time."""

    FIELDS = ("uid", "group", "label", "domain", "corpus", "split_hint",
              "generator")

    # How the three views were built, which every file in the cache has to
    # agree on. ``corpus`` and ``written`` live in each file's metadata too but
    # are properties of that file, not of the protocol, so they are not part of
    # this record: taking the metadata from whichever file numpy's glob sorted
    # first made ``cache_meta`` change when a corpus was added, and the
    # partial-run guard in ``main`` then read that as a different experimental
    # setup and refused to merge -- a correct refusal to a question that should
    # never have been asked.
    SHARED_META = ("nb_samp", "sample_rate", "dtype", "views",
                   "mp3_compression", "mp3_measured_bps", "alt_codec",
                   "alt_compression", "alt_measured_bps", "seed")

    def __init__(self, root: pathlib.Path = WAVEFORMS) -> None:
        files = sorted(root.glob("*.npz"))
        if not files:
            raise SystemExit(
                f"no waveform cache in {root}; run scripts/09_build_waveforms.py")
        self._files = files
        parts = [np.load(f, allow_pickle=False) for f in files]
        for key in self.FIELDS:
            setattr(self, key, np.concatenate([p[key] for p in parts]))
        self.label = self.label.astype(int)
        self.meta = self._shared_meta(files, parts)
        self.n = len(self.uid)
        self._cache: tuple[str, np.ndarray] | None = None

    @classmethod
    def _shared_meta(cls, files, parts) -> dict:
        """The one build record, with every file checked against it.

        Worth the check rather than the assumption: two corpora encoded at
        different bitrates would make the matched view a comparison of
        bitrates, and nothing downstream would notice. The views list is
        compared as a tuple because JSON gives it back as a list.
        """
        metas = [json.loads(str(p["meta"][0])) for p in parts]
        shared = {k: metas[0][k] for k in cls.SHARED_META}
        for path, m in zip(files, metas):
            def same(k):
                a, b = m[k], shared[k]
                return (tuple(a) == tuple(b) if isinstance(b, list)
                        else a == b)

            differ = sorted(k for k in cls.SHARED_META if not same(k))
            if differ:
                raise SystemExit(
                    f"{path.name} was built with different view settings "
                    f"({', '.join(differ)}); the views are not comparable "
                    f"across the cache. Rebuild it in one pass.")
        return shared

    def view(self, name: str) -> np.ndarray:
        """The int16 windows for one view, concatenated in uid order.

        Cached one view deep on purpose: the three views together are over
        three gigabytes, and holding them all would push a fine-tuning run
        into swap on the machine this was developed on.
        """
        if name not in VIEWS:
            raise KeyError(f"unknown view {name!r}; have {VIEWS}")
        if self._cache and self._cache[0] == name:
            return self._cache[1]
        self._cache = None
        key = {"raw16": "W_raw16", "match16": "W_match16",
               "alt16": "W_alt16"}[name]
        W = np.vstack([np.load(f, allow_pickle=False)[key] for f in self._files])
        self._cache = (name, W)
        return W


def partition_for(wd: WaveData, exp) -> dict[str, np.ndarray]:
    """The paper's partition, computed from the cache's own metadata.

    The function is the one the rest of the paper uses, and it reads only
    label, split_hint and group -- all of which the cache carries. When the
    feature build is also on disk the two are cross-checked by uid, because
    "same partition" is the premise of every comparison here and is worth one
    assertion rather than a sentence of prose.
    """
    parts = exp.partition(wd)
    try:
        fd = exp.Data()
    except SystemExit:
        print("  (features not present; partition not cross-checked)")
        return parts
    fparts = exp.partition(fd)
    role_w = {str(u): r for r in parts for u in wd.uid[parts[r]]}
    role_f = {str(u): r for r in fparts for u in fd.uid[fparts[r]]}
    shared = set(role_w) & set(role_f)
    disagree = sorted(u for u in shared if role_w[u] != role_f[u])
    if disagree:
        raise SystemExit(
            f"{len(disagree)} clip(s) sit in different partitions in the "
            f"waveform cache and the feature build, e.g. {disagree[:3]}; the "
            f"comparison would not be like for like")
    extra = len(set(role_w) ^ set(role_f))
    note = "" if not extra else f" ({extra} clip(s) in only one of the two)"
    print(f"  partition agrees with the feature build on all "
          f"{len(shared)} shared clips{note}")
    return parts


def train_view(W, y, parts, *, pretrained: bool, epochs: int, batch: int,
               lr: float, device: str, seed: int = SEED):
    """Fine-tune (or train) AASIST on one view; return its scores and scorer.

    The optimiser is AASIST's released configuration -- Adam at 1e-4 with a
    cosine schedule -- rather than one tuned by us. Tuning it would make the
    comparison a comparison of our tuning effort, and the released setting is
    the one a reader can check against the upstream repository.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model = aasist.build_model(pretrained=pretrained, device=device)
    n_params = aasist.n_parameters(model)

    idx_tr = np.flatnonzero(parts["train"])
    idx_dv = np.flatnonzero(parts["dev"])
    idx_te = np.flatnonzero(parts["test"])

    # Two logits and cross-entropy, as released. The bona-fide class
    # outnumbers the AI class about two to one, so the classes are weighted;
    # without it a network can look respectable by ignoring the positives.
    n_ai = max(int((y[idx_tr] == 1).sum()), 1)
    n_bona = max(int((y[idx_tr] == 0).sum()), 1)
    # index 0 is spoof/AI and index 1 is bonafide, AASIST's own order
    weight = torch.tensor([n_bona / n_ai, 1.0], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4,
                           betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1), eta_min=5e-6)

    def batches(idx, size, shuffle, generator=None):
        order = (torch.randperm(len(idx), generator=generator).numpy()
                 if shuffle else np.arange(len(idx)))
        for i in range(0, len(order), size):
            sel = idx[order[i:i + size]]
            x = torch.from_numpy(aasist.to_float(W[sel])).to(device)
            yield sel, x

    def scores_for(idx) -> np.ndarray:
        model.eval()
        out = np.empty(len(idx), dtype=np.float64)
        pos = 0
        with torch.no_grad():
            for sel, x in batches(idx, 64, False):
                out[pos:pos + len(sel)] = aasist.p_ai_from_logits(
                    model(x)[1].float().cpu().numpy())
                pos += len(sel)
        return out

    g = torch.Generator().manual_seed(seed)
    best_state, best_auc = None, -1.0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for sel, x in batches(idx_tr, batch, True, g):
            target = torch.from_numpy((y[sel] == 0).astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x)[1], target).backward()
            opt.step()
        sched.step()
        auc = metrics.auc_score(y[idx_dv], scores_for(idx_dv))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        print(f"    epoch {ep + 1:2d}/{epochs}  dev AUC {auc:.4f}  "
              f"{time.time() - t0:.0f}s{'  *' if auc == best_auc else ''}",
              flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    def score(rows: np.ndarray, Wsrc: np.ndarray) -> np.ndarray:
        """Score arbitrary rows of a view array given explicitly.

        The array is a parameter and not a captured default on purpose.
        Capturing it kept the windows of every fitted view alive, because the
        codec swap retains one scorer per view: three and a half gigabytes of
        waveforms resident on a machine with room for one of them, which
        showed up not as an error but as epoch times swinging between
        eighteen and sixty-two minutes. ``WaveData`` already holds exactly one
        view at a time; asking it for the array at the point of use keeps that
        true.
        """
        return aasist.spoof_scores(model, Wsrc[rows], device=device, batch=64)

    return scores_for(idx_dv), scores_for(idx_te), n_params, score


EMBED_CACHE = ROOT / "data" / "aasist_embeddings.npz"


def embeddings(wd, args) -> dict:
    """One forward pass of the released model over every clip, cached.

    Almost everything worth asking of the released weights needs only a
    forward pass, so the forward passes are done once -- the 160-dimensional
    penultimate embedding and the two logits, for all three views -- and cached
    beside the features. A forward pass over all three views costs about twelve
    minutes on this machine's GPU, measured, after which the zero-shot numbers
    and a linear probe of the frozen representation are instant. The fine-tune
    then becomes an addition to a result that already stands rather than a
    prerequisite for having one, which also means a fine-tune that has to be
    cut short is not a hole in the paper.
    """
    import torch

    cache = args.embed_cache
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["uid"]) == list(wd.uid):
            print(f"  using cached embeddings: {cache}")
            return {k: z[k] for k in z.files}
        print(f"  {cache} describes different clips; recomputing")

    model = aasist.build_model(pretrained=True, device=args.device)
    model.eval()
    got = {"uid": wd.uid}
    for view in VIEWS:
        W = wd.view(view)
        H = np.empty((len(W), 160), dtype=np.float32)
        L = np.empty((len(W), 2), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(W), args.embed_batch):
                x = torch.from_numpy(
                    aasist.to_float(W[i:i + args.embed_batch])).to(args.device)
                h, logits = model(x)
                H[i:i + args.embed_batch] = h.float().cpu().numpy()
                L[i:i + args.embed_batch] = logits.float().cpu().numpy()
        got[f"H_{view}"] = H
        got[f"L_{view}"] = L
        print(f"  {view}: {len(W)} clips embedded in {time.time() - t0:.0f}s",
              flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **got)
    print(f"  wrote {cache} ({cache.stat().st_size / 1e6:,.0f} MB)")
    return got


def exp_embed(wd, parts, exp, args, out) -> None:
    """Compute and cache the frozen-encoder outputs; report nothing itself."""
    embeddings(wd, args)
    try:
        where = str(args.embed_cache.resolve().relative_to(ROOT))
    except ValueError:
        where = str(args.embed_cache)
    out.setdefault("embed", {})["cache"] = where


def exp_probe(wd, parts, exp, args, out) -> None:
    """A linear probe on the frozen AASIST representation.

    The question this answers is the one that matters for the paper and does
    not need a fine-tune to answer: does the released representation carry
    information that separates these classes once the channel is controlled,
    or does it only carry the channel? A linear model on a frozen encoder is
    the standard way to ask it, and it is the cheapest honest way here.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    emb = embeddings(wd, args)
    y = wd.label
    tr = np.flatnonzero(parts["train"])
    dv = np.flatnonzero(parts["dev"])
    te = np.flatnonzero(parts["test"])
    fitted = {}
    for view in VIEWS:
        H = emb[f"H_{view}"]
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
        clf.fit(H[tr], y[tr])
        s_dev = clf.predict_proba(H[dv])[:, 1]
        thr = metrics.select_threshold(y[dv], s_dev)
        s_te = clf.predict_proba(H[te])[:, 1]
        block = exp.report_block(wd, parts["test"], s_te, thr)
        block["threshold_source"] = "dev"
        block["head"] = "logistic regression on the frozen 160-d embedding"
        out.setdefault("probe", {})[view] = block
        fitted[view] = (clf, thr)
        r = block["overall"]
        print(f"  probe/{view:8s} acc {r['accuracy']:.4f}  "
              f"TPR {r['recall']:.4f}  spec {r['specificity']:.4f}  "
              f"AUC {r['auc']:.4f}", flush=True)

    for fit_view, test_view in (("match16", "alt16"), ("alt16", "match16")):
        clf, thr = fitted[fit_view]
        s_te = clf.predict_proba(emb[f"H_{test_view}"][te])[:, 1]
        block = exp.report_block(wd, parts["test"], s_te, thr)
        block["fitted_on"], block["scored_on"] = fit_view, test_view
        out.setdefault("probe_codec_swap", {})[f"{fit_view}_to_{test_view}"] = block
        base = out["probe"][fit_view]["overall"]
        r = block["overall"]
        print(f"  probe_codec_swap/{fit_view}->{test_view}  "
              f"spec {base['specificity']:.4f} -> {r['specificity']:.4f}  "
              f"TPR {base['recall']:.4f} -> {r['recall']:.4f}", flush=True)


def exp_zero_shot(wd, parts, exp, args, out) -> None:
    """The released weights, untouched, on our data."""
    emb = embeddings(wd, args)
    y = wd.label
    idx_dv, idx_te = np.flatnonzero(parts["dev"]), np.flatnonzero(parts["test"])
    for view in VIEWS:
        p_ai = aasist.p_ai_from_logits(emb[f"L_{view}"])
        s_dev, s_te = p_ai[idx_dv], p_ai[idx_te]
        thr = metrics.select_threshold(y[idx_dv], s_dev)
        block = exp.report_block(wd, parts["test"], s_te, thr)
        block["threshold_source"] = "dev"
        block["weights"] = "released ASVspoof-LA, not fine-tuned"
        block["n_parameters"] = 297_866
        out.setdefault("zero_shot", {})[view] = block
        r = block["overall"]
        print(f"  zero_shot/{view:8s} acc {r['accuracy']:.4f}  "
              f"TPR {r['recall']:.4f}  spec {r['specificity']:.4f}  "
              f"AUC {r['auc']:.4f}", flush=True)


def _fit(wd, parts, args, view, *, pretrained=True):
    W = wd.view(view)
    print(f"  fitting {view} ({'pretrained' if pretrained else 'scratch'})",
          flush=True)
    return W, train_view(W, wd.label, parts, pretrained=pretrained,
                         epochs=args.epochs, batch=args.batch, lr=args.lr,
                         device=args.device, seed=SEED)


def exp_finetuned(wd, parts, exp, args, out) -> None:
    """Fine-tuned per view, plus the codec swap in both directions."""
    y = wd.label
    idx_dv, idx_te = np.flatnonzero(parts["dev"]), np.flatnonzero(parts["test"])
    fitted = {}
    for view in VIEWS:
        _, (s_dev, s_te, n_params, score) = _fit(wd, parts, args, view)
        thr = metrics.select_threshold(y[idx_dv], s_dev)
        block = exp.report_block(wd, parts["test"], s_te, thr)
        block["threshold_source"] = "dev"
        block["n_parameters"] = n_params
        block["epochs"] = args.epochs
        out.setdefault("finetuned", {})[view] = block
        fitted[view] = (score, thr)
        r = block["overall"]
        print(f"  finetuned/{view:8s} acc {r['accuracy']:.4f}  "
              f"TPR {r['recall']:.4f}  spec {r['specificity']:.4f}  "
              f"AUC {r['auc']:.4f}", flush=True)

    for fit_view, test_view in (("match16", "alt16"), ("alt16", "match16")):
        if fit_view not in fitted:
            continue
        score, thr = fitted[fit_view]
        W_other = wd.view(test_view)
        s_te = score(idx_te, W_other)
        block = exp.report_block(wd, parts["test"], s_te, thr)
        block["fitted_on"] = fit_view
        block["scored_on"] = test_view
        out.setdefault("codec_swap", {})[f"{fit_view}_to_{test_view}"] = block
        r = block["overall"]
        base = out["finetuned"][fit_view]["overall"]
        print(f"  codec_swap/{fit_view}->{test_view}  "
              f"spec {base['specificity']:.4f} -> {r['specificity']:.4f}  "
              f"TPR {base['recall']:.4f} -> {r['recall']:.4f}", flush=True)


def exp_scratch(wd, parts, exp, args, out) -> None:
    """Same architecture, no ASVspoof pretraining."""
    y = wd.label
    idx_dv = np.flatnonzero(parts["dev"])
    _, (s_dev, s_te, n_params, _) = _fit(wd, parts, args, "match16",
                                         pretrained=False)
    thr = metrics.select_threshold(y[idx_dv], s_dev)
    block = exp.report_block(wd, parts["test"], s_te, thr)
    block["weights"] = "random initialisation"
    block["n_parameters"] = n_params
    block["epochs"] = args.epochs
    out.setdefault("scratch", {})["match16"] = block
    r = block["overall"]
    print(f"  scratch/match16  acc {r['accuracy']:.4f}  TPR {r['recall']:.4f}  "
          f"spec {r['specificity']:.4f}  AUC {r['auc']:.4f}", flush=True)


def exp_heldout(wd, parts, exp, args, out) -> None:
    """Generators in no training split, with the channel held constant."""
    y = wd.label
    idx_dv = np.flatnonzero(parts["dev"])
    W, (s_dev, _, _, score) = _fit(wd, parts, args, "match16")
    thr = metrics.select_threshold(y[idx_dv], s_dev)
    held = (wd.label == 1) & (wd.split_hint == "heldout")
    for gen in sorted(set(wd.generator[held].tolist())):
        rows = np.flatnonzero(held & (wd.generator == gen))
        if not len(rows):
            continue
        s = score(rows, W)
        hit = int((s >= thr).sum())
        lo, hi = metrics.wilson_interval(hit, len(rows))
        out.setdefault("heldout", {}).setdefault("match16", {})[gen] = {
            "n": len(rows), "tpr": hit / len(rows), "ci": [lo, hi],
        }
        print(f"  heldout/match16  {gen:20s} TPR {hit / len(rows):.3f} "
              f"[{lo:.3f}, {hi:.3f}]  n={len(rows)}", flush=True)


def exp_crossdata(wd, parts, exp, args, out) -> None:
    """A second AI class, with the generator fixed and the codec moving.

    Every result in this paper that separates the codec from the generator
    does it by re-encoding the *bona-fide* side, which leaves one objection
    standing: the synthetic side never moves, so a sceptic can say the
    manipulation only ever told us about human recordings. FakeMusicCaps
    closes that. Its clips are AI-generated, at the same 16 kHz as the SONICS
    class, and distributed uncompressed -- so the protocol's own MP3 round
    trip changes the codec of synthetic audio with the generator held exactly
    fixed. The raw and matched views differ in nothing else.

    There is no bona-fide audio in this measurement and no partition: these
    clips are in no training, dev or test fold, so what is reported is the
    true positive rate of a model fitted elsewhere, on audio it has never
    seen, from generators it has never seen.

    Read it as follows. A detector reading the generator should score the two
    views alike, because the generator is the same. A detector reading the
    codec should score the matched view far higher than the raw one.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    fmc = np.flatnonzero(wd.corpus == "fakemusiccaps")
    if not len(fmc):
        print("  no fakemusiccaps clips in the cache; "
              "run 09_build_waveforms.py --only fakemusiccaps")
        return
    for name, mask in parts.items():
        overlap = int(mask[fmc].sum())
        if overlap:
            raise SystemExit(
                f"{overlap} FakeMusicCaps clip(s) landed in the {name} fold; "
                f"this corpus must be in no fold at all, so the partition or "
                f"the split hint is wrong")

    emb = embeddings(wd, args)
    y = wd.label
    tr = np.flatnonzero(parts["train"])
    dv = np.flatnonzero(parts["dev"])

    # The same probe exp_probe fits on the matched view, refitted here rather
    # than passed between experiments so that each one can be run alone.
    H = emb["H_match16"]
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, random_state=SEED))
    clf.fit(H[tr], y[tr])
    thr = metrics.select_threshold(y[dv], clf.predict_proba(H[dv])[:, 1])

    gens = sorted(set(wd.generator[fmc].tolist()))
    for view in VIEWS:
        s = clf.predict_proba(emb[f"H_{view}"][fmc])[:, 1]
        hit = int((s >= thr).sum())
        lo, hi = metrics.wilson_interval(hit, len(fmc))
        block = {"n": len(fmc), "tpr": hit / len(fmc), "ci": [lo, hi],
                 "fitted_on": "match16", "threshold_source": "dev",
                 "by_generator": {}}
        for gen in gens:
            rows = np.flatnonzero((wd.corpus == "fakemusiccaps")
                                  & (wd.generator == gen))
            sg = clf.predict_proba(emb[f"H_{view}"][rows])[:, 1]
            h = int((sg >= thr).sum())
            g_lo, g_hi = metrics.wilson_interval(h, len(rows))
            block["by_generator"][gen] = {
                "n": len(rows), "tpr": h / len(rows), "ci": [g_lo, g_hi]}
        out.setdefault("crossdata_probe", {})[view] = block
        print(f"  crossdata_probe/{view:8s} TPR {hit / len(fmc):.4f} "
              f"({lo:.4f}--{hi:.4f})  n={len(fmc)}", flush=True)

    # The released weights, for free: their own threshold comes from dev on
    # the same cached logits exp_zero_shot uses.
    s_dev = aasist.p_ai_from_logits(emb["L_match16"][dv])
    thr0 = metrics.select_threshold(y[dv], s_dev)
    for view in VIEWS:
        s = aasist.p_ai_from_logits(emb[f"L_{view}"][fmc])
        hit = int((s >= thr0).sum())
        lo, hi = metrics.wilson_interval(hit, len(fmc))
        out.setdefault("crossdata_zero_shot", {})[view] = {
            "n": len(fmc), "tpr": hit / len(fmc), "ci": [lo, hi],
            "threshold_source": "dev"}
        print(f"  crossdata_zero_shot/{view:8s} TPR {hit / len(fmc):.4f} "
              f"({lo:.4f}--{hi:.4f})", flush=True)


EXPERIMENTS = {
    "embed": exp_embed,
    "zero_shot": exp_zero_shot,
    "probe": exp_probe,
    "crossdata": exp_crossdata,
    "finetuned": exp_finetuned,
    "scratch": exp_scratch,
    "heldout": exp_heldout,
}


def pick_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None,
                    help="comma-separated: " + ",".join(EXPERIMENTS))
    # The value used is recorded in the results file beside every fine-tuned
    # number, because three epochs is a budget rather than a convergence
    # criterion and a reader should not have to take it on trust.
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--embed-batch", type=int, default=64,
                    help="batch for the frozen forward pass")
    ap.add_argument("--batch", type=int, default=24)      # AASIST's own default
    ap.add_argument("--lr", type=float, default=1e-4)     # AASIST's own default
    ap.add_argument("--device", default=None)
    ap.add_argument("--waveforms", type=pathlib.Path, default=WAVEFORMS)
    ap.add_argument("--embed-cache", type=pathlib.Path, default=EMBED_CACHE,
                    help="where the frozen-encoder outputs are kept; a pilot "
                         "run should write its own rather than shadow the real "
                         "one, which is keyed by clip id and would otherwise "
                         "be recomputed on the next full run")
    ap.add_argument("--out", type=pathlib.Path, default=RESULTS / "aasist.json")
    args = ap.parse_args()

    args.device = pick_device(args.device)
    exp = _experiments_module()
    wd = WaveData(args.waveforms)
    print(f"{wd.n} clips, window {wd.meta['nb_samp']} samples at "
          f"{wd.meta['sample_rate']} Hz, device {args.device}")
    parts = partition_for(wd, exp)
    print(f"  train {parts['train'].sum()} dev {parts['dev'].sum()} "
          f"test {parts['test'].sum()}")

    root = aasist.require_checkout()
    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "device": args.device,
        "implementation": {
            "source": aasist.REPO_URL,
            "commit": aasist.PINNED_COMMIT,
            "weights_sha256": aasist.WEIGHT_SHA256["AASIST.pth"],
            "checkout": str(root.relative_to(ROOT)),
        },
        "window": {"nb_samp": aasist.NB_SAMP, "sample_rate": aasist.SAMPLE_RATE},
        "cache_meta": wd.meta,
        "optimiser": {"name": "adam", "lr": args.lr, "weight_decay": 1e-4,
                      "schedule": "cosine", "eta_min": 5e-6,
                      "batch": args.batch, "epochs": args.epochs},
        "partition": {p: int(parts[p].sum()) for p in parts},
    }

    chosen = args.only.split(",") if args.only else list(EXPERIMENTS)
    unknown = [k for k in chosen if k not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiment(s) {unknown}; "
                         f"choose from {', '.join(EXPERIMENTS)}")
    announced = []

    def flush() -> None:
        """Write what has been measured so far, after every experiment.

        Not once at the end. Fine-tuning one view is around two hours here,
        and the first attempt at this run lost five of them because the
        machine went to sleep with everything still in memory. A result that
        exists for two hours and then does not is worse than a slow one.

        Writing repeatedly is safe because of the merge below, which is the
        same mechanism a partial run already needed: each write re-reads the
        file, checks that it agrees about the seed, the partition, the cache
        and the checkout, and adds to it rather than replacing it. The
        alternative -- overwriting measurements that cost an hour of training
        each because this invocation did not recompute them -- is the thing
        being guarded against, and it does not become acceptable just because
        the run is still going.
        """
        nonlocal out
        if args.only and args.out.exists():
            prior = json.loads(args.out.read_text())
            shared = ("seed", "partition", "cache_meta", "implementation")
            mismatch = [k for k in shared if prior.get(k) != out.get(k)]
            if mismatch:
                raise SystemExit(
                    f"{args.out} was produced under a different setup "
                    f"({', '.join(mismatch)} differ). Re-run without --only.")
            kept = [k for k in prior if k not in out]
            merged = dict(prior)
            merged.update(out)
            out = merged
            if kept and not announced:
                print(f"  kept from the previous run: {', '.join(kept)}")
                announced.append(True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for key in chosen:
        print(f"\n[{key}]", flush=True)
        EXPERIMENTS[key](wd, parts, exp, args, out)
        flush()
        print(f"  wrote {args.out.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
