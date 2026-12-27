#!/usr/bin/env python3
"""
A learned baseline, to answer the strongest objection to this paper.

The objection is obvious and fair: thirty-two hand-crafted psycho-acoustic
descriptors are a weak representation, so finding that they rest on the
recording channel says little about detection in general. A convolutional
network on spectrograms, the argument goes, would learn the generator's
actual artifacts and would not need the shortcut.

This script tests that. The same clips, the same partition, the same views --
but the input is a 64-band log-mel spectrogram and the model is a small
convolutional network trained from scratch.

The network does not behave like the feature-based models, and that is why the
third view matters. It stays near-perfect under the encoding-matched control,
which on its own would read as good news for detection. But a matched channel
is still a channel: the bona-fide side carries LAME at a calibrated quality
and the AI side carries the generator's own encoder, and a convolutional model
is exactly the kind of model that can tell two encoders apart. So the network
is also scored on ``alt16``, where the bona-fide side went through Ogg Vorbis
at the same bit rate and the AI rows are byte-identical to ``match16``. TPR
cannot move between those two; only specificity can, and what it does there
decides whether the controlled number was about generators at all.

The held-out generators are scored too, for the same reason and in the same
pass: they share the training material's channel exactly and differ only in
which model produced them.

Last, the network is asked to tell Suno from Udio with no bona-fide audio in
the problem at all. AI audio can never be obtained before its generator's
encoder touched it, so in any comparison against bona-fide material "carries a
generator's encoder" and "carries some other codec" stay confounded no matter
how carefully the other side is matched. A Suno-versus-Udio problem has no
other side, so that confound cannot be in it. It is not channel-free -- the
two generators band-limit differently, and the channel probe reaches 83.4% on
it -- but it is the one problem here in which no choice we made about corpora
can account for the answer.

Two deliberate choices:

* **Trained from scratch, not fine-tuned from a pretrained front end.**
  A pretrained speech model carries its own corpus biases into the comparison
  and would make the result harder, not easier, to interpret. A small network
  trained on these splits isolates the question.
* **Mel bands span each view's own full band.** Up to 22.05 kHz for the
  uncontrolled view, up to 8 kHz for the controlled one. Forcing a common
  ceiling would remove the confound by construction and quietly answer the
  question in advance.

The network is deliberately small -- 72,081 parameters for a training set of
roughly 4,000 clips. A larger one would measure overfitting rather than the
question, and the point of the baseline is to be a floor the argument has to
clear, not a competitive detector.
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

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from mergen import metrics  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEED = 20261119
VIEWS = ("raw44", "match16")
# scored with the match16 model but never fitted on: see the module docstring
SWAP_VIEW = "alt16"


def load_mels():
    """Stack the spectrograms in the same order 02_experiments uses."""
    from importlib import import_module

    exp = import_module("02_experiments")
    data = exp.Data()
    files = sorted((ROOT / "data" / "features_v3").glob("*.npz"))
    parts = [np.load(f, allow_pickle=False) for f in files]
    if "M_raw44" not in parts[0]:
        raise SystemExit(
            "feature files carry no spectrograms; re-run 01_build_features.py "
            "after the log-mel patch")
    mels = {
        "raw44": np.concatenate([p["M_raw44"] for p in parts]),
        "match16": np.concatenate([p["M_match16"] for p in parts]),
    }
    if all("M_alt16" in p for p in parts):
        mels[SWAP_VIEW] = np.concatenate([p["M_alt16"] for p in parts])
    return data, exp.partition(data), mels


def build_net(n_mels: int, seed: int = SEED):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    def block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(1, 16), block(16, 32), block(32, 64),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.3), nn.Linear(64, 1),
    )


def train_view(X, y, parts, *, epochs: int, batch: int, lr: float,
               device: str, seed: int = SEED):
    import torch
    import torch.nn as nn

    net = build_net(X.shape[1], seed).to(device)
    n_params = sum(p.numel() for p in net.parameters())

    # Normalisation statistics come from the training fold only. Computing
    # them over the whole array is the same leak as fitting a scaler before
    # splitting, and it is just as easy to do by accident.
    # dtype=np.float64 is not optional: the spectrograms are stored as
    # float16 and numpy accumulates a reduction in the array's own dtype, so
    # summing several million of them saturates to inf, mu and sd come back
    # nan, every input becomes nan, and the network trains to a constant while
    # reporting a perfectly plausible AUC of 0.5.
    tr = parts["train"]
    mu = float(X[tr].mean(dtype=np.float64))
    sd = float(X[tr].std(dtype=np.float64)) or 1.0
    if not (np.isfinite(mu) and np.isfinite(sd)):
        raise SystemExit(f"non-finite normalisation statistics: mu={mu}, sd={sd}")

    def tensor(mask):
        a = (X[mask].astype(np.float32) - mu) / sd
        return (torch.from_numpy(a).unsqueeze(1),
                torch.from_numpy(y[mask].astype(np.float32)))

    Xtr, ytr = tensor(parts["train"])
    Xdv, ydv = tensor(parts["dev"])
    Xte, _ = tensor(parts["test"])

    # The bona-fide class outnumbers the AI class roughly two to one; without
    # this the network can reach a respectable accuracy by ignoring the
    # positives, which would make the comparison meaningless.
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    g = torch.Generator().manual_seed(seed)
    best_state, best_auc = None, -1.0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(net(xb).squeeze(1), yb).backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            s = torch.sigmoid(net(Xdv.to(device)).squeeze(1)).cpu().numpy()
        auc = metrics.auc_score(ydv.numpy().astype(int), s)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print(f"    epoch {ep + 1:2d}/{epochs}  dev AUC {auc:.4f}"
              f"{'  *' if auc == best_auc else ''}", flush=True)

    net.load_state_dict(best_state)
    net.eval()

    def score(arr: np.ndarray) -> np.ndarray:
        """Score an arbitrary set with the training fold's own statistics.

        Batched because the whole test set at 64x313 does not fit comfortably
        in unified memory alongside the training tensors, and a single forward
        pass over all of it is what made an earlier version swap.
        """
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 256):
                a = (arr[i:i + 256].astype(np.float32) - mu) / sd
                xb = torch.from_numpy(a).unsqueeze(1).to(device)
                outs.append(torch.sigmoid(net(xb).squeeze(1)).cpu().numpy())
        return (np.concatenate(outs) if outs
                else np.zeros(0, dtype=np.float32))

    with torch.no_grad():
        s_dev = torch.sigmoid(net(Xdv.to(device)).squeeze(1)).cpu().numpy()
        s_te = torch.sigmoid(net(Xte.to(device)).squeeze(1)).cpu().numpy()
    return s_dev, s_te, n_params, score


def train_generator_id(mels, data, parts, args, device, out):
    """Suno against Udio: the same network, no bona-fide audio in the problem."""
    pair = ("chirp-v3", "udio-120s")
    ai = (data.label == 1) & np.isin(data.generator, list(pair))
    y = (data.generator == pair[1]).astype(int)
    sub = {k: parts[k] & ai for k in ("train", "dev", "test")}
    if min(m.sum() for m in sub.values()) == 0:
        return
    for view in VIEWS:
        s_dev, s_te, _, _ = train_view(
            mels[view], y, sub, epochs=args.epochs, batch=args.batch,
            lr=args.lr, device=device)
        thr = metrics.select_threshold(y[sub["dev"]], s_dev)
        rep = metrics.evaluate(y[sub["test"]], s_te, threshold=thr)
        out.setdefault("generator_id", {})[view] = {
            "classes": list(pair),
            "n_train": int(sub["train"].sum()),
            "n_test": int(sub["test"].sum()),
            "cnn": rep.as_dict(),
        }
        print(f"  genid/{view:8s} CNN acc {rep.accuracy:.4f} "
              f"AUC {rep.auc:.4f}  n={int(sub['test'].sum())}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=pathlib.Path, default=RESULTS / "cnn.json")
    args = ap.parse_args()

    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    data, parts, mels = load_mels()
    from importlib import import_module
    exp = import_module("02_experiments")
    y = data.label

    out = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED,
           "device": device, "epochs": args.epochs, "batch": args.batch,
           "lr": args.lr, "input": list(mels["raw44"].shape[1:])}

    for view in VIEWS:
        print(f"[{view}]", flush=True)
        t0 = time.time()
        s_dev, s_te, n_params, score = train_view(
            mels[view], y, parts, epochs=args.epochs, batch=args.batch,
            lr=args.lr, device=device)
        thr = metrics.select_threshold(y[parts["dev"]], s_dev)
        block = exp.report_block(data, parts["test"], s_te, thr)
        block["n_parameters"] = int(n_params)
        block["train_seconds"] = round(time.time() - t0, 1)
        block["threshold"] = float(thr)
        out[view] = block
        r = block["overall"]
        print(f"  CNN/{view:8s} acc {r['accuracy']:.4f}  TPR {r['recall']:.4f}"
              f"  spec {r['specificity']:.4f}  AUC {r['auc']:.4f}", flush=True)

        # the codec swap, at the same operating point. Only the negative
        # class's encoder differs, so only specificity can move.
        if view == "match16" and SWAP_VIEW in mels:
            sw = exp.report_block(
                data, parts["test"], score(mels[SWAP_VIEW][parts["test"]]), thr)
            out["codec_swap"] = {
                "fit_view": view, "score_view": SWAP_VIEW,
                "same_codec": block, "swapped_codec": sw,
                "specificity_drop": (block["overall"]["specificity"]
                                     - sw["overall"]["specificity"]),
                "recall_drop": (block["overall"]["recall"]
                                - sw["overall"]["recall"]),
            }
            a = sw["overall"]
            print(f"  CNN/{SWAP_VIEW:8s} acc {a['accuracy']:.4f}  "
                  f"TPR {a['recall']:.4f}  spec {a['specificity']:.4f}  "
                  f"AUC {a['auc']:.4f}   (fitted on {view})", flush=True)

        # generators held out of the whole study, same channel as training
        held = data.split_hint == "heldout"
        if held.any():
            per_gen = {}
            for gen in sorted(set(data.generator[held].tolist())):
                m = held & (data.generator == gen)
                s = score(mels[view][m])
                hit = int((s >= thr).sum())
                lo, hi = metrics.wilson_interval(hit, len(s))
                per_gen[gen] = {"n": int(len(s)), "tpr": hit / len(s),
                                "ci": [lo, hi]}
                print(f"    heldout/{view:8s} {gen:20s} TPR {hit/len(s):.3f}"
                      f" [{lo:.3f}, {hi:.3f}]  n={len(s)}", flush=True)
            out.setdefault("heldout", {})[view] = {
                "per_generator": per_gen,
                "trained_on": ["chirp-v3", "udio-120s"],
            }

    print("[generator_id]", flush=True)
    train_generator_id(mels, data, parts, args, device, out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float),
                        encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
