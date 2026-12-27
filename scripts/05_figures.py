#!/usr/bin/env python3
"""
Figures, generated from the same JSON the tables come from.

Every figure here reads ``results/``. None of them loads the feature
directory and none of them fits a model: ``channel`` and ``roc`` used to do
both, which meant a clone of this repository -- where the 656 MiB of features
is not distributed -- could not redraw them, and the AUC in the ROC legend was
a second, unaudited copy of a number the tables already report. The per-clip
values and the curve are measured in 02_experiments.py and written to
``results/figure_data.json``.

``mergen_v2_confusion_matrix.png`` and ``mergen_v2_auc.png`` describe a
protocol that no longer exists. They must not be reused; these replace
them.

Five figures, each carrying one claim:

1. ``channel`` -- the confound, as a picture. Where the energy stops, per
   corpus, before and after the control. This is the figure that makes the
   methodological argument without a word of text.
2. ``shortcut`` -- seven channel descriptors against the full 32-feature
   model, on both views. In the published protocol the channel descriptors
   *win*, which is the finding.
3. ``roc`` -- ROC on both views, with the operating point marked.
4. ``heldout`` -- per-generator TPR for generators never trained on, with
   Wilson intervals, channel held constant.
5. ``importance`` -- what the model leans on, before and after the control.
6. ``representations`` -- specificity for three representations across three
   views. Specificity rather than accuracy because the codec-swapped view
   leaves the positive rows byte-identical, so TPR there is the same number
   twice and only specificity can carry information. It is also the quantity
   that decides whether a deployed detector accuses human musicians.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "results" / "numbers.json"
CNN = ROOT / "results" / "cnn.json"
FIGURE_DATA = ROOT / "results" / "figure_data.json"
OUT = ROOT / "tex" / "figures"

# A print-safe, colour-blind-safe set. Greys carry the "as published" series
# and colour carries the controlled one, so the contrast survives a mono
# printer -- which is still how many readers read a PDF.
C_RAW, C_MATCH = "#4D4D4D", "#1B6CA8"
C_AI, C_MUSIC, C_SPEECH, C_78 = "#C0392B", "#1B6CA8", "#117A65", "#B9770E"

# Three categorical series need to stay apart for a colour-blind reader, which
# the greys above do not do once there are three of them. These three were
# checked rather than chosen by eye: worst adjacent pair is deutan dE 9.3,
# normal-vision 23.8, all inside the lightness band and above the chroma
# floor. Hatching and direct labels carry the same distinction again, so the
# figure still reads on a monochrome printer.
C_REPS = ("#3182CE", "#DD6B20", "#38A169")
H_REPS = ("", "///", "...")

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, out: pathlib.Path, name: str) -> list[pathlib.Path]:
    """Vector for the paper, raster for everything else.

    The PDF backend stamps the wall-clock time into ``/CreationDate``, so two
    runs of this script over identical data produced files that differed in
    nothing else. Committed figures then showed up as modified after every
    build, which trains a reader to ignore the diff on exactly the files whose
    content should be checked. ``CreationDate: None`` omits the field; the
    remaining ``/Producer`` records the matplotlib version, which is pinned in
    requirements.txt and is worth keeping. The PNG backend writes no date and
    needs nothing here.
    """
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, **({"metadata": {"CreationDate": None}}
                          if ext == "pdf" else {}))
        paths.append(p)
    plt.close(fig)
    return paths


def load_figure_data(path: pathlib.Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; it is written by scripts/02_experiments.py, "
            "which the Makefile runs before this script")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------

def fig_channel(fd: dict, out: pathlib.Path):
    """Where the spectrum ends, per corpus, before and after the control."""
    groups = [
        ("AI music", C_AI),
        ("GTZAN", C_MUSIC),
        ("78 RPM", C_78),
        ("speech", C_SPEECH),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
    floor = 1e-9
    for ax, view, title in zip(axes, ("raw44", "match16"),
                               ("as published", "channel-matched")):
        for k, (name, colour) in enumerate(groups):
            v = np.clip(np.asarray(fd["channel"][name][view], float),
                        floor, None)
            parts = ax.violinplot([np.log10(v)], positions=[k], widths=0.75,
                                  showextrema=False, showmedians=True)
            for body in parts["bodies"]:
                body.set_facecolor(colour)
                body.set_alpha(0.55)
                body.set_edgecolor("none")
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(1.0)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], rotation=20, ha="right")
        ax.set_title(title)
        ax.axhline(np.log10(floor), color="0.8", lw=0.6, zorder=0)
    axes[0].set_ylabel(r"$\log_{10}$ energy above 8 kHz")
    # The three bona-fide corpora are human; only the first group is AI.
    axes[0].annotate("human material", xy=(2.0, 0.4), ha="center", fontsize=8,
                     color="0.35")
    fig.suptitle("Energy above the AI class's Nyquist frequency "
                 "(8 kHz): before and after the control", y=1.04)
    return save(fig, out, "channel")


def fig_shortcut(d: dict, out: pathlib.Path):
    """Seven channel descriptors against the full 32-feature model."""
    views = ("raw44", "match16")
    labels = ("as published\n(44.1 kHz)", "channel-matched\n(16 kHz)")
    chan = [100 * d["band"][v]["without_nyquist"]["all"]["accuracy"] for v in views]
    best = []
    for v in views:
        best.append(100 * max(b["overall"]["accuracy"]
                              for b in d["main"][v].values()))

    x = np.arange(len(views))
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    ax.bar(x - 0.19, chan, 0.36, label="7 channel descriptors",
           color=C_RAW, alpha=0.85)
    ax.bar(x + 0.19, best, 0.36, label="32 features, best model",
           color=C_MATCH, alpha=0.9)
    for xi, (a, b) in enumerate(zip(chan, best)):
        ax.text(xi - 0.19, a + 0.6, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b + 0.6, f"{b:.1f}", ha="center", fontsize=8)
        delta = b - a
        ax.annotate(f"{delta:+.1f} pts", (xi, max(a, b) + 3.4),
                    ha="center", fontsize=8,
                    color="#117A65" if delta > 0 else "#C0392B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("test accuracy (\\%)" if plt.rcParams["text.usetex"]
                  else "test accuracy (%)")
    ax.set_ylim(60, 108)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("What the features add over the channel")
    return save(fig, out, "shortcut")



def fig_representations(d: dict, c: dict | None, out: pathlib.Path):
    """Specificity for three representations as the channel is controlled.

    Three views on the x axis, in the order the argument is made: the protocol
    as published, the encoding-matched control, and the codec swap that tests
    whether the control was enough. The channel-descriptor series has no
    codec-swapped value -- there is nothing to swap in a model that was never
    given the codec -- and the gap is left visibly empty rather than filled
    with a zero.
    """
    views = ("raw44", "match16", "alt16")
    labels = ("as published\n(44.1 kHz)", "channel-matched\n(16 kHz, MP3)",
              "codec-swapped\n(16 kHz, Vorbis)")

    def spec(blk):
        if not blk:
            return None
        o = blk.get("overall", blk)
        return 100 * o["specificity"] if "specificity" in o else None

    swap_feat = d.get("codec_swap", {}).get("match16_to_alt16", {})
    series = [
        ("7 channel descriptors", [
            spec(d["band"]["raw44"]["without_nyquist"]["all"]),
            spec(d["band"]["match16"]["without_nyquist"]["all"]),
            None,
        ]),
        ("32 features, gradient boosting", [
            spec(d["main"]["raw44"]["GradientBoosting"]),
            spec(d["main"]["match16"]["GradientBoosting"]),
            spec(swap_feat.get("swapped_codec")),
        ]),
    ]
    if c:
        series.append(("64-band log-mel CNN", [
            spec(c.get("raw44")),
            spec(c.get("match16")),
            spec(c.get("codec_swap", {}).get("swapped_codec")),
        ]))

    x = np.arange(len(views))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for i, (name, vals) in enumerate(series):
        off = (i - (len(series) - 1) / 2) * width
        xs = [xi + off for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.bar(xs, ys, width * 0.88, label=name, color=C_REPS[i],
               hatch=H_REPS[i], edgecolor="white", linewidth=0.8)
        for xi, v in zip(xs, ys):
            ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5)
    # the empty cell, named rather than left to be guessed at
    missing = [xi + (0 - (len(series) - 1) / 2) * width
               for xi, v in zip(x, series[0][1]) if v is None]
    for xi in missing:
        ax.text(xi, 2, "n/a", ha="center", fontsize=7, color="#6B6B6B",
                rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("specificity on bona-fide audio (\\%)"
                  if plt.rcParams["text.usetex"]
                  else "specificity on bona-fide audio (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.axhline(100, color="#D5D5D5", lw=0.7, zorder=0)
    # above the axes, not inside: the bars reach the baseline in every group,
    # so there is no interior space a legend can occupy without covering data
    ax.legend(frameon=False, ncol=3, fontsize=7.5, loc="lower left",
              bbox_to_anchor=(-0.02, 1.01), handlelength=1.4,
              columnspacing=1.2, handletextpad=0.5)
    return save(fig, out, "representations")


def fig_roc(fd: dict, out: pathlib.Path):
    """The random forest's ROC on both views, as measured, not as refitted."""
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    for view, colour, style in (("raw44", C_RAW, "--"),
                                ("match16", C_MATCH, "-")):
        r = fd["roc"][view]
        ax.plot(r["fpr"], r["tpr"], style, color=colour, lw=1.4,
                label=f"{view} (AUC {r['auc']:.4f})")
        ax.plot([r["operating_point"]["fpr"]], [r["operating_point"]["tpr"]],
                "o", color=colour, ms=4.5,
                markeredgecolor="white", markeredgewidth=0.7)
    ax.plot([0, 1], [0, 1], ":", color="0.75", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(-0.01, 0.45)
    ax.set_ylim(0.5, 1.005)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Random forest, both views\n(marker: dev-selected threshold)")
    return save(fig, out, "roc")


def fig_heldout(d: dict, c: dict | None, out: pathlib.Path):
    """Unseen generators, channel held constant, one bar per representation.

    Only the controlled view is drawn. The uncontrolled numbers are in the
    table, and putting them here as well would invite the comparison the
    paper spends its length arguing against. Colour follows the
    representation, exactly as in the specificity figure, so a reader who has
    seen one figure can read this one without the legend.
    """
    held = d.get("heldout")
    if not held or "match16" not in held:
        return []
    gens = sorted(held["match16"]["per_generator"])
    x = np.arange(len(gens))

    series = [("32 features, gradient boosting", C_REPS[1], H_REPS[1],
               held["match16"]["per_generator"])]
    if c and c.get("heldout", {}).get("match16"):
        series.append(("64-band log-mel CNN", C_REPS[2], H_REPS[2],
                       c["heldout"]["match16"]["per_generator"]))

    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for i, (label, colour, hatch, per_gen) in enumerate(series):
        off = (i - (len(series) - 1) / 2) * width
        vals = [100 * per_gen[g]["tpr"] for g in gens]
        err = np.array([[100 * (per_gen[g]["tpr"] - per_gen[g]["ci"][0])
                         for g in gens],
                        [100 * (per_gen[g]["ci"][1] - per_gen[g]["tpr"])
                         for g in gens]])
        ax.bar(x + off, vals, width * 0.88, yerr=err, capsize=2.5,
               label=label, color=colour, hatch=hatch, edgecolor="white",
               linewidth=0.8, error_kw={"lw": 0.8, "ecolor": "0.25"})

    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("chirp", "Suno\nchirp").replace("udio", "Udio\nudio")
                        for g in gens], fontsize=7.5)
    ax.set_ylabel("true positive rate (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    # The meaningful reference is not "chance" -- these sets are positives
    # only, so a classifier that says "AI" to everything scores 100 and there
    # is no chance level to draw. The reference is what the same model reaches
    # on the generators it was trained on, under the same control.
    # The two reference rates are named in the legend rather than written
    # beside their lines. Floating labels collided with the bars at every
    # position tried, and a legend entry cannot collide with anything.
    ref = 100 * d["main"]["match16"]["GradientBoosting"]["overall"]["recall"]
    ax.axhline(ref, color=C_REPS[1], lw=0.9, ls="--", alpha=0.75,
               label=f"features, trained-on generators ({ref:.1f}\%)"
               if plt.rcParams["text.usetex"]
               else f"features, trained-on generators ({ref:.1f}%)")
    if len(series) > 1:
        ref2 = 100 * c["match16"]["overall"]["recall"]
        ax.axhline(ref2, color=C_REPS[2], lw=0.9, ls=":", alpha=0.9,
                   label=f"CNN, trained-on generators ({ref2:.1f}\%)"
                   if plt.rcParams["text.usetex"]
                   else f"CNN, trained-on generators ({ref2:.1f}%)")
    ax.legend(frameon=False, ncol=2, fontsize=7, loc="lower left",
              bbox_to_anchor=(-0.02, 1.01), handlelength=1.8,
              columnspacing=1.0, handletextpad=0.5)
    return save(fig, out, "heldout")


def fig_importance(d: dict, out: pathlib.Path, top: int = 10):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, view, colour, title in ((axes[0], "raw44", C_RAW, "as published"),
                                    (axes[1], "match16", C_MATCH,
                                     "channel-matched")):
        rows = d["importance"][view][:top][::-1]
        names = [r["feature"] for r in rows]
        vals = [r["mean"] for r in rows]
        errs = [r["std"] for r in rows]
        ax.barh(range(len(rows)), vals, xerr=errs, color=colour, alpha=0.88,
                error_kw={"lw": 0.7, "ecolor": "0.3"})
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlabel("mean decrease in accuracy")
        ax.set_title(title)
    fig.suptitle("Permutation importance, development partition", y=1.03)
    return save(fig, out, "importance")


def _shown(p: pathlib.Path) -> str:
    """A path to print: relative to the project when it is inside it.

    --out can point anywhere, and a side-by-side run into /tmp used to crash
    here on the final progress line, after all the work was already done.
    """
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--numbers", type=pathlib.Path, default=NUMBERS)
    ap.add_argument("--cnn", type=pathlib.Path, default=CNN)
    ap.add_argument("--figure-data", type=pathlib.Path, default=FIGURE_DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    d = json.loads(args.numbers.read_text())
    c = json.loads(args.cnn.read_text()) if args.cnn.exists() else None
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(args.only.split(",")) if args.only else None
    written: list[pathlib.Path] = []

    fd = None
    if want is None or {"channel", "roc"} & want:
        fd = load_figure_data(args.figure_data)

    if want is None or "channel" in want:
        written += fig_channel(fd, args.out)
    if want is None or "shortcut" in want:
        written += fig_shortcut(d, args.out)
    if want is None or "roc" in want:
        written += fig_roc(fd, args.out)
    if want is None or "heldout" in want:
        written += fig_heldout(d, c, args.out)
    if want is None or "importance" in want:
        written += fig_importance(d, args.out)
    if want is None or "representations" in want:
        written += fig_representations(d, c, args.out)

    for p in written:
        print(f"  {_shown(p)}  {p.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
