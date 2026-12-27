#!/usr/bin/env python3
"""
Fail the build if a number in the manuscript cannot be traced to a measurement.

A number transcribed by hand into prose can drift from the measurement it
came from: an F1 beside a confusion matrix that implies a different one, an
EER beside a figure showing another, one model's Wilson interval beside
another model's point estimate. Each such mismatch is findable by a reader
with a calculator, so it is worth making impossible rather than catching by
eye.

Tables and figures are generated, so they cannot drift. Prose cannot be
generated, so this script checks it: every percentage, interval bound and
count in the .tex body must match a value derivable from
``results/numbers.json``, ``results/anfis.json``, ``results/cnn.json`` or
``results/aasist.json``, or be declared in ``ALLOWED`` below with a reason.

The check is deliberately blunt. It does not try to understand the sentence
a number sits in; it only asks whether that number exists in the results. A
number that is right for the wrong reason still passes, and that is the
accepted limit of a cheap check. What it catches is the failure that actually
happened: a figure typed from an older run, or carried across from a model it
does not belong to.

``results/figure_data.json`` is read by nothing here, on purpose. It holds
thousands of raw per-clip values so that the figures can be drawn without the
feature directory, and a pool that large would match almost any number by
coincidence -- which would leave the check passing while checking nothing.

Exit status 0 means every number was traced. Non-zero lists the ones that
were not, and the build should stop.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX = ROOT / "tex" / "mergen.tex"
NUMBERS = ROOT / "results" / "numbers.json"
ANFIS = ROOT / "results" / "anfis.json"
CNN = ROOT / "results" / "cnn.json"
AASIST = ROOT / "results" / "aasist.json"

TOLERANCE = 0.06          # printed to one decimal, so half a step plus slack
FINE_TOLERANCE = 0.0006   # ... but an AUC is printed to four


def tolerance_for(x: float) -> float:
    """Half a step at the precision a number of this size is printed to.

    One flat tolerance was wrong in a way that mattered. 0.06 is right for a
    percentage printed to one decimal and far too loose for an AUC: in a pool
    of three thousand values, every quantity in [0, 1] sits within 0.06 of
    several of them, so every AUC in the prose was passing this check without
    being checked -- which is how a stale 0.6865 survived a rewrite that moved
    the measurement to 0.6851.
    """
    return FINE_TOLERANCE if abs(x) < 2.0 else TOLERANCE

# Numbers that are not measurements. Each needs a reason, because an
# unexplained entry here is how a wrong number gets permanently excused.
ALLOWED: dict[float, str] = {
    32: "feature count, stated in the method",
    13: "MFCC count",
    85: "rolloff percentile",
    95: "confidence level and the 95% rolloff percentile",
    7: "number of channel descriptors",
    6: "effective band in kHz, and the 6 kHz band-ratio threshold",
    8: "Nyquist of the AI class in kHz, and the 8 kHz band-ratio threshold",
    11: "the 11 kHz band-ratio threshold",
    16: "sample rate in kHz",
    22.05: "GTZAN sample rate in kHz",
    48: "78 RPM distribution sample rate in kHz",
    5: "78 RPM effective bandwidth in kHz",
    10: "analysis window in seconds",
    24: "initial rule count",
    78: "78 RPM, a disc speed. It passed unnoticed for several runs by "
        "coincidentally matching a band-probe accuracy of 78.0, which is "
        "precisely the failure mode this check is blunt about",
    313: "log-mel frame count",
    2048: "FFT length",
    3: "convolutional block count",
    31: "archive size in GiB",
    403: "HTTP status code",
    83: "sample-rate precision reported by Cros Vila et al.",
    2021: "the edition year in the name of the ASVspoof 2021 challenge",
    20: "cross-dataset F1 degradation reported by SONICS",
    64: "cross-dataset F1 degradation reported by SONICS",
    0.32: "sibling-split accuracy delta, from results/sibling_leakage.txt",
    2024: "year", 2025: "year", 2026: "year", 1689: "EU regulation number",
    44.1: "GTZAN-era distribution sample rate in kHz",
    160: "AASIST's penultimate embedding dimension, fixed by the architecture",
    256: "the digest length in the name SHA-256, not a measurement",
    27605: "clip count of FakeMusicCaps, as its authors report it",
    130000: "song count of the Melody or Machine benchmark, as its authors "
            "report it",
    38: "78 RPM clips by which an unpinned rebuild of the waveform cache "
        "drifted from manifest/clips.jsonl; read from the build log, which is "
        "not a result file because the drift is a property of the archive on "
        "the day rather than of the pipeline. The pinned build drifts by 0, "
        "which results/waveform_cache.json records",
}


def harvest(obj, out: set[float], depth: int = 0) -> None:
    """Every number any table or figure could legitimately print."""
    if depth > 8:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            harvest(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            harvest(v, out, depth + 1)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        x = float(obj)
        out.add(x)
        out.add(round(x, 4))
        out.add(float(round(x)))        # a bit rate quoted without its decimal
        if 0.0 <= x <= 1.0:                     # proportions, as printed
            out.add(round(100 * x, 1))
            out.add(round(100 * x, 2))
            out.add(round(100 * (1 - x), 1))    # specificity from a rate
            out.add(round(100 * (1 - x), 2))


def derived_cnn(c: dict) -> set[float]:
    """Differences between representations and between the two codecs.

    The paper's argument is made of these gaps, so the prose has to be able to
    state them; harvesting the endpoints alone would force every comparison
    into a table and would make the sentences unreadable.
    """
    extra: set[float] = set()

    def acc(blk):
        return blk["overall"]["accuracy"] if blk else None

    pairs = []
    for view in ("raw44", "match16"):
        pairs.append(acc(c.get(view)))
    swap = c.get("codec_swap", {})
    if swap:
        for key in ("same_codec", "swapped_codec"):
            pairs.append(acc(swap.get(key)))
        for key in ("overall", "bona_fide_music", "bona_fide_speech"):
            a_, b_ = (swap.get("same_codec", {}).get(key),
                      swap.get("swapped_codec", {}).get(key))
            if not a_ or not b_:
                continue
            fa = a_.get("specificity", 1.0 - a_.get("rate", 0.0))
            fb = b_.get("specificity", 1.0 - b_.get("rate", 0.0))
            extra.add(round(100 * (fa - fb), 1))
            extra.add(round(100 * (fb - fa), 1))
    vals = [v for v in pairs if v is not None]
    for i, x in enumerate(vals):
        for y in vals[i + 1:]:
            extra.add(round(100 * (x - y), 1))
            extra.add(round(100 * (y - x), 1))
    return extra


def derived_aasist(k: dict) -> set[float]:
    """Gaps between the published detector's views and across the codec swap.

    Same reasoning as derived_cnn: the argument is made of the differences, so
    the prose has to be allowed to name them. Written over whatever modes the
    results file happens to carry, because a run that only did the frozen
    experiments should not make the audit fail on the sentences it supports.
    """
    extra: set[float] = set()

    def spec(blk):
        if not blk:
            return None
        o = blk.get("overall", {})
        return o.get("specificity")

    def acc(blk):
        return (blk or {}).get("overall", {}).get("accuracy")

    for mode in ("zero_shot", "probe", "finetuned", "scratch"):
        blocks = k.get(mode, {})
        for getter in (acc, spec):
            vals = [v for v in (getter(blocks.get(v)) for v in
                                ("raw16", "match16", "alt16")) if v is not None]
            for i, x in enumerate(vals):
                for y in vals[i + 1:]:
                    extra.add(round(100 * (x - y), 1))
                    extra.add(round(100 * (y - x), 1))

    # The cross-dataset claim is a difference between two views of the same
    # clips, pooled and per generator, so the prose has to be able to name it.
    for mode in ("crossdata_probe", "crossdata_zero_shot"):
        blocks = k.get(mode, {})
        views = [v for v in ("raw16", "match16", "alt16") if v in blocks]
        pools = [blocks[v].get("tpr") for v in views]
        for i, x in enumerate(pools):
            for y in pools[i + 1:]:
                if x is None or y is None:
                    continue
                extra.add(round(100 * (x - y), 1))
                extra.add(round(100 * (y - x), 1))
        gens = {g for v in views for g in blocks[v].get("by_generator", {})}
        for gen in gens:
            vals = [blocks[v]["by_generator"][gen]["tpr"] for v in views
                    if gen in blocks[v].get("by_generator", {})]
            for i, x in enumerate(vals):
                for y in vals[i + 1:]:
                    extra.add(round(100 * (x - y), 1))
                    extra.add(round(100 * (y - x), 1))
        # The point of the cross-dataset table is a comparison of two spreads:
        # how far the views move one generator against how far the generators
        # move within one view. The second is a difference between rows rather
        # than along one, so it needs its own pass or the prose cannot name it.
        for view in views:
            by_gen = blocks[view].get("by_generator", {})
            vals = [r["tpr"] for r in by_gen.values()]
            for i, x in enumerate(vals):
                for y in vals[i + 1:]:
                    extra.add(round(100 * (x - y), 1))
                    extra.add(round(100 * (y - x), 1))

    for mode in ("codec_swap", "probe_codec_swap"):
        base_mode = "finetuned" if mode == "codec_swap" else "probe"
        for key, blk in k.get(mode, {}).items():
            fitted = blk.get("fitted_on")
            base = k.get(base_mode, {}).get(fitted)
            for slice_ in ("overall", "bona_fide_music", "bona_fide_speech"):
                a_, b_ = (base or {}).get(slice_), blk.get(slice_)
                if not a_ or not b_:
                    continue
                fa = a_.get("specificity", 1.0 - a_.get("rate", 0.0))
                fb = b_.get("specificity", 1.0 - b_.get("rate", 0.0))
                extra.add(round(100 * (fa - fb), 1))
                extra.add(round(100 * (fb - fa), 1))
    return extra


def derived(d: dict, a: dict) -> set[float]:
    """Differences the prose is entitled to state, since the paper is about them."""
    extra: set[float] = set()
    try:
        for view in ("raw44", "match16"):
            best = max(b["overall"]["accuracy"] for b in d["main"][view].values())
            for fname in ("with_nyquist", "without_nyquist"):
                chan = d["band"][view][fname]["all"]["accuracy"]
                extra.add(round(100 * (best - chan), 1))
                extra.add(round(100 * (chan - best), 1))
    except (KeyError, ValueError):
        pass
    try:
        for view in ("raw44", "match16"):
            for key in ("bona_fide_music", "bona_fide_speech"):
                for model in d["main"][view].values():
                    s = model[key]
                    other = d["main"]["match16" if view == "raw44" else "raw44"]
                    for m2 in other.values():
                        extra.add(round(100 * abs(s["rate"] - m2[key]["rate"]), 1))
    except KeyError:
        pass
    try:
        swap = d["codec_swap"]["match16_to_alt16"]
        for key in ("overall", "bona_fide_music", "bona_fide_speech"):
            a_, b_ = swap["same_codec"].get(key), swap["swapped_codec"].get(key)
            if not a_ or not b_:
                continue
            fa = a_.get("specificity", 1.0 - a_.get("rate", 0.0))
            fb = b_.get("specificity", 1.0 - b_.get("rate", 0.0))
            extra.add(round(100 * (fa - fb), 1))
            extra.add(round(100 * (fb - fa), 1))
    except KeyError:
        pass
    return extra


NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")


def strip_tex(text: str) -> str:
    """Remove what is generated, cited or commented; keep the prose."""
    text = re.sub(r"(?m)^\s*%.*$", "", text)             # comment lines
    text = re.sub(r"(?<!\\)%.*", "", text)               # trailing comments
    text = re.sub(r"\\input\{[^}]*\}", " ", text)        # generated tables
    text = re.sub(r"\\includegraphics(\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\(cite[a-z]*|ref|label|bibliography[a-z]*|graphicspath|"
                  r"documentclass|usepackage|geometry|providecommand)"
                  r"(\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}",
                  " ", text, flags=re.S)
    # section numbers, font sizes and lengths are typography, not results
    text = re.sub(r"\\[a-zA-Z]+\{?\d+(\.\d+)?(pt|mm|cm|in|em|ex)\}?", " ", text)
    text = re.sub(r"\d+(\.\d+)?(pt|mm|cm|in|em|ex)\b", " ", text)
    # LaTeX digit grouping: 8{,}327 and 8,327 are one number, not two
    text = re.sub(r"(?<=\d)\{,\}(?=\d)", "", text)
    text = re.sub(r"(?<=\d),(?=\d\d\d(?!\d))", "", text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex", type=pathlib.Path, default=TEX)
    ap.add_argument("--numbers", type=pathlib.Path, default=NUMBERS)
    ap.add_argument("--anfis", type=pathlib.Path, default=ANFIS)
    ap.add_argument("--cnn", type=pathlib.Path, default=CNN)
    ap.add_argument("--aasist", type=pathlib.Path, default=AASIST)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    for p in (args.tex, args.numbers):
        if not p.exists():
            print(f"audit: {p} missing", file=sys.stderr)
            return 2

    d = json.loads(args.numbers.read_text())
    a = json.loads(args.anfis.read_text()) if args.anfis.exists() else {}
    c = json.loads(args.cnn.read_text()) if args.cnn.exists() else {}
    k = json.loads(args.aasist.read_text()) if args.aasist.exists() else {}

    known: set[float] = set()
    harvest(d, known)
    harvest(a, known)
    harvest(c, known)
    harvest(k, known)
    known |= derived(d, a)
    if c:
        known |= derived_cnn(c)
    if k:
        known |= derived_aasist(k)
    known |= set(ALLOWED)

    body = strip_tex(args.tex.read_text())
    seen = [float(m.group(1)) for m in NUM.finditer(body)]

    unmatched: list[float] = []
    for x in seen:
        tol = tolerance_for(x)
        if any(abs(x - k) <= tol for k in known):
            continue
        unmatched.append(x)

    uniq = sorted(set(unmatched))
    print(f"audit: {len(seen)} numbers in prose, {len(set(seen))} distinct, "
          f"{len(known)} traceable values available")
    if args.verbose:
        for x in sorted(set(seen)):
            tag = "ok " if x not in uniq else "UNTRACED"
            print(f"  {tag} {x}")

    if uniq:
        print("\naudit FAILED -- these appear in the prose and in no result "
              "file:", file=sys.stderr)
        for x in uniq:
            ctx = ""
            m = re.search(r".{0,60}\b" + re.escape(f"{x:g}") + r"\b.{0,60}", body)
            if m:
                ctx = " ".join(m.group(0).split())
            print(f"  {x:<12g} ...{ctx}...", file=sys.stderr)
        print("\nEither correct the number, regenerate it, or add it to "
              "ALLOWED with a reason.", file=sys.stderr)
        return 1

    print("audit OK: every number in the prose is traceable to a measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
