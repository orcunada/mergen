#!/usr/bin/env python3
"""
Generate every LaTeX table from results/numbers.json. Nothing is typed by hand.

A number transcribed instead of generated is how an F1 ends up beside a
confusion matrix implying a different F1, an EER beside a figure showing a
different EER, or one model's Wilson intervals beside another model's point
estimates. Here the only path from a measurement to the page runs through
``numbers.json``, and ``scripts/06_audit.py`` fails the build if a number in
the .tex cannot be found in it.

Two conventions, applied everywhere:

* A rate on a single-class slice is reported as what it means for that class.
  For AI material that is the true-positive rate; for bona-fide material it is
  specificity, i.e. one minus the rate at which the model cried wolf. Printing
  a raw "rate" column for both would invite exactly the kind of misreading
  this script is meant to prevent.
* Every proportion carries its n and its 95% Wilson interval, in the same
  cell. An interval is not a decoration that can drift away from the estimate
  it belongs to.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "results" / "numbers.json"
ANFIS = ROOT / "results" / "anfis.json"
CNN = ROOT / "results" / "cnn.json"
AASIST = ROOT / "results" / "aasist.json"
OUT = ROOT / "tex" / "tables"

VIEW_LABEL = {"raw44": r"as published (44.1\,kHz)",
              # A 16 kHz detector cannot be handed the 44.1 kHz view, so its
              # uncontrolled condition is the bona-fide side resampled and
              # nothing else. Labelled differently because it is a weaker
              # confound than raw44, not the same one.
              "raw16": r"resampled only (16\,kHz)",
              "match16": r"channel-matched (16\,kHz)",
              "alt16": r"codec-swapped (16\,kHz, Vorbis)"}

# (results key, row label, views to show, where a *genuine* codec swap lives)
#
# The third row of this table means one thing throughout: a model fitted on
# MP3-matched audio and scored on Vorbis-matched audio. The AASIST runs also
# fit a probe on the Vorbis view directly, which is a different measurement
# and must not be printed in that row -- so the swap is taken from the swap
# block by name, and a mode that cannot have one does not get the row.
# zero_shot is fitted on nothing, so no codec is its training codec and the
# contrast is undefined; scratch is only run on the matched view, since it
# answers whether the pretraining is doing the work, not a channel question.
AASIST_GROUPS = (
    ("zero_shot", r"AASIST, released ASVspoof weights, not fine-tuned",
     ("raw16", "match16"), None),
    ("probe", r"AASIST, frozen encoder, linear probe",
     ("raw16", "match16"), "probe_codec_swap"),
    ("finetuned", r"AASIST, fine-tuned on this training split",
     ("raw16", "match16"), "codec_swap"),
    ("scratch", r"AASIST architecture, no ASVspoof pretraining",
     ("match16",), None),
)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def cell(rate: float, ci: list[float] | tuple[float, float], n: int | None = None) -> str:
    s = f"{pct(rate)} ({pct(ci[0])}--{pct(ci[1])})"
    return s + (f" [{n}]" if n is not None else "")


def _shared_n(ns: list[int | None]) -> int | None:
    """The single n a group of cells shares, or None if they differ.

    Printing ``[n]`` in every cell of a column whose n never changes spends
    about a fifth of a two-column table's width on a repeated constant, which
    is what pushed three tables off the page. Hoisting it into a heading is
    only honest while the n really is constant, so that is checked here rather
    than assumed: if a future results file makes the n vary, this returns None
    and the n goes back into the cells, where it is then load-bearing.
    """
    seen = {n for n in ns if n is not None}
    return seen.pop() if len(seen) == 1 else None


def _slice_n(block: dict, key: str) -> int | None:
    sl = block.get(key)
    return sl["n"] if sl else None


def _slice(block: dict, key: str, positive: bool, with_n: bool = True) -> str:
    """One cell for a single-class slice, oriented to what the class means."""
    sl = block.get(key)
    if not sl:
        return "--"
    if "rate" in sl:
        rate = sl["rate"] if positive else 1.0 - sl["rate"]
        lo, hi = sl["ci"]
        ci = (lo, hi) if positive else (1.0 - hi, 1.0 - lo)
    else:
        rate = sl["recall"] if positive else sl["specificity"]
        ci = sl["recall_ci"] if positive else sl["specificity_ci"]
    return cell(rate, ci, sl["n"] if with_n else None)


def _tabular_spec(body: str) -> str:
    """The column specification of a tabular, braces balanced.

    A spec may contain its own braces -- ``@{}lccccc@{}`` is the ordinary way
    to drop the padding at a table's outer edges -- so it cannot be read with
    ``[^}]*``: that stops inside the first ``@{``, reports zero columns, and
    silently demotes a six-column table to a one-column float. Counting depth
    is the only way to find the matching brace.
    """
    i = body.find(r"\begin{tabular}")
    if i < 0:
        return ""
    i = body.find("{", i + len(r"\begin{tabular}"))
    if i < 0:
        return ""
    depth = 0
    for j, ch in enumerate(body[i:], start=i):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[i + 1:j]
    return ""


def layout_for(body: str) -> tuple[str, str | None, str | None]:
    """Pick float environment, font size and column padding from column count.

    A two-column page gives each table about 234\u2009pt. Six columns of
    "99.9 (99.2--99.8) [1466]" need more than twice that, and LaTeX does not
    refuse -- it sets the table at its natural width, lets it run off the
    column, and records an overfull box in a log nobody reads. (We found ten
    of them, one 296\u2009pt wide, only after grepping the log as text: it is
    ISO-8859 encoded, so grep had been treating it as binary and silently
    reporting nothing.)

    Deciding here, from the table that was actually generated, means a table
    that grows a column later cannot quietly start overflowing.
    """
    n = len(re.findall(r"[lcr]", _tabular_spec(body)))
    if n >= 6:
        # Six columns of "96.5 (95.5--97.3)" still exceed the page by 32pt at
        # scriptsize, and the document's 4pt inter-column padding accounts for
        # 48pt of the table's width. Taking it to 1.5pt gives back 30pt and
        # the \\@{} at the two outer edges a further 3pt, which clears the
        # column with a point to spare. Shrinking the type again was the only
        # other lever and it would have cost the reader more than 3pt of
        # white space does.
        return "table*", "scriptsize", "1.5pt"
    if n >= 5:
        return "table*", "footnotesize", None
    # Three columns is already too many for one column of this page: two of
    # them carry "99.9 (99.2--99.8) [1466]", which sets at about 110pt each.
    # Only a label-and-value table stays in a single column.
    if n >= 3:
        return "table*", "small", None
    return "table", "small", None


def _row(label: str, blk: dict | None) -> str:
    """One four-column row of a metric block, or a dashed row if absent."""
    if not blk:
        return label + r" & -- & -- & -- & -- \\"
    return (f"{label} & {cell(blk['accuracy'], blk['accuracy_ci'])} & "
            f"{cell(blk['recall'], blk['recall_ci'])} & "
            f"{cell(blk['specificity'], blk['specificity_ci'])} & "
            f"{blk['auc']:.4f}" r" \\")


def _aasist_rows(k: dict) -> list[str]:
    """One group per training protocol, each over the three views.

    Only the groups the results file actually carries are emitted: the frozen
    experiments cost one forward pass and the fine-tune costs hours, so a
    paper state in which the first exist and the second does not is normal and
    should produce a shorter table rather than an error.
    """
    rows: list[str] = []
    for mode, label, views, swap in AASIST_GROUPS:
        blocks = k.get(mode)
        if not blocks:
            continue
        rows += [r"\addlinespace",
                 r"\multicolumn{5}{l}{\textit{" + label + r"}} \\"]
        for view in views:
            rows.append(_row(r"\quad " + VIEW_LABEL[view],
                             blocks.get(view, {}).get("overall")))
        if swap:
            cell = (k.get(swap, {}).get("match16_to_alt16") or {}).get("overall")
            if cell:
                rows.append(_row(r"\quad " + VIEW_LABEL["alt16"], cell))
    return rows


def table_learned(d: dict, c: dict | None, k: dict | None = None) -> str:
    """Hand-crafted features, channel descriptors and a learned front end.

    The three representations in one table, because the paper's argument is
    comparative and splitting them across tables would let a reader draw the
    comparison wrongly. The third column block is the codec swap, which only
    the two trained-on-match16 models have, since the channel probe and the
    uncontrolled view have nothing to swap.
    """
    gb = d.get("main", {})
    band = d.get("band", {})
    swap = d.get("codec_swap", {}).get("match16_to_alt16", {})
    rows = [
        r"\multicolumn{5}{l}{\textit{32 psycho-acoustic features, gradient boosting}} \\",
        _row(r"\quad " + VIEW_LABEL["raw44"],
             gb.get("raw44", {}).get("GradientBoosting", {}).get("overall")),
        _row(r"\quad " + VIEW_LABEL["match16"],
             gb.get("match16", {}).get("GradientBoosting", {}).get("overall")),
        _row(r"\quad " + VIEW_LABEL["alt16"],
             swap.get("swapped_codec", {}).get("overall")),
        r"\addlinespace",
        r"\multicolumn{5}{l}{\textit{7 channel descriptors only, no timbre}} \\",
        _row(r"\quad " + VIEW_LABEL["raw44"],
             band.get("raw44", {}).get("without_nyquist", {}).get("all")),
        _row(r"\quad " + VIEW_LABEL["match16"],
             band.get("match16", {}).get("without_nyquist", {}).get("all")),
        _row(r"\quad " + VIEW_LABEL["alt16"], None),
    ]
    if c:
        rows += [
            r"\addlinespace",
            r"\multicolumn{5}{l}{\textit{64-band log-mel spectrogram, convolutional network}} \\",
            _row(r"\quad " + VIEW_LABEL["raw44"], c.get("raw44", {}).get("overall")),
            _row(r"\quad " + VIEW_LABEL["match16"], c.get("match16", {}).get("overall")),
            _row(r"\quad " + VIEW_LABEL["alt16"],
                 c.get("codec_swap", {}).get("swapped_codec", {}).get("overall")),
        ]
    if k:
        rows += _aasist_rows(k)
    return "\n".join([
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"Representation and view & Accuracy & TPR & Specificity & AUC \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def table_codec_swap(d: dict, c: dict | None) -> str:
    """Specificity before and after the negative class's codec is swapped.

    TPR is omitted on purpose: the positive rows are byte-identical across the
    two views, so any TPR column would be the same number twice and would
    invite a reader to treat it as evidence of something.
    """
    rows = []
    entries = [("features, gradient boosting",
                d.get("codec_swap", {}).get("match16_to_alt16"))]
    if c:
        entries.append(("log-mel CNN", c.get("codec_swap")))
    for name, blk in entries:
        if not blk:
            continue
        same, sw = blk["same_codec"], blk["swapped_codec"]
        rows.append(r"\multicolumn{4}{l}{\textit{" + name + r"}} \\")
        for key, lab in (("overall", "all bona fide"),
                         ("bona_fide_music", "human music"),
                         ("bona_fide_speech", "human speech")):
            a, b = same.get(key), sw.get(key)
            if not a or not b:
                continue
            fa = (a["specificity"] if "specificity" in a else 1.0 - a["rate"])
            fb = (b["specificity"] if "specificity" in b else 1.0 - b["rate"])
            ca = (a["specificity_ci"] if "specificity_ci" in a
                  else (1.0 - a["ci"][1], 1.0 - a["ci"][0]))
            cb = (b["specificity_ci"] if "specificity_ci" in b
                  else (1.0 - b["ci"][1], 1.0 - b["ci"][0]))
            rows.append(rf"\quad {lab} & {cell(fa, ca, a['n'])} & "
                        rf"{cell(fb, cb, b['n'])} & "
                        rf"{pct(fa - fb)} \\")
        rows.append(r"\addlinespace")
    if not rows:
        return ""
    return "\n".join([
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Fitted on MP3-matched & Scored on MP3 & Scored on Vorbis & Drop (pts) \\",
        r"\midrule", *rows[:-1], r"\bottomrule", r"\end{tabular}",
    ])


def table_generator_id(d: dict, c: dict | None) -> str:
    """Suno against Udio, with no bona-fide audio in the problem.

    The channel row is not a chance-level baseline and is not presented as
    one: the two generators band-limit differently, so some of the separation
    genuinely is bandwidth. What the row establishes is how much is left over
    once bandwidth has had its turn.
    """
    gid = d.get("generator_id", {})
    if not gid:
        return ""
    rows = []
    for view in ("raw44", "match16"):
        g = gid.get(view)
        if not g:
            continue
        rows.append(r"\multicolumn{3}{l}{\textit{" + VIEW_LABEL[view] + r"}} \\")
        rows.append(r"\quad 7 channel descriptors & "
                    + cell(g["channel_only"]["accuracy"],
                           g["channel_only"]["accuracy_ci"])
                    + f" & {g['channel_only']['auc']:.4f}" + r" \\")
        rows.append(r"\quad 32 features, gradient boosting & "
                    + cell(g["features"]["accuracy"],
                           g["features"]["accuracy_ci"])
                    + f" & {g['features']['auc']:.4f}" + r" \\")
        cg = (c or {}).get("generator_id", {}).get(view)
        if cg:
            rows.append(r"\quad 64-band log-mel CNN & "
                        + cell(cg["cnn"]["accuracy"], cg["cnn"]["accuracy_ci"])
                        + f" & {cg['cnn']['auc']:.4f}" + r" \\")
        rows.append(r"\addlinespace")
    if not rows:
        return ""
    return "\n".join([
        r"\begin{tabular}{lcc}", r"\toprule",
        r"Suno \textit{vs}.\ Udio & Accuracy & AUC \\",
        r"\midrule", *rows[:-1], r"\bottomrule", r"\end{tabular}",
    ])


def table_cnn_heldout(c: dict) -> str:
    """The learned model on generators it never saw, channel held constant."""
    held = c.get("heldout", {})
    if not held:
        return ""
    gens = sorted({g for v in held.values() for g in v["per_generator"]})
    rows = []
    for gen in gens:
        cells = []
        for view in ("raw44", "match16"):
            pg = held.get(view, {}).get("per_generator", {}).get(gen)
            cells.append(cell(pg["tpr"], pg["ci"], pg["n"]) if pg else "--")
        rows.append(f"{gen.replace('_', '-')} & " + " & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{tabular}{lcc}", r"\toprule",
        r"Held-out generator & " + VIEW_LABEL["raw44"] + " & "
        + VIEW_LABEL["match16"] + r" \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


# (results key, read as a positive rate, column heading)
MAIN_COLUMNS = (
    ("bona_fide_speech", False, "Spec. speech"),
    ("bona_fide_music", False, "Spec. music"),
    ("suno_v3", True, "Suno V3 TPR"),
    ("udio_120s", True, "Udio TPR"),
)


def table_main(d: dict) -> str:
    """Six columns, so the n of each is given once under its heading.

    Every model is scored on the same evaluation partition, so a column's n is
    a property of the column and not of the cell: it is the same in all six
    rows. Repeating it in each cell cost 24 characters a cell and ran the
    table 125\u2009pt off a two-column page. It is hoisted only when
    ``_shared_n`` confirms it really is constant.
    """
    views = ("raw44", "match16")
    blocks = [b for v in views for b in d["main"][v].values()]
    ns = {key: _shared_n([_slice_n(b, key) for b in blocks])
          for key, _, _ in MAIN_COLUMNS}

    rows = []
    for view in views:
        rows.append(r"\multicolumn{6}{l}{\textit{" + VIEW_LABEL[view] + r"}} \\")
        for model, b in d["main"][view].items():
            rows.append(" & ".join([
                model.replace("GradientBoosting", "Gradient boosting")
                     .replace("RandomForest", "Random forest"),
                *(_slice(b, key, positive=pos, with_n=ns[key] is None)
                  for key, pos, _ in MAIN_COLUMNS),
                f"{b['overall']['auc']:.4f}",
            ]) + r" \\")

    head = ("Model & " + " & ".join(lbl for _, _, lbl in MAIN_COLUMNS)
            + r" & AUC \\")
    if any(n is not None for n in ns.values()):
        head += "\n & " + " & ".join(
            f"$n$={ns[key]}" if ns[key] is not None else ""
            for key, _, _ in MAIN_COLUMNS) + r" & \\"
    return (
        r"\begin{tabular}{@{}lccccc@{}}" "\n" r"\hline" "\n"
        + head + "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


def table_band(d: dict) -> str:
    """The confound table. This is the paper's central methodological claim.

    It is also the table a referee will distrust first, because the
    uncontrolled rows read 100.0 and 1.0000. So it carries the same interval
    and the same n as every other table in the paper: a rate of 100.0\u2009%
    over 942 clips is a measurement with a stated precision, where a bare
    "100.0" is only a boast. The intervals were in the results file all
    along; this table was the one place that did not print them.
    """
    rows = []
    for view in ("raw44", "match16"):
        for fname in ("with_nyquist", "without_nyquist"):
            b = d["band"].get(view, {}).get(fname, {})
            mus, allc = b.get("music_only"), b.get("all")
            if not mus:
                continue
            rows.append(" & ".join([
                VIEW_LABEL[view],
                "yes" if fname == "with_nyquist" else "no",
                cell(mus["accuracy"], mus["accuracy_ci"])
                + f" & {mus['auc']:.4f}",
                (cell(allc["accuracy"], allc["accuracy_ci"])
                 + f" & {allc['auc']:.4f}") if allc else "-- & --",
            ]) + r" \\")

    blocks = [d["band"].get(v, {}).get(f, {}).get(s)
              for v in ("raw44", "match16")
              for f in ("with_nyquist", "without_nyquist")
              for s in ("music_only", "all")]
    n_mus = _shared_n([b["n"] for b in blocks[0::2] if b])
    n_all = _shared_n([b["n"] for b in blocks[1::2] if b])
    head_mus = "music only" + (f" ($n$={n_mus})" if n_mus else "")
    head_all = "all material" + (f" ($n$={n_all})" if n_all else "")
    return (
        r"\begin{tabular}{@{}llcccc@{}}" "\n" r"\hline" "\n"
        r"\multirow{2}{*}{Feature view} & \multirow{2}{*}{incl. $f_s/2$} & "
        r"\multicolumn{2}{c}{" + head_mus + r"} & \multicolumn{2}{c}{"
        + head_all + r"} \\" "\n"
        r" & & Acc. & AUC & Acc. & AUC \\" "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


def table_heldout(d: dict) -> str:
    held = d.get("heldout", {})
    if not held:
        return ""
    gens = sorted({g for v in held.values() for g in v["per_generator"]})
    rows = []
    for gen in gens:
        cells = []
        for view in ("raw44", "match16"):
            g = held.get(view, {}).get("per_generator", {}).get(gen)
            cells.append(cell(g["tpr"], g["ci"], g["n"]) if g else "--")
        rows.append(f"{gen.replace('_', '-')} & " + " & ".join(cells) + r" \\")
    pooled = []
    for view in ("raw44", "match16"):
        p = held.get(view, {}).get("pooled")
        pooled.append(cell(p["tpr"], p["ci"], p["n"]) if p else "--")
    rows.append(r"\hline")
    rows.append(r"pooled & " + " & ".join(pooled) + r" \\")
    return (
        r"\begin{tabular}{lcc}" "\n" r"\hline" "\n"
        r"Generator (never in training) & " + VIEW_LABEL["raw44"] + " & "
        + VIEW_LABEL["match16"] + r" \\" "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


# Two lines each: set on one line, "as distributed (no codec)" is wider than
# any cell beneath it and alone decided the column's width.
CROSSDATA_LABEL = {
    "raw16": (r"as distributed", r"(no codec)"),
    "match16": (r"MP3-", r"matched"),
    "alt16": (r"Vorbis-", r"matched"),
}


def table_crossdata(k: dict) -> str:
    """One AI corpus, three codecs, the generator fixed in every row.

    Laid out with the views across the columns rather than down the rows,
    because here the comparison *is* horizontal: each row is a single
    generator's clips and the only thing that changes along the row is the
    codec they were re-encoded through. That is also why the n belongs in a
    column of its own: the same clips are re-encoded three ways, so a row's n
    is one number, not three.
    """
    cd = k.get("crossdata_probe", {})
    if not cd:
        return ""
    views = [v for v in ("raw16", "match16", "alt16") if v in cd]
    gens = sorted({g for v in cd.values() for g in v.get("by_generator", {})})
    zs = k.get("crossdata_zero_shot", {})

    # (row label, the per-view blocks, whether a rule precedes the row)
    groups: list[tuple[str, list[dict | None], bool]] = [
        (gen.replace("_", "-"),
         [cd[v].get("by_generator", {}).get(gen) for v in views], False)
        for gen in gens
    ]
    groups.append(("all five", [cd[v] for v in views], True))
    if zs:
        groups.append((r"\textit{released weights, all five}",
                       [zs.get(v) for v in views], True))

    row_n = [_shared_n([b["n"] if b else None for b in blocks])
             for _, blocks, _ in groups]
    hoist = all(n is not None for n in row_n)

    rows = []
    for (label, blocks, rule), n in zip(groups, row_n):
        if rule:
            rows.append(r"\hline")
        cells = [cell(b["tpr"], b["ci"], None if hoist else b["n"]) if b else "--"
                 for b in blocks]
        rows.append(label + (f" & {n}" if hoist else "")
                    + " & " + " & ".join(cells) + r" \\")

    spec = "l" + ("r" if hoist else "") + "c" * len(views)
    lead = r"Generator" + (r" & $n$" if hoist else "")
    head = (lead + " & "
            + " & ".join(CROSSDATA_LABEL[v][0] for v in views) + r" \\" "\n"
            + ("& " * (1 + (1 if hoist else 0)))
            + " & ".join(CROSSDATA_LABEL[v][1] for v in views) + r" \\")
    return (
        r"\begin{tabular}{" + spec + "}\n" r"\hline" "\n"
        + head + "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


def table_ablations(d: dict) -> str:
    rows = []
    for view in ("raw44", "match16"):
        t = d["transfer"].get(view)
        if t:
            rows.append(
                r"Train on Suno only, test on Udio & " + VIEW_LABEL[view]
                + " & " + cell(t["tpr"], t["ci"], t["n"]) + r" \\")
    for view in ("raw44", "match16"):
        t = d["no_music"].get(view)
        if t:
            rows.append(
                r"Remove human music from training & " + VIEW_LABEL[view]
                + " & " + cell(t["specificity"], t["ci"], t["n"]) + r" \\")
    return (
        r"\begin{tabular}{llc}" "\n" r"\hline" "\n"
        r"Ablation & Feature view & Resulting rate \\" "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


def table_importance(d: dict, top: int = 10) -> str:
    rows = []
    for i in range(top):
        cells = []
        for view in ("raw44", "match16"):
            e = d["importance"][view][i]
            cells.append(f"{e['feature'].replace('_', chr(92) + '_')} & "
                         f"{e['mean']:.3f}")
        rows.append(f"{i + 1} & " + " & ".join(cells) + r" \\")
    return (
        r"\begin{tabular}{lcccc}" "\n" r"\hline" "\n"
        r"\multirow{2}{*}{Rank} & \multicolumn{2}{c}{"
        + VIEW_LABEL["raw44"] + r"} & \multicolumn{2}{c}{"
        + VIEW_LABEL["match16"] + r"} \\" "\n"
        r" & Feature & $\Delta$ acc. & Feature & $\Delta$ acc. \\" "\n"
        r"\hline" "\n" + "\n".join(rows) + "\n" r"\hline" "\n"
        r"\end{tabular}"
    )


def table_partition(d: dict) -> str:
    rows = []
    for part in ("train", "dev", "test"):
        p = d["partition"][part]
        rows.append(f"{part} & {p['n']} & {p['n_ai']} & {p['n_bona']} & "
                    f"{p['n_groups']} " + r"\\")
    return (
        r"\begin{tabular}{lrrrr}" "\n" r"\hline" "\n"
        r"Partition & Clips & AI & Bona fide & Isolation groups \\" "\n"
        r"\hline" "\n" + "\n".join(rows) + "\n" r"\hline" "\n"
        r"\end{tabular}"
    )


ANFIS_CAPTION = ("The explanation layer measured as an explanation. Fidelity "
                 "is how often the fuzzy layer reaches the same verdict as "
                 "the ensemble it explains; accuracy is a property of the "
                 "ensemble, not of the explanation.")


def _anfis_n(a: dict) -> int | None:
    """The n every rate in the ANFIS table shares, if they share one.

    All three models are scored on the same evaluation partition, so the n is
    a property of the table rather than of a cell and is stated once in the
    caption instead of six times inside it.
    """
    ns: list[int | None] = []
    for view in ("raw44", "match16"):
        b = a.get(view)
        if not b:
            continue
        ns.append(b["ensemble"]["n"])
        ns.append(b["standalone"]["n"])
        if "fidelity" in b.get("surrogate", {}):
            ns.append(b["surrogate"]["n"])
    return _shared_n(ns)


def anfis_caption(a: dict) -> str:
    n = _anfis_n(a)
    if n is None:
        return ANFIS_CAPTION
    return ANFIS_CAPTION + (f" Every rate is over the same {n} evaluation "
                            f"clips; each carries its 95\\% Wilson interval.")


def table_anfis(a: dict) -> str:
    n_in_cell = _anfis_n(a) is None
    rows = []
    for view in ("raw44", "match16"):
        b = a.get(view)
        if not b:
            continue
        ens, std = b["ensemble"], b["standalone"]
        sur = b.get("surrogate", {})
        rows.append(r"\multicolumn{5}{l}{\textit{" + VIEW_LABEL[view]
                    + r"}} \\")
        rows.append("Gradient boosting (the decision) & "
                    + cell(ens["accuracy"], ens["accuracy_ci"],
                            ens["n"] if n_in_cell else None)
                    + r" & -- & -- & -- \\")
        rows.append("ANFIS, fitted on labels & "
                    + cell(std["accuracy"], std["accuracy_ci"],
                            std["n"] if n_in_cell else None)
                    + r" & -- & "
                    + f"{std['n_rules_before_pruning']}"
                    + r"$\rightarrow$"
                    + f"{std['n_rules_after_pruning']} & -- " + r"\\")
        if "fidelity" in sur:
            rows.append(
                "ANFIS, fitted on the decision & "
                + f"{pct(sur['accuracy_vs_truth'])} & "
                + cell(sur["fidelity"], sur["fidelity_ci"],
                        sur["n"] if n_in_cell else None) + " & "
                + f"{sur['n_rules_before_pruning']}"
                + r"$\rightarrow$" + f"{sur['n_rules_after_pruning']} & "
                + f"{pct(sur['fidelity_on_ensemble_positive'])}/"
                + f"{pct(sur['fidelity_on_ensemble_negative'])} " + r"\\")
    return (
        r"\begin{tabular}{lcccc}" "\n" r"\hline" "\n"
        r"Model & Accuracy & Fidelity to ensemble & Rules & "
        r"Fid. AI/human \\" "\n" r"\hline" "\n"
        + "\n".join(rows) + "\n" r"\hline" "\n" r"\end{tabular}"
    )


TABLES = {
    "partition": (table_partition,
                  "Leakage-safe partitioning. No isolation group -- song, "
                  "speaker or excerpt -- appears in more than one partition; "
                  "the assertion is executed, not asserted in prose."),
    "main": (table_main,
             "Detection performance on both feature views. Each cell gives "
             "the rate and its 95\\% Wilson interval; the n under each "
             "heading is that column's in every row. Specificity columns "
             "report the rate at which bona-fide material was correctly "
             "left alone."),
    "band": (table_band,
             "What the recording channel alone can do. The classifier is "
             "given seven descriptors of where the spectrum ends and no "
             "timbral information whatsoever. Accuracy carries its 95\\% "
             "Wilson interval; the n under each heading is that group's in "
             "every row."),
    "heldout": (table_heldout,
                "Generators absent from training at every stage, with the "
                "recording channel held constant. The trained-on generators "
                "are chirp-v3 and udio-120s."),
    "ablations": (table_ablations,
                  "Ablations. Each row removes one thing from training and "
                  "reports what breaks."),
    "importance": (table_importance,
                   "Permutation importance on the development partition, "
                   "mean decrease in accuracy over ten repeats."),
}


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
    ap.add_argument("--anfis", type=pathlib.Path, default=ANFIS)
    ap.add_argument("--cnn", type=pathlib.Path, default=CNN)
    ap.add_argument("--aasist", type=pathlib.Path, default=AASIST)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    if not args.numbers.exists():
        raise SystemExit(f"{args.numbers} missing; run 02_experiments.py")
    d = json.loads(args.numbers.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    built = dict(TABLES)

    cnn = json.loads(args.cnn.read_text()) if args.cnn.exists() else None
    if cnn is None:
        print(f"note: {args.cnn} missing, the learned baseline will be absent "
              f"from the representation table")
    k = json.loads(args.aasist.read_text()) if args.aasist.exists() else None
    if k is None:
        print(f"note: {args.aasist} missing, the published detector will be "
              f"absent from the representation table")
    built["learned"] = (
        lambda _d, _c=cnn, _k=k: table_learned(_d, _c, _k),
        "Three representations under the same partition and the same two "
        "controls. The channel descriptors carry no timbral information at "
        "all; the codec-swapped row scores a model fitted on MP3-matched "
        "audio against bona-fide audio round-tripped through Vorbis at the "
        "same bit rate, with the AI rows byte-identical.")
    built["codec_swap"] = (
        lambda _d, _c=cnn: table_codec_swap(_d, _c),
        "What survives when only the negative class's codec changes. The "
        "positive rows are byte-identical between the two columns, so TPR "
        "cannot move and is not reported; a drop in specificity is a "
        "measurement of how much of the controlled result was the codec.")
    built["generator_id"] = (
        lambda _d, _c=cnn: table_generator_id(_d, _c),
        "Telling two generators apart, with no bona-fide audio in the "
        "problem. Every clip was born inside the same 16\\,kHz MPEG-2 "
        "Layer III channel, so no decision made about which human corpora to "
        "collect can account for any of these numbers.")
    if cnn is not None and cnn.get("heldout"):
        built["cnn_heldout"] = (
            lambda _d, _c=cnn: table_cnn_heldout(_c),
            "The learned model on generators held out of the study "
            "altogether, with the recording channel held constant. "
            "Trained on chirp-v3 and udio-120s.")
    if k is not None and k.get("crossdata_probe"):
        built["crossdata"] = (
            lambda _d, _k=k: table_crossdata(_k),
            "A second AI class, with the generator held fixed and the codec "
            "moved. None of the five generators appears anywhere in "
            "training. FakeMusicCaps is distributed uncompressed at the same "
            "16\\,kHz as the trained-on class, so each row is one "
            "generator's clips and the only difference along the row is the "
            "codec they were re-encoded through. No bona-fide audio enters "
            "this measurement and no clip is in any fold, so what is reported "
            "is the true positive rate of a detector fitted elsewhere.")
    if args.anfis.exists():
        a = json.loads(args.anfis.read_text())
        built["anfis"] = (lambda _d, _a=a: table_anfis(_a),
                          anfis_caption(a))
    else:
        print(f"note: {args.anfis} missing, skipping the ANFIS table")

    written = []
    for name, (fn, caption) in built.items():
        body = fn(d)
        if not body:
            continue
        env, size, sep = layout_for(body)
        path = args.out / f"{name}.tex"
        path.write_text(
            "% generated by scripts/04_tables.py from results/numbers.json\n"
            "% do not edit: scripts/06_audit.py checks the .tex against the JSON\n"
            + f"% {env}, {size or 'normal size'}"
            + (f", tabcolsep {sep}" if sep else "")
            + ": chosen from the column count\n"
            + "\\begin{" + env + "}[t]\n" + r"\centering" + "\n"
            + (f"\\setlength{{\\tabcolsep}}{{{sep}}}\n" if sep else "")
            + (f"\\{size}\n" if size else "")
            + r"\caption{" + caption + "}\n"
            + r"\label{tab:" + name + "}\n"
            + body + "\n" + "\\end{" + env + "}\n",
            encoding="utf-8")
        written.append(path)

    (args.out / "all.tex").write_text(
        "% generated by scripts/04_tables.py\n"
        + "\n".join(rf"\input{{tables/{p.stem}}}" for p in written) + "\n",
        encoding="utf-8")
    for p in written:
        print(f"  {_shown(p)}")
    print(f"{len(written)} tables -> {_shown(args.out / 'all.tex')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
