#!/usr/bin/env python3
"""
Cache the 16 kHz waveforms the published detectors need, one window per clip.

The feature files hold descriptors and spectrograms, no audio, which is enough
for everything in the paper until a model that reads raw waveforms enters it.
AASIST, RawNet2 and the self-supervised front ends all do, and all of them
need many passes over the same audio to be fine-tuned, so re-streaming 8327
clips per epoch is not an option. This script makes the one pass and writes
what those models consume.

The same three conditions as the feature views, and the same reasoning:

``raw16``
    The bona-fide side resampled to 16 kHz and nothing else; the AI side
    untouched. This is the closest thing to "as published" that a 16 kHz model
    can be given, and it is worth being explicit that it is *not* as strong a
    confound as ``raw44``: resampling to 16 kHz already discards everything
    above 8 kHz, which is where five orders of magnitude of the original gap
    lived. What survives is the band edge below 8 kHz -- SONICS stops near
    6 kHz, GTZAN runs to the full 8 kHz, the 78 RPM transfers stop near 5 kHz.
    So this condition understates the confound rather than inflating it: it
    makes the published protocol look better than it really is, which is the
    direction an argument like ours should err in.

``match16``
    The encoding-matched control: bona fide resampled and put through one MP3
    round trip at the calibrated bit rate. The AI side is left alone because it
    already carries exactly one generation of the generator's own encoder.

``alt16``
    The codec swap: bona fide through Ogg Vorbis at the same bit rate. The AI
    rows are byte-identical to ``match16``, so a model's TPR cannot move
    between the two and only its specificity can.

For a clip in the AI class all three windows are the same samples, because the
AI side is never re-encoded in any view. They are stored three times anyway:
the arrays stay parallel to the feature files row for row, which is what lets
every downstream script align by ``uid`` and compare like with like, and the
disk it costs is cheaper than a loader that has to remember which views share
storage.

Window and dtype are the detector's contract, not ours: 64 600 samples at
16 kHz (about 4.04 s) is what AASIST's released configuration reads, and short
signals are tiled exactly as its ``data_utils.pad`` tiles them. Samples are
stored as int16, the depth the corpora already carry; float16 would have been
half the size and would also have added a quantisation artifact that none of
the real encoders in this experiment produce, which is the one thing a codec
detector must not be fed.

Usage::

    python scripts/09_build_waveforms.py --workers 6      # ~1 h, 3.2 GB
    python scripts/09_build_waveforms.py --pilot          # ~40 clips/corpus
    python scripts/09_build_waveforms.py --only gtzan

The output is deliberately not committed (`data/` is ignored): it is derived
from public archives by a deterministic pass, and `manifest/clips.jsonl` names
every member it came from. The run checks itself against that manifest and
reports any clip the two disagree about.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import corpora, encode  # noqa: E402

OUT_DIR = corpora.PROJECT_ROOT / "data" / "waveforms_v1"
MANIFEST = corpora.PROJECT_ROOT / "manifest" / "clips.jsonl"
# Distributed, unlike the build log: the paper states that the cache and the
# features describe the same clips, and this is where a reader checks it.
RECORD = corpora.PROJECT_ROOT / "results" / "waveform_cache.json"

# AASIST's released configuration: 64600 samples at 16 kHz. Kept as the one
# window for every raw-waveform model in the comparison, so that a difference
# between two of them is the model and not the amount of audio it was given.
NB_SAMP = 64_600
VIEWS = ("raw16", "match16", "alt16")


def _load_builder():
    """The feature builder, imported for its corpus streams.

    Importing it rather than restating the streams is the point: the two
    passes must select the same clips, and a second copy of the selection
    rules is a second thing that can drift.
    """
    path = pathlib.Path(__file__).resolve().parent / "01_build_features.py"
    spec = importlib.util.spec_from_file_location("_build_features", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_build_features"] = mod
    spec.loader.exec_module(mod)
    return mod


def _window(y: np.ndarray, sr: int) -> np.ndarray:
    """One detector window as int16, tiled if the clip is shorter."""
    if sr != encode.SONICS_SR:
        raise ValueError(f"expected {encode.SONICS_SR} Hz, got {sr}")
    if len(y) < NB_SAMP:
        reps = int(NB_SAMP / len(y)) + 1
        y = np.tile(y, reps)
    y = y[:NB_SAMP]
    return np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)


def _wave_views(ref_dict: dict, y: np.ndarray, sr: int, compression: float,
                alt_compression: float):
    """The three windows of one clip. Runs in a worker process."""
    import librosa

    warnings.simplefilter("ignore")

    # Keyed on the channel the clip already carries, not on its label. The
    # two coincide for SONICS and do not for FakeMusicCaps, whose clips are
    # AI-generated but distributed uncompressed, so they need the views built
    # exactly as a bona-fide clip does.
    if ref_dict.get("channel", "native") == "sonics-mp3":
        # Born inside the generator's own 16 kHz encoder. Anything else here
        # would mean the AI class changed, which is worth failing over rather
        # than quietly resampling.
        if ref_dict["label"] != 1:
            raise ValueError(f"{ref_dict['uid']}: channel sonics-mp3 on a "
                             f"bona-fide clip")
        if sr != encode.SONICS_SR:
            raise ValueError(f"AI clip at {sr} Hz, expected {encode.SONICS_SR}")
        w = _window(y, sr)
        return ref_dict, w, w, w

    y_raw = librosa.resample(y, orig_sr=sr, target_sr=encode.SONICS_SR,
                             res_type="soxr_hq")
    y16, sr16 = encode.match_channel(y, sr, compression=compression)
    y_alt, sr_alt = encode.match_channel(
        y, sr, compression=alt_compression, codec_format="vorbis")
    return (ref_dict,
            _window(y_raw, encode.SONICS_SR),
            _window(y16, sr16),
            _window(y_alt, sr_alt))


def _cached_rows(path: pathlib.Path) -> tuple[list, dict]:
    """An existing cache file, back in the shape `_write` consumes.

    Needed by --resume. The archive this corpus comes from drops a handful of
    transfers on any given pass, so a pinned rebuild that had to be run twice
    must be able to keep what the first pass got; re-fetching 300 clips to add
    10 is both slow and, since every fetch can fail, not obviously convergent.
    """
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"][0]))
    fields = ("uid", "group", "label", "domain", "corpus", "split_hint",
              "generator", "offset_s")
    cols = {f: z[f] for f in fields}
    # Written since this cache format gained a channel column; a file from
    # before that carries only SONICS-encoded AI clips and native bona fide,
    # which is what the label implied back then.
    cols["channel"] = (z["channel"] if "channel" in z.files else
                       np.where(z["label"] == 1, "sonics-mp3", "native"))
    fields = fields + ("channel",)
    # Each of these is read once and kept. Indexing ``z[name]`` inside the
    # loop instead would re-read the whole array from the archive on every
    # iteration -- 310 clips times three views is 37 GB of reads, which does
    # not fail, it just never finishes.
    W = {v: z[f"W_{v}"] for v in VIEWS}
    rows = []
    for i in range(len(cols["uid"])):
        ref = {f: cols[f][i] for f in fields}
        ref["label"] = int(ref["label"])
        ref["offset_s"] = float(ref["offset_s"])
        for f in ("uid", "group", "domain", "corpus", "split_hint",
                  "generator", "channel"):
            ref[f] = str(ref[f])
        rows.append((ref, W["raw16"][i], W["match16"][i], W["alt16"][i]))
    return rows, meta


def _drain(futures, totals) -> list:
    out = []
    for f in as_completed(futures):
        try:
            out.append(f.result())
        except Exception as exc:
            totals["failed"] += 1
            if totals["failed"] <= 3:
                print(f"    clip failed: {type(exc).__name__}: {exc}", flush=True)
    return out


def _write(path: pathlib.Path, corpus: str, rows: list, meta: dict) -> None:
    rows = sorted(rows, key=lambda r: r[0]["uid"])
    refs = [r[0] for r in rows]
    # Uncompressed on purpose: PCM does not compress and deflating 3 GB of it
    # would cost more time than the streaming pass that produced it.
    np.savez(
        path,
        W_raw16=np.stack([r[1] for r in rows]),
        W_match16=np.stack([r[2] for r in rows]),
        W_alt16=np.stack([r[3] for r in rows]),
        uid=np.array([r["uid"] for r in refs]),
        group=np.array([r["group"] for r in refs]),
        label=np.array([r["label"] for r in refs], dtype=np.int8),
        domain=np.array([r["domain"] for r in refs]),
        corpus=np.array([r["corpus"] for r in refs]),
        split_hint=np.array([r["split_hint"] for r in refs]),
        generator=np.array([r["generator"] for r in refs]),
        channel=np.array([r.get("channel", "native") for r in refs]),
        offset_s=np.array([r["offset_s"] for r in refs], dtype=np.float64),
        meta=np.array([json.dumps({"corpus": corpus, **meta})]),
    )


def _manifest_by_corpus() -> dict[str, set[str]]:
    """corpus -> uids, as recorded by the build the published numbers use."""
    out: dict[str, set[str]] = {}
    if not MANIFEST.exists():
        return out
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.setdefault(row["corpus"], set()).add(row["uid"])
    return out


def _check_manifest(seen, by_corpus: dict, corpora_seen: set) -> dict:
    """Compare a cache's clip set against the manifest and say what differs.

    One function because the build path and ``--verify`` must not be able to
    disagree about what agreement means, and because the record it returns is
    what makes the claim checkable from the repository rather than from a log
    that is not distributed.

    ``corpora_seen`` is the set of corpus labels this pass actually covered,
    and it is what the manifest is filtered by -- not the stream names from
    ``--only``. The two are not the same: one stream writes ``sonics.npz``
    while the manifest records its clips under a corpus per generator, so
    filtering by stream name silently compared the cache against an empty
    expectation.
    """
    # A corpus the manifest has never heard of is an addition, not a
    # disagreement: the manifest records the feature build, and a corpus can
    # reach the waveform cache first. Those clips are counted and named
    # separately rather than excused, so that "agrees" keeps meaning what it
    # says about the clips both passes claim to share.
    beyond = sorted(c for c in corpora_seen if c not in by_corpus)
    shared = corpora_seen - set(beyond)
    want = {u for name, uids in by_corpus.items()
            if name in shared
            for u in uids}
    have = {u for u, c in seen if c in shared}
    outside = [u for u, c in seen if c not in shared]
    if beyond:
        print(f"not in the manifest, so not compared: {', '.join(beyond)} "
              f"({len(outside)} clip(s))")
    missing, extra = sorted(want - have), sorted(have - want)
    record = {
        "checked": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "corpora": sorted(shared),
        "corpora_beyond_manifest": beyond,
        "manifest_clips": len(want),
        "cached_clips": len(have),
        "in_manifest_not_cached": len(missing),
        "cached_not_in_manifest": len(extra),
        "cached_beyond_manifest": len(outside),
        "agrees": not missing and not extra,
    }
    if missing or extra:
        print(f"manifest disagreement: {len(missing)} clip(s) in the "
              f"manifest were not cached, {len(extra)} cached clip(s) are "
              f"not in it")
        for u in (missing[:5] + extra[:5]):
            print(f"    {u}")
        record["examples"] = missing[:5] + extra[:5]
    elif want:
        print(f"manifest: all {len(want)} clips agree")
    else:
        print("nothing in this pass is in the manifest, so nothing to compare")
    return record


def _verify(out_dir: pathlib.Path, by_corpus: dict, only: set | None) -> int:
    """Read the cache that exists and record whether it matches the manifest.

    Driven by the files present rather than by the corpus names in the
    manifest, because a cache file is named after the stream that wrote it and
    one stream can carry several corpora.
    """
    seen, per_file, corpora_seen = [], {}, set()
    for path in sorted(out_dir.glob("*.npz")):
        if only and path.stem not in only:
            continue
        z = np.load(path, allow_pickle=False)
        uids = [str(u) for u in z["uid"]]
        cps = [str(c) for c in z["corpus"]]
        seen += list(zip(uids, cps))
        per_file[path.stem] = len(uids)
        corpora_seen |= set(cps)
        print(f"  {path.stem}: {len(uids)} clips")
    if not per_file:
        raise SystemExit(f"no cache files in {out_dir}")
    record = _check_manifest(seen, by_corpus, corpora_seen)
    record["per_file"] = per_file
    record["cache"] = str(out_dir.name)
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {RECORD.relative_to(corpora.PROJECT_ROOT)}")
    return 0 if record["agrees"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--pilot", action="store_true",
                    help="~40 clips per corpus, to prove the pass end to end")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", default="mergen-2026")
    ap.add_argument("--only", default=None, help="comma-separated corpus names")
    ap.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--verify", action="store_true",
                    help="do not build: check the cache in --out against "
                         "manifest/clips.jsonl and write the record")
    ap.add_argument("--resume", action="store_true",
                    help="keep the clips already cached in --out and fetch "
                         "only the pinned ones missing from it")
    ap.add_argument("--no-pin", action="store_true",
                    help="select the 78 RPM clips afresh instead of pinning "
                         "them to manifest/clips.jsonl")
    args = ap.parse_args()

    only = set(args.only.split(",")) if args.only else None
    if args.verify:
        return _verify(args.out, _manifest_by_corpus(), only)

    builder = _load_builder()
    limit = 40 if args.pilot else args.limit
    args.out.mkdir(parents=True, exist_ok=True)

    compression, measured_bps = builder.calibrate(args.seed)
    alt_compression, alt_measured_bps = builder.calibrate_alt(args.seed)
    print(f"MP3 calibration:    {compression} -> {measured_bps:,.0f} bps "
          f"(SONICS mean {encode.SONICS_MEAN_BITRATE:,})", flush=True)
    print(f"Vorbis calibration: {alt_compression} -> {alt_measured_bps:,.0f} bps",
          flush=True)

    meta = {
        "nb_samp": NB_SAMP,
        "sample_rate": encode.SONICS_SR,
        "dtype": "int16",
        "views": list(VIEWS),
        "mp3_compression": compression,
        "mp3_measured_bps": round(measured_bps, 1),
        "alt_codec": encode.ALT_FORMAT,
        "alt_compression": alt_compression,
        "alt_measured_bps": round(alt_measured_bps, 1),
        "seed": args.seed,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    # Of the seven corpora, ia-78rpm is the only one whose membership depends
    # on which remote files answered rather than on an index, so a re-run
    # drifts: the first full build of this cache differed from the manifest by
    # 38 clips in each direction, which would have put the AASIST numbers on a
    # slightly different test set than the rest of the paper. Pin it to the
    # manifest. A run with its own --seed or --limit is not trying to match
    # the published set, so it keeps the original behaviour.
    by_corpus = _manifest_by_corpus()
    pin = None
    if (not args.no_pin and limit is None
            and args.seed == ap.get_default("seed")):
        pin = by_corpus.get("ia-78rpm") or None
        if pin:
            print(f"pinning ia-78rpm to the {len(pin)} clips in "
                  f"{MANIFEST.relative_to(corpora.PROJECT_ROOT)}", flush=True)

    keep: dict[str, list] = {}
    if args.resume:
        if pin is None:
            raise SystemExit(
                "--resume only applies to a pinned corpus: without a pin there "
                "is no list of clips to compare the cache against, so there is "
                "no way to tell a missing clip from one that was never wanted.")
        path = args.out / "ia-78rpm.npz"
        if path.exists():
            rows, prior = _cached_rows(path)
            differs = [key for key in ("mp3_compression", "alt_compression",
                                       "sample_rate", "nb_samp", "seed")
                       if prior.get(key) != meta.get(key)]
            if differs:
                raise SystemExit(
                    f"{path} was built under different settings "
                    f"({', '.join(differs)} differ), so its clips cannot be "
                    f"merged with new ones. Re-run without --resume.")
            keep["ia-78rpm"] = rows
            have = {r[0]["uid"] for r in rows}
            pin = pin - have
            print(f"resuming: {len(have)} clip(s) already cached, "
                  f"{len(pin)} still to fetch", flush=True)
            if not pin:
                print("nothing missing; cache already matches the pin")
                return 0
    totals = {"clips": 0, "failed": 0}
    seen: list[tuple[str, str]] = []
    corpora_seen: set[str] = set()
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, stream in builder._streams(limit, args.seed,
                                             pin_78rpm=pin):
            if only and name not in only:
                continue
            t0 = time.time()
            rows, pending, n_in = [], [], 0
            try:
                for ref, y, sr in stream:
                    n_in += 1
                    pending.append(pool.submit(
                        _wave_views, ref.as_dict(), y.astype(np.float32),
                        int(sr), compression, alt_compression))
                    if len(pending) >= args.workers * 4:
                        rows += _drain(pending, totals)
                        pending = []
            except Exception as exc:
                print(f"  {name}: stream stopped early: {exc}", flush=True)
            rows += _drain(pending, totals)
            fetched = len(rows)
            rows += keep.pop(name, [])
            if not rows:
                print(f"  {name}: no clips", flush=True)
                continue
            if fetched != len(rows):
                print(f"  {name}: {fetched} new + {len(rows) - fetched} kept",
                      flush=True)
            _write(args.out / f"{name}.npz", name, rows, meta)
            seen += [(r[0]["uid"], r[0]["corpus"]) for r in rows]
            corpora_seen |= {r[0]["corpus"] for r in rows}
            totals["clips"] += len(rows)
            mb = (args.out / f"{name}.npz").stat().st_size / 1e6
            print(f"  {name}: {fetched}/{n_in} fetched, {len(rows)} cached "
                  f"in {time.time()-t0:.0f}s  {mb:,.0f} MB", flush=True)

    print(f"\n{totals['clips']} clips, {totals['failed']} failed, "
          f"{time.time()-t_all:.0f}s total")

    # The cache is only useful if it describes the same clips the features and
    # the partition describe. Saying so here is cheaper than discovering a
    # mismatch halfway through a fine-tuning run.
    if by_corpus and limit is None:
        _check_manifest(seen, by_corpus, corpora_seen)
        if not only:
            print(f"run {sys.argv[0]} --verify to record the whole cache's "
                  f"agreement in "
                  f"{RECORD.relative_to(corpora.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
