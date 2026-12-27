#!/usr/bin/env python3
"""
Stream every corpus once and write the feature matrices the whole study rests on.

Nothing is downloaded. Audio is pulled clip by clip -- a byte range inside a
remote ZIP for the AI class, a position in a live tar stream for the rest --
decoded in memory, reduced to feature vectors, and dropped. Peak disk use is
the few megabytes of output.

Three views of every clip are produced in the same pass, because the question
the paper has to answer cannot be settled by one of them alone:

``raw44``
    The protocol as usually described: everything resampled to 44.1 kHz, 32
    psycho-acoustic features. This reproduces the headline numbers.

``match16``
    The control. Every SONICS clip is MPEG2 Layer III at 16 kHz with a mean
    bit rate of 36,889 bps, so the AI class carries no energy above 8 kHz at
    all, while GTZAN is 22.05 kHz. A classifier separating AI music from
    GTZAN can therefore succeed on "where does the spectrum stop?" and learn
    nothing about Suno or Udio. In this view the bona-fide class is put
    through the AI class's channel -- resampled to 16 kHz and round-tripped
    through MP3 at a calibrated bit rate -- and the AI class is left exactly
    as the generator encoded it, so each side carries one codec generation.
    If TPR survives here, the fingerprint is real. If it collapses, the
    headline number was measuring the channel.

``mel`` / ``mel16``
    64-band log-mel spectrograms of the same two signals, 313 frames each,
    stored as float16. These exist so the confound can be tested against a
    *learned* representation as well as a hand-crafted one. The obvious
    objection to the whole argument is that 32 psycho-acoustic descriptors
    are simply too weak, and that a convolutional model would learn the real
    generator artifacts instead of the channel. Mel bands are computed over
    each view's own full band -- up to 22.05 kHz for ``raw44``, up to 8 kHz
    for ``match16`` -- which is what a practitioner would do, and which leaves
    the band edge visible in exactly one of them.

``alt16``
    The control's own control. A matched channel is still a channel: the
    bona-fide side carries LAME at a calibrated quality while the AI side
    carries whatever encoder the generator shipped with, and a model strong
    enough to read that difference scores highly under the control while
    knowing nothing about any generator. In this view the bona-fide side is
    round-tripped through Ogg Vorbis instead -- a codec no model in the study
    was fitted on, at the same 16 kHz and the same measured bit rate -- and
    the AI side is again left exactly as it was. Nothing about the generators
    differs between ``match16`` and ``alt16``, so a detector that reads the
    generator should score the same on both, and a detector that reads the
    negative class's codec should collapse on the second.

``band`` / ``band16``
    Seven descriptors of where the energy stops and nothing else: no MFCCs,
    no jitter, no shimmer. A classifier handed only these is being asked
    whether the channel alone separates the classes. It is computed on both
    signals, because one view cannot settle anything: a high score on the raw
    signal localises the confound, and only a chance-level score on the
    matched signal shows the control actually removed it.

Running it::

    python scripts/01_build_features.py --pilot          # ~40 clips/corpus
    python scripts/01_build_features.py --workers 8      # the real pass

Output lands in ``data/features_v3/<corpus>.npz`` plus a line per clip in
``manifest/clips.jsonl``, which records exactly which archive member every
vector came from so the selection can be reproduced even if upstream changes.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

# Set before numpy is imported anywhere. Each worker process gets one BLAS
# thread: with eight workers the nested thread pools oversubscribe ten cores
# and Apple's Accelerate backend faults rather than degrading. This is the
# same backend behind the "overflow encountered in matmul" warnings this
# project has seen before.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import corpora, encode, features  # noqa: E402

OUT_DIR = corpora.PROJECT_ROOT / "data" / "features_v3"
MANIFEST = corpora.PROJECT_ROOT / "manifest" / "clips.jsonl"

# yin, not pyin: jitter here is YIN-based, and pyin costs roughly 27x more
# for a precision this study makes no claim about.
F0_METHOD = "yin"

VIEWS = ("raw44", "match16", "alt16", "band", "band16")

# Both views are framed to the same number of columns despite their different
# sample rates, so one network definition fits both. Hop length is derived per
# clip rather than fixed, which is the only way 44.1 kHz and 16 kHz signals of
# equal duration can yield equal frame counts.
N_MELS, N_FRAMES = 64, 313


def _logmel(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    hop = max(1, len(y) // N_FRAMES)
    m = librosa.feature.melspectrogram(
        y=np.ascontiguousarray(y), sr=sr, n_fft=2048, hop_length=hop,
        n_mels=N_MELS, fmin=20.0, fmax=sr / 2, power=2.0)
    m = librosa.power_to_db(m, ref=np.max)
    if m.shape[1] < N_FRAMES:
        m = np.pad(m, ((0, 0), (0, N_FRAMES - m.shape[1])), mode="edge")
    return m[:, :N_FRAMES].astype(np.float16)


def _views(ref_dict: dict, y: np.ndarray, sr: int, compression: float,
           alt_compression: float):
    """The feature views of one clip. Runs in a worker process."""
    import librosa

    warnings.simplefilter("ignore")

    # Whether the encoding-matched views have anything to do is a property of
    # the channel the clip arrived in, not of its label: SONICS audio is born
    # inside the AI class's own MP3 encoder, while FakeMusicCaps is just as
    # synthetic and arrives uncompressed.
    native_channel = ref_dict.get("channel", "native") != "sonics-mp3"
    if not native_channel and ref_dict["label"] != 1:
        raise ValueError(f"{ref_dict['uid']}: channel sonics-mp3 on a "
                         f"bona-fide clip")

    # view 1 -- the protocol as written: everything at 44.1 kHz
    y44 = (y if sr == features.TARGET_SR else
           librosa.resample(y, orig_sr=sr, target_sr=features.TARGET_SR,
                            res_type="soxr_hq"))
    x44 = features.extract(
        features.AudioClip(y44, features.TARGET_SR, ref_dict["corpus"],
                           ref_dict["offset_s"], ref_dict["duration_s"]),
        f0_method=F0_METHOD)

    # view 2 -- the control. The AI class already went through the generator's
    # 16 kHz MP3 encoder exactly once, so it is left alone; putting it through
    # a second round trip would give one class two codec generations and the
    # other one, which is the confound again with the sign flipped.
    if native_channel:
        y16, sr16 = encode.match_channel(y, sr, compression=compression)
    else:
        y16, sr16 = y, sr
    x16 = features.extract(
        features.AudioClip(y16, sr16, ref_dict["corpus"],
                           ref_dict["offset_s"], ref_dict["duration_s"]),
        f0_method=F0_METHOD)

    # view 3 -- the codec swap. Only the bona-fide side moves, and only to a
    # codec nothing was fitted on; the AI side is byte-identical to view 2, so
    # any change in a score between the two views is attributable to the
    # negative class's encoder and to nothing else.
    if native_channel:
        y_alt, sr_alt = encode.match_channel(
            y, sr, compression=alt_compression, codec_format="vorbis")
    else:
        y_alt, sr_alt = y16, sr16
    x_alt = features.extract(
        features.AudioClip(y_alt, sr_alt, ref_dict["corpus"],
                           ref_dict["offset_s"], ref_dict["duration_s"]),
        f0_method=F0_METHOD)

    # view 4 -- the confound probe, on both signals. On the raw signal it
    # says how much of the class boundary the recording channel can account
    # for by itself; on the matched signal it says whether the control
    # actually closed that gap. Reporting only the first would be the same
    # mistake as reporting only raw44.
    band_raw = encode.band_only_features(y, sr)
    band_matched = encode.band_only_features(y16, sr16)

    # view 5 -- the same signals as spectrograms, for the learned baseline
    mel_raw = _logmel(y44, features.TARGET_SR)
    mel_matched = _logmel(y16, sr16)
    mel_alt = _logmel(y_alt, sr_alt) if native_channel else mel_matched
    return (ref_dict, x44, x16, x_alt, band_raw, band_matched,
            mel_raw, mel_matched, mel_alt)


def _streams(limit: int | None, seed: str, pin_78rpm=None):
    """(name, iterator) for every corpus in the protocol.

    ``pin_78rpm`` is handed straight to :func:`corpora.stream_78rpm`. Only
    that corpus takes one, because it is the only corpus whose membership
    depends on which remote files answered: the rest select from an index and
    come out the same every time. A later pass that must land on exactly the
    clips the features were built from -- the waveform cache in
    ``scripts/09_build_waveforms.py`` -- names them instead of a count.
    """
    n = (lambda target: target if limit is None else min(target, limit))

    def sonics():
        refs = corpora.plan_ai_class(seed=seed)
        if limit is not None:
            # keep the role mix in a pilot instead of taking the first N
            kept, per = [], {}
            for r in sorted(refs, key=lambda r: r.uid):
                k = (r.corpus, r.split_hint)
                if per.get(k, 0) >= max(1, limit // 4):
                    continue
                per[k] = per.get(k, 0) + 1
                kept.append(r)
            refs = kept
        yield from corpora.stream_sonics(refs)

    return [
        ("sonics", sonics()),
        ("gtzan", corpora.stream_gtzan(n(1_000), seed=seed)),
        ("speech-commands", corpora.stream_speech_commands(n(2_500), seed=seed)),
        ("librispeech", corpora.stream_librispeech(n(2_900), per_speaker=40,
                                                   seed=seed)),
        ("fsdd", corpora.stream_fsdd(n(600))),
        # archive.org answers slowly, so this corpus gets more threads than
        # the rest; it is also the only bona-fide music that is itself
        # band-limited, which makes it the sharpest test in the set.
        ("ia-78rpm", corpora.stream_78rpm(n(320), seed=seed, workers=12,
                                          only=pin_78rpm)),
        # generators SONICS keeps out of training; same channel, different
        # model. Never used for fitting -- only exp_heldout reads these.
        ("sonics-heldout", _heldout(limit, seed)),
        # A second AI class from five other generators, distributed
        # uncompressed, so the codec can be moved with the generator held
        # fixed. Also never fitted on: split_hint "crossdata" leaves these
        # clips out of every partition, as the held-out generators are.
        ("fakemusiccaps", corpora.stream_fakemusiccaps(
            200 if limit is None else max(2, limit // 5), seed=seed)),
    ]


def _heldout(limit, seed):
    refs = corpora.plan_heldout_generators(
        n_ids_each=200 if limit is None else max(4, limit // 3), seed=seed)
    yield from corpora.stream_sonics(refs)


def calibrate_alt(seed: str) -> tuple[float, float]:
    """Fit the Vorbis quality dial to the same bit rate as the MP3 control.

    The codec swap is only interpretable if the bit rate holds still, since a
    swap that also moved the bit rate would confound the codec with the
    amount of compression. Calibrated on the same real GTZAN clip as the MP3
    control, and the measured value is reported beside it.
    """
    import librosa

    for ref, y, sr in corpora.stream_gtzan(1, seed=seed):
        y16 = librosa.resample(y, orig_sr=sr, target_sr=encode.SONICS_SR,
                               res_type="soxr_hq")
        return encode.calibrate_compression(
            y16, encode.SONICS_SR, fmt=encode.ALT_FORMAT,
            subtype=encode.ALT_SUBTYPE, bitrate_mode=None,
            grid=encode.ALT_COMPRESSION_GRID)
    raise RuntimeError("calibration needs one GTZAN clip and got none")


def calibrate(seed: str) -> tuple[float, float]:
    """Fit the MP3 quality dial to SONICS's measured bit rate, on real audio.

    Done once, on GTZAN rather than on a synthetic signal, because the encoder
    spends bits according to content and a calibration on noise would not
    transfer. The measured value is reported next to SONICS's 36,889 bps so a
    reader can see how close "matched" actually was.
    """
    import librosa

    for ref, y, sr in corpora.stream_gtzan(1, seed=seed):
        y16 = librosa.resample(y, orig_sr=sr, target_sr=encode.SONICS_SR,
                               res_type="soxr_hq")
        return encode.calibrate_compression(y16, encode.SONICS_SR)
    raise RuntimeError("calibration needs one GTZAN clip and got none")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--pilot", action="store_true",
                    help="~40 clips per corpus, to prove the pass end to end")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", default="mergen-2026")
    ap.add_argument("--only", default=None, help="comma-separated corpus names")
    ap.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--manifest", type=pathlib.Path, default=None,
                    help="where to write the clip manifest; defaults to "
                         "manifest/clips.jsonl for a build into the project "
                         "feature directory, and to clips.jsonl beside the "
                         "features otherwise")
    args = ap.parse_args()

    limit = 40 if args.pilot else args.limit
    args.out.mkdir(parents=True, exist_ok=True)
    # A build that writes its features somewhere else must not rewrite the
    # manifest that describes the real ones. Side-by-side rebuilds are how the
    # pass gets checked for determinism, and a clobbered manifest would leave
    # the project describing clips it no longer holds.
    manifest = args.manifest or (
        MANIFEST if args.out.resolve() == OUT_DIR.resolve()
        else args.out / "clips.jsonl")
    manifest.parent.mkdir(parents=True, exist_ok=True)

    compression, measured_bps = calibrate(args.seed)
    print(f"MP3 calibration: compression={compression} -> {measured_bps:,.0f} bps "
          f"(SONICS mean {encode.SONICS_MEAN_BITRATE:,})", flush=True)
    alt_compression, alt_measured_bps = calibrate_alt(args.seed)
    print(f"Vorbis calibration: compression={alt_compression} -> "
          f"{alt_measured_bps:,.0f} bps", flush=True)

    only = set(args.only.split(",")) if args.only else None
    manifest_rows: list[dict] = []
    totals = {"clips": 0, "failed": 0}
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, stream in _streams(limit, args.seed):
            if only and name not in only:
                continue
            t0 = time.time()
            rows, pending = [], []
            n_in = 0
            try:
                for ref, y, sr in stream:
                    n_in += 1
                    pending.append(pool.submit(_views, ref.as_dict(),
                                               y.astype(np.float32), int(sr),
                                               compression, alt_compression))
                    if len(pending) >= args.workers * 4:
                        rows += _drain(pending, totals)
                        pending = []
            except Exception as exc:
                print(f"  {name}: stream stopped early: {exc}", flush=True)
            rows += _drain(pending, totals)

            if not rows:
                print(f"  {name}: no clips", flush=True)
                continue
            _write(args.out / f"{name}.npz", name, rows, compression,
                   measured_bps, alt_compression, alt_measured_bps, args.seed)
            manifest_rows += [r[0] for r in rows]
            totals["clips"] += len(rows)
            print(f"  {name}: {len(rows)}/{n_in} clips in {time.time()-t0:.0f}s"
                  f" -> {args.out / (name + '.npz')}", flush=True)

    # A run with --only must not delete the rows it did not touch, otherwise
    # the manifest stops describing the feature files sitting next to it.
    kept = []
    if manifest.exists():
        touched = {r["corpus"] for r in manifest_rows}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("corpus") not in touched:
                kept.append(row)
    with manifest.open("w", encoding="utf-8") as fh:
        for r in sorted(kept + manifest_rows, key=lambda r: r["uid"]):
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    print(f"\n{totals['clips']} clips, {totals['failed']} failed, "
          f"{time.time()-t_all:.0f}s total")
    print(f"manifest: {manifest}")
    return 0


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


def _write(path: pathlib.Path, corpus: str, rows: list, compression: float,
           measured_bps: float, alt_compression: float,
           alt_measured_bps: float, seed: str) -> None:
    rows = sorted(rows, key=lambda r: r[0]["uid"])
    refs = [r[0] for r in rows]
    np.savez_compressed(
        path,
        X_raw44=np.vstack([r[1] for r in rows]).astype(np.float64),
        X_match16=np.vstack([r[2] for r in rows]).astype(np.float64),
        X_alt16=np.vstack([r[3] for r in rows]).astype(np.float64),
        X_band=np.vstack([r[4] for r in rows]).astype(np.float64),
        X_band16=np.vstack([r[5] for r in rows]).astype(np.float64),
        M_raw44=np.stack([r[6] for r in rows]),
        M_match16=np.stack([r[7] for r in rows]),
        M_alt16=np.stack([r[8] for r in rows]),
        uid=np.array([r["uid"] for r in refs]),
        group=np.array([r["group"] for r in refs]),
        label=np.array([r["label"] for r in refs], dtype=np.int8),
        domain=np.array([r["domain"] for r in refs]),
        corpus=np.array([r["corpus"] for r in refs]),
        split_hint=np.array([r["split_hint"] for r in refs]),
        generator=np.array([r["generator"] for r in refs]),
        offset_s=np.array([r["offset_s"] for r in refs], dtype=np.float64),
        feature_names=np.array(features.FEATURE_NAMES),
        band_feature_names=np.array(encode.BAND_FEATURE_NAMES),
        meta=np.array([json.dumps({
            "corpus": corpus,
            "f0_method": F0_METHOD,
            "raw_sr": features.TARGET_SR,
            "matched_sr": encode.SONICS_SR,
            "mp3_compression": compression,
            "mp3_measured_bps": measured_bps,
            "alt_codec": f"{encode.ALT_FORMAT}/{encode.ALT_SUBTYPE}",
            "alt_compression": alt_compression,
            "alt_measured_bps": alt_measured_bps,
            "sonics_mean_bps": encode.SONICS_MEAN_BITRATE,
            "seed": seed,
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })]),
    )


if __name__ == "__main__":
    raise SystemExit(main())
