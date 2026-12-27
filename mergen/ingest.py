"""
Download corpora, extract features, cache them.

Designed around a hard constraint: SONICS is ~35 GB of audio and this machine
has ~18 GB free. With ``--stream`` each archive is downloaded, unpacked,
reduced to its 32-dim feature vectors, and then deleted before the next one
starts, so peak disk use is roughly one archive (~4 GB) rather than the whole
corpus. The cached features are a few MB.

Layout (all under --root, default ./data):

    data/raw/<key>/<file>           downloaded archive, resumable
    data/extracted/<key>/...        unpacked audio (removed under --stream)
    data/features/<key>.npz         cached feature matrix + provenance
    data/ingest.log                 what ran, when, and with what checksum

Each archive unpacks into its own fresh directory and is only ever read by
path; nothing is executed from it.

Examples
--------
    # tables first -- small, and they decide what else is needed
    python mergen/ingest.py --sources tables

    # the real work, under the disk constraint
    python mergen/ingest.py --sources primary --stream --workers 8

    # one archive, keeping the audio
    python mergen/ingest.py --sources sonics-fake-part-01
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import features, sources  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
SAFE_MARGIN_MB = 2_000  # refuse to start an archive without this much headroom


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _log(root: pathlib.Path, event: str, **fields) -> None:
    rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
           "event": event, **fields}
    with open(root / "ingest.log", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def free_mb(path: pathlib.Path) -> int:
    st = os.statvfs(path)
    return int(st.f_bavail * st.f_frsize / 1_048_576)


def human(mb: float) -> str:
    return f"{mb/1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def download(src: sources.Source, dest_dir: pathlib.Path,
             root: pathlib.Path) -> pathlib.Path:
    """Resumable download via curl. Returns the file path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = src.url.rstrip("/").split("/")[-1].split("?")[0]
    dest = dest_dir / name

    if dest.exists() and src.approx_mb:
        got = dest.stat().st_size / 1_048_576
        if got >= src.approx_mb * 0.97:
            print(f"    already downloaded ({human(got)})")
            return dest

    print(f"    downloading {src.url}", flush=True)
    t0 = time.time()
    # A progress bar redirected to a file produces megabytes of carriage
    # returns, so only ask for one when stdout is a terminal.
    meter = "--progress-bar" if sys.stdout.isatty() else "--no-progress-meter"
    proc = subprocess.run(
        ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
         "-C", "-", meter, "-o", str(dest), src.url],
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"download failed for {src.key} (curl {proc.returncode})")

    size_mb = dest.stat().st_size / 1_048_576
    digest = _sha256(dest)
    print(f"    {human(size_mb)} in {time.time()-t0:.0f}s  sha256 {digest[:16]}...")
    _log(root, "download", key=src.key, bytes=dest.stat().st_size,
         sha256=digest, url=src.url)
    return dest


def _sha256(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _safe_members(names, base: pathlib.Path):
    """Reject absolute paths and traversal before extracting."""
    for n in names:
        target = (base / n).resolve()
        if not str(target).startswith(str(base.resolve())):
            raise RuntimeError(f"unsafe path in archive: {n}")


def unpack(archive: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """Unpack into a fresh directory, refusing traversal entries."""
    if dest.exists() and any(dest.iterdir()):
        print(f"    already unpacked at {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"    unpacking -> {dest}")

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            _safe_members(z.namelist(), dest)
            z.extractall(dest)
    elif archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            _safe_members(t.getnames(), dest)
            t.extractall(dest)
    else:
        raise RuntimeError(f"unknown archive type: {archive.name}")
    return dest


def audio_files(root_dir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in root_dir.rglob("*")
                  if p.suffix.lower() in AUDIO_EXT and p.is_file())


# ---------------------------------------------------------------------------
# feature extraction
# ---------------------------------------------------------------------------

def _one(args) -> tuple[str, np.ndarray | None, float, str | None]:
    path, offset_s, duration_s, f0_method = args
    try:
        clip = features.load_clip(path, offset_s=offset_s, duration_s=duration_s)
        return (str(path), features.extract(clip, f0_method=f0_method),
                features.band_energy_ratio(clip, 8_000), None)
    except Exception as exc:
        return (str(path), None, float("nan"), f"{type(exc).__name__}: {exc}")


def extract_dir(
    audio_root: pathlib.Path,
    out_npz: pathlib.Path,
    *,
    label: int | None,
    source_key: str,
    workers: int,
    clip_seconds: float,
    offset_seconds: float,
    f0_method: str,
    limit: int | None = None,
) -> int:
    """Extract features for every audio file under ``audio_root``.

    ``clip_seconds`` is recorded in the cache. Every latency figure in the
    paper has to state it: "0.08 ms per sample" means nothing without knowing
    what a sample is.

    ``band_8k`` is stored alongside the features so the bandwidth confound
    (comment 2) can be measured on exactly the audio the model sees.
    """
    paths = audio_files(audio_root)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise RuntimeError(f"no audio found under {audio_root}")

    print(f"    {len(paths)} file(s), {workers} worker(s), "
          f"{clip_seconds:g}s clips, f0={f0_method}")
    jobs = [(p, offset_seconds, clip_seconds, f0_method) for p in paths]

    rows, vecs, bands, errors = [], [], [], []
    done = 0
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for name, vec, band, err in pool.map(_one, jobs, chunksize=8):
            done += 1
            if err:
                errors.append(f"{name}: {err}")
            else:
                rows.append(name)
                vecs.append(vec)
                bands.append(band)
            if done % 250 == 0 or done == len(jobs):
                rate = done / max(time.time() - t0, 1e-9)
                eta = (len(jobs) - done) / max(rate, 1e-9)
                print(f"      {done}/{len(jobs)}  {rate:.1f}/s  "
                      f"eta {eta/60:.1f} min", flush=True)

    if not vecs:
        raise RuntimeError(f"every file failed under {audio_root}")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        paths=np.array(rows),
        features=np.vstack(vecs),
        band_8k=np.array(bands, dtype=float),
        feature_names=np.array(features.FEATURE_NAMES),
        label=np.array([] if label is None else [label]),
        source_key=np.array([source_key]),
        clip_seconds=np.array([clip_seconds]),
        offset_seconds=np.array([offset_seconds]),
        f0_method=np.array([f0_method]),
        n_failed=np.array([len(errors)]),
    )
    if errors:
        (out_npz.with_suffix(".errors.txt")
         ).write_text("\n".join(errors), encoding="utf-8")
        print(f"    {len(errors)} file(s) failed -> "
              f"{out_npz.with_suffix('.errors.txt').name}")
    print(f"    cached {len(vecs)} vectors -> {out_npz}")
    return len(vecs)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def resolve_sources(spec: list[str]) -> list[sources.Source]:
    keys: list[str] = []
    for s in spec:
        if s == "primary":
            keys += [*sources.PRIMARY_AI, *sources.PRIMARY_HUMAN]
        elif s == "tables":
            keys += list(sources.PRIMARY_TABLES)
        elif s == "speech-control":
            keys += list(sources.SPEECH_CONTROL)
        elif s == "ai":
            keys += list(sources.PRIMARY_AI)
        elif s == "human":
            keys += list(sources.PRIMARY_HUMAN)
        else:
            keys.append(s)
    seen, out = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(sources.get(k))
    return out


def run_source(src: sources.Source, args, root: pathlib.Path) -> None:
    print(f"\n[{src.key}]  {src.licence}")
    if src.note:
        print(f"    note: {src.note.splitlines()[0]}")

    raw_dir = root / "raw" / src.key
    archive = download(src, raw_dir, root)

    if not src.provides_audio or src.kind == "metadata":
        print("    metadata only -- no feature extraction")
        return

    out_npz = root / "features" / f"{src.key}.npz"
    if out_npz.exists() and not args.force:
        print(f"    features already cached at {out_npz} (--force to redo)")
        if args.stream:
            _cleanup(raw_dir, root / "extracted" / src.key, root, src.key)
        return

    ext_dir = root / "extracted" / src.key
    unpack(archive, ext_dir)
    n = extract_dir(
        ext_dir, out_npz,
        label=src.label, source_key=src.key, workers=args.workers,
        clip_seconds=args.clip_seconds, offset_seconds=args.offset_seconds,
        f0_method=args.f0_method, limit=args.limit,
    )
    _log(root, "features", key=src.key, n=n,
         clip_seconds=args.clip_seconds, f0_method=args.f0_method)

    if args.stream:
        _cleanup(raw_dir, ext_dir, root, src.key)


def _cleanup(raw_dir: pathlib.Path, ext_dir: pathlib.Path,
             root: pathlib.Path, key: str) -> None:
    freed = 0
    for d in (ext_dir, raw_dir):
        if d.exists():
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d)
    print(f"    --stream: removed audio, freed {human(freed/1_048_576)}")
    _log(root, "cleanup", key=key, freed_bytes=freed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data", help="working directory")
    ap.add_argument("--sources", nargs="+", default=["tables"],
                    help="keys, or: tables | primary | ai | human | speech-control")
    ap.add_argument("--stream", action="store_true",
                    help="DELETE each archive and its unpacked audio once "
                         "features are cached. Required on a small disk.")
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--clip-seconds", type=float, default=30.0,
                    help="excerpt length per sample (default 30 s)")
    ap.add_argument("--offset-seconds", type=float, default=0.0)
    ap.add_argument("--f0-method", choices=("pyin", "yin"), default="pyin",
                    help="F0 tracker for jitter/shimmer. pyin is the default "
                         "and ~27x slower; yin is for iterating. The choice "
                         "is stored in the cache and must be stated in the "
                         "paper.")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap files per source (for a smoke test)")
    ap.add_argument("--force", action="store_true",
                    help="re-extract even if a cache exists")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    args = ap.parse_args()

    if args.list:
        print(sources.licence_table())
        return 0

    root = pathlib.Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "features").mkdir(exist_ok=True)

    todo = resolve_sources(args.sources)
    need = sum(s.approx_mb or 0 for s in todo)
    have = free_mb(root)

    print(f"root        {root}")
    print(f"sources     {len(todo)}")
    print(f"disk free   {human(have)}")
    print(f"download    ~{human(need)} total"
          f"{' (streamed, peak ~one archive)' if args.stream else ''}")

    if not args.stream and need > have - SAFE_MARGIN_MB:
        print(f"\nREFUSING: {human(need)} will not fit in {human(have)}.")
        print("Re-run with --stream to delete each archive after its features "
              "are cached, or free space first.")
        return 2

    biggest = max((s.approx_mb or 0) for s in todo) if todo else 0
    if biggest > have - SAFE_MARGIN_MB:
        print(f"\nREFUSING: the largest single archive is {human(biggest)} "
              f"and only {human(have)} is free.")
        return 2

    failures = []
    for src in todo:
        try:
            run_source(src, args, root)
        except KeyboardInterrupt:
            print("\ninterrupted")
            return 130
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            _log(root, "error", key=src.key, error=str(exc))
            failures.append(src.key)

    print(f"\ndone. {len(todo)-len(failures)}/{len(todo)} source(s) ok")
    if failures:
        print(f"failed: {', '.join(failures)}")
    print(f"features in {root/'features'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
