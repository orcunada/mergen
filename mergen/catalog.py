"""
Turn corpus metadata into ``Sample`` records with correct isolation groups.

Two corpora, two different group keys, and one rule that matters more than
either: a group is whatever must not straddle a split.

* SONICS (AI class). The group is the song id. Songs are independently
  generated, so one song per group is right. The official ``split`` column
  is honoured rather than re-derived, because SONICS deliberately holds three
  generators out of training entirely -- ``chirp-v3``, ``chirp-v2-xxl-alpha``
  and ``udio-30s`` appear only in valid/test. That turns cross-generator
  generalisation from an accident into a designed condition, so a result on
  those three generators is a held-out measurement and must be read as one.

* FMA (human class). The group is the **artist id**, not the track id. Two
  tracks by one artist share recording chain, mastering and voice; splitting
  them across partitions leaks.

Nothing here reads audio. It only decides what exists and where it belongs.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Iterable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen.splits import (  # noqa: E402
    PARTITIONS, Partition, Sample, _assert_group_isolation, summarise,
    write_manifest,
)

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise ImportError("pandas is required: pip install pandas") from exc


AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg", ".m4a")

# SONICS 'algorithm' -> the generator family we report in the paper.
GENERATOR_FAMILY = {
    "chirp-v2-xxl-alpha": "suno-v2",
    "chirp-v3": "suno-v3",
    "chirp-v3.5": "suno-v3.5",
    "udio-30s": "udio-30s",
    "udio-120s": "udio-120s",
}

# Generators SONICS keeps out of training. Reporting these separately is the
# cross-generator generalisation result.
UNSEEN_IN_TRAINING = ("suno-v2", "suno-v3", "udio-30s")

SONICS_SPLIT_MAP = {"train": "train", "valid": "dev", "test": "test"}


def _index_audio(audio_root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Map bare filename stem -> path, for every audio file under a root."""
    out: dict[str, pathlib.Path] = {}
    for p in audio_root.rglob("*"):
        if p.suffix.lower() in AUDIO_EXT and p.is_file():
            out.setdefault(p.stem, p)
    return out


# ---------------------------------------------------------------------------
# SONICS
# ---------------------------------------------------------------------------

def from_sonics(
    fake_csv: str | pathlib.Path,
    audio_root: str | pathlib.Path,
    *,
    generators: Iterable[str] | None = None,
    require_audio: bool = True,
) -> dict[Partition, list[Sample]]:
    """Build AI-class samples, honouring the official SONICS splits.

    ``generators`` filters by family name (see ``GENERATOR_FAMILY``); None
    keeps all. ``require_audio`` drops rows whose file is not on disk, which
    is the normal case while only some archive parts have been ingested.
    """
    df = pd.read_csv(fake_csv, low_memory=False)
    df["family"] = df["algorithm"].map(GENERATOR_FAMILY)
    unknown = df.loc[df["family"].isna(), "algorithm"].unique()
    if len(unknown):
        raise ValueError(f"unmapped algorithm values: {list(unknown)}")

    if generators is not None:
        wanted = set(generators)
        bad = wanted - set(GENERATOR_FAMILY.values())
        if bad:
            raise ValueError(f"unknown generator(s): {sorted(bad)}")
        df = df[df["family"].isin(wanted)]

    index = _index_audio(pathlib.Path(audio_root))

    out: dict[Partition, list[Sample]] = {p: [] for p in PARTITIONS}
    missing = 0
    for row in df.itertuples(index=False):
        stem = pathlib.Path(str(row.filename)).stem
        path = index.get(stem)
        if path is None:
            missing += 1
            if require_audio:
                continue
            path = pathlib.Path(audio_root) / f"{stem}.mp3"

        part = SONICS_SPLIT_MAP.get(str(row.split))
        if part is None:
            raise ValueError(f"unexpected split value {row.split!r}")

        out[part].append(Sample(
            path=path,
            label=1,
            group=f"sonics:{stem}",
            source=f"sonics-{row.family}",
        ))

    if missing:
        print(f"  sonics: {missing} row(s) without audio on disk"
              f"{' (skipped)' if require_audio else ' (kept)'}")
    _assert_group_isolation(out)
    return out


# ---------------------------------------------------------------------------
# FMA
# ---------------------------------------------------------------------------

def _fma_tracks(metadata_dir: pathlib.Path) -> pd.DataFrame:
    """Read fma_metadata/tracks.csv, which has a two-level header."""
    path = pathlib.Path(metadata_dir)
    if path.is_dir():
        hits = list(path.rglob("tracks.csv"))
        if not hits:
            raise FileNotFoundError(f"tracks.csv not found under {path}")
        path = hits[0]
    return pd.read_csv(path, index_col=0, header=[0, 1], low_memory=False)


def from_fma(
    metadata_dir: str | pathlib.Path,
    audio_root: str | pathlib.Path,
    *,
    genres: Iterable[str] | None = None,
    exclude_instrumental: bool = True,
    require_audio: bool = True,
) -> list[Sample]:
    """Build human-class samples, grouped by artist.

    ``exclude_instrumental`` drops the Instrumental genre. Every SONICS fake
    song has vocals (``no_vocal`` is False for all 49,074), so leaving purely
    instrumental human tracks in would hand the classifier "has a voice" as a
    free discriminator -- a second confound of exactly the kind this study
    measures.

    Returns a flat list; partitioning is done by ``splits.build_splits`` so
    that artist isolation is enforced there.
    """
    tracks = _fma_tracks(metadata_dir)
    genre_col = tracks[("track", "genre_top")]
    artist_col = tracks[("artist", "id")]

    keep = genre_col.notna()
    if exclude_instrumental:
        keep &= genre_col.str.lower() != "instrumental"
    if genres is not None:
        wanted = {g.lower() for g in genres}
        keep &= genre_col.str.lower().isin(wanted)
    sel = tracks[keep]

    index = _index_audio(pathlib.Path(audio_root))

    out: list[Sample] = []
    missing = 0
    for track_id, artist_id, genre in zip(
        sel.index, artist_col[keep], genre_col[keep]
    ):
        stem = f"{int(track_id):06d}"
        path = index.get(stem)
        if path is None:
            missing += 1
            if require_audio:
                continue
            path = pathlib.Path(audio_root) / f"{stem}.mp3"
        out.append(Sample(
            path=path,
            label=0,
            group=f"fma-artist:{int(artist_id)}",
            source=f"fma:{str(genre).lower()}",
        ))

    if missing:
        print(f"  fma: {missing} track(s) without audio on disk"
              f"{' (skipped)' if require_audio else ' (kept)'}")
    return out


# ---------------------------------------------------------------------------
# combining
# ---------------------------------------------------------------------------

def combine(
    ai_parts: dict[Partition, list[Sample]],
    human_parts: dict[Partition, list[Sample]],
    *,
    manifest_path: str | pathlib.Path | None = None,
    seed: int = 0,
    hash_files: bool = True,
) -> dict[Partition, list[Sample]]:
    """Merge the two class partitions, re-check isolation, write the manifest."""
    out: dict[Partition, list[Sample]] = {
        p: [*ai_parts.get(p, []), *human_parts.get(p, [])] for p in PARTITIONS
    }
    _assert_group_isolation(out)
    if manifest_path is not None:
        write_manifest(out, seed=seed, path=manifest_path,
                       holdout_sources=(), hash_files=hash_files)
    return out


def generator_breakdown(parts: dict[Partition, list[Sample]]) -> str:
    """Per-generator, per-partition counts, as a table."""
    rows: dict[str, dict[str, int]] = {}
    for part, items in parts.items():
        for s in items:
            rows.setdefault(s.source, {p: 0 for p in PARTITIONS})[part] += 1
    width = max((len(k) for k in rows), default=10)
    lines = [f"{'source'.ljust(width)}  {'train':>7} {'dev':>7} {'test':>7}"]
    for key in sorted(rows):
        r = rows[key]
        lines.append(f"{key.ljust(width)}  {r['train']:>7} {r['dev']:>7} "
                     f"{r['test']:>7}")
    return "\n".join(lines)


__all__ = [
    "from_sonics", "from_fma", "combine", "summarise",
    "generator_breakdown", "GENERATOR_FAMILY", "UNSEEN_IN_TRAINING",
]
