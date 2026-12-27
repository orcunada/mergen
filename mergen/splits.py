"""
Leakage-safe dataset partitioning and the reproducibility manifest.

A paper that claims a reproducible partition owes a reader the partition
itself: a fixed seed, a file-level hash list and a per-sample split
assignment. Running ``build_splits`` is what makes that claim checkable. It
writes the manifest to disk, and ``verify_manifest`` re-checks it against the
files.

Three safeguards are enforced structurally rather than by convention:

1. **Group isolation.** No ``group`` (speaker, song, or generation prompt)
   may appear in more than one partition. Enforced, then asserted.

2. **Pair locking.** A simulated fake derived from a real recording shares
   that recording's ``group``, so the pair cannot be split across partitions.
   Without it the model can match a recording to its own derivative across
   the split, so the constraint is stated and then executed.

3. **A development partition distinct from the test partition.** Every
   threshold sweep, sensitivity sweep and hyper-parameter choice reads
   ``dev`` only. ``test`` is opened once, at the end. Selecting an operating
   point on the samples that are then reported as a held-out result is the
   easiest way to produce a number that cannot be reproduced; the API here
   makes doing it take a deliberate ``allow_test=True``.

Nothing in this module fits a scaler, a PCA or a model. It only decides which
file goes where.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as _dt
import hashlib
import json
import pathlib
from typing import Iterable, Literal, Sequence

import numpy as np

Partition = Literal["train", "dev", "test"]
PARTITIONS: tuple[Partition, ...] = ("train", "dev", "test")

MANIFEST_VERSION = 2


class LeakageError(AssertionError):
    """Raised when a partitioning would place one group in two partitions."""


@dataclasses.dataclass(frozen=True)
class Sample:
    """One evaluable unit.

    path:     file on disk
    label:    1 = AI-generated / fake, 0 = human / real
    group:    isolation key. Use the speaker id, the song id, or the
              generation prompt id -- never the filename, unless the filename
              IS the only identifier and each file is genuinely independent.
              A simulated fake MUST carry the group of the recording it was
              derived from.
    source:   corpus name, e.g. "librispeech-dev-clean", "suno-v3",
              "simulated-fake", "udio-v1". Used for stratified reporting and
              to keep real-AI corpora out of training.
    offset_s / duration_s:
              the excerpt within the file. Record these: a "sample" must have
              a defined length before any latency number means anything.
    """

    path: pathlib.Path
    label: int
    group: str
    source: str
    offset_s: float = 0.0
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label!r}")
        if not str(self.group):
            raise ValueError(f"{self.path}: empty group")


def sha256(path: str | pathlib.Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _assign_groups(
    groups: Sequence[str],
    labels: Sequence[int],
    fractions: dict[Partition, float],
    seed: int,
) -> dict[str, Partition]:
    """Greedy, label-balanced group assignment.

    Groups are shuffled under ``seed``, then walked largest-first and placed
    into whichever partition is furthest below its target count for that
    group's majority label. This keeps class balance reasonable without ever
    splitting a group.
    """
    by_group: dict[str, list[int]] = collections.defaultdict(list)
    for g, lab in zip(groups, labels):
        by_group[g].append(lab)

    rng = np.random.default_rng(seed)
    names = sorted(by_group)
    rng.shuffle(names)
    names.sort(key=lambda g: len(by_group[g]), reverse=True)

    total = len(groups)
    targets = {
        part: {lab: fractions[part] * sum(1 for x in labels if x == lab)
               for lab in (0, 1)}
        for part in fractions
    }
    placed: dict[Partition, dict[int, int]] = {
        part: {0: 0, 1: 0} for part in fractions
    }

    assignment: dict[str, Partition] = {}
    for g in names:
        labs = by_group[g]
        majority = 1 if sum(labs) * 2 >= len(labs) else 0
        part = max(
            fractions,
            key=lambda p: targets[p][majority] - placed[p][majority],
        )
        assignment[g] = part
        for lab in labs:
            placed[part][lab] += 1

    if total and not assignment:  # pragma: no cover
        raise LeakageError("no groups were assigned")
    return assignment


def build_splits(
    samples: Iterable[Sample],
    *,
    seed: int,
    fractions: dict[Partition, float] | None = None,
    holdout_sources: Sequence[str] = (),
    manifest_path: str | pathlib.Path | None = None,
    hash_files: bool = True,
) -> dict[Partition, list[Sample]]:
    """Partition ``samples`` and optionally write the reproducibility manifest.

    ``holdout_sources`` names corpora that must go entirely to ``test`` --
    use it for every real-AI corpus (``suno-v3``, ``udio-v1``). Those samples
    then cannot reach training or threshold selection by any path.

    Note the consequence, and state it in the paper: if the only Udio data is
    the holdout, then no Udio-specific component may be designed, weighted or
    thresholded at all, because there is no Udio development data to design it
    on. Either obtain a separate Udio development corpus and register it here
    with a distinct ``source`` name, or do not report a Udio-tuned detector as
    a held-out result.
    """
    samples = list(samples)
    if not samples:
        raise ValueError("no samples given")

    fractions = fractions or {"train": 0.70, "dev": 0.15, "test": 0.15}
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    unknown = set(fractions) - set(PARTITIONS)
    if unknown:
        raise ValueError(f"unknown partitions: {sorted(unknown)}")

    held = {s for s in samples if s.source in set(holdout_sources)}
    rest = [s for s in samples if s not in held]

    # A group may not straddle the holdout boundary either.
    held_groups = {s.group for s in held}
    straddling = sorted(held_groups & {s.group for s in rest})
    if straddling:
        raise LeakageError(
            f"{len(straddling)} group(s) appear both in holdout_sources and "
            f"elsewhere, e.g. {straddling[:5]}. Give derived and original "
            f"samples distinct groups, or hold the whole group out."
        )

    assignment = _assign_groups(
        [s.group for s in rest], [s.label for s in rest], fractions, seed
    )

    out: dict[Partition, list[Sample]] = {p: [] for p in PARTITIONS}
    for s in rest:
        out[assignment[s.group]].append(s)
    for s in held:
        out["test"].append(s)

    _assert_group_isolation(out)

    if manifest_path is not None:
        write_manifest(out, seed=seed, path=manifest_path,
                       holdout_sources=holdout_sources, hash_files=hash_files)
    return out


def _assert_group_isolation(partitions: dict[Partition, list[Sample]]) -> None:
    seen: dict[str, Partition] = {}
    for part, rows in partitions.items():
        for s in rows:
            prior = seen.setdefault(s.group, part)
            if prior != part:
                raise LeakageError(
                    f"group {s.group!r} appears in both {prior!r} and {part!r}"
                )


def write_manifest(
    partitions: dict[Partition, list[Sample]],
    *,
    seed: int,
    path: str | pathlib.Path,
    holdout_sources: Sequence[str] = (),
    hash_files: bool = True,
) -> pathlib.Path:
    """Write the per-sample split assignment, seed and file hashes."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for part, items in partitions.items():
        for s in items:
            rows.append({
                "path": str(s.path),
                "sha256": sha256(s.path) if hash_files else None,
                "partition": part,
                "label": s.label,
                "group": s.group,
                "source": s.source,
                "offset_s": s.offset_s,
                "duration_s": s.duration_s,
            })
    rows.sort(key=lambda r: r["path"])

    doc = {
        "manifest_version": MANIFEST_VERSION,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": seed,
        "holdout_sources": list(holdout_sources),
        "counts": summarise(partitions),
        "samples": rows,
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def verify_manifest(
    path: str | pathlib.Path, *, check_hashes: bool = True
) -> list[str]:
    """Re-check a manifest against the files on disk.

    Returns a list of problems; empty means the partitioning on disk is
    exactly the one recorded. Running it is what turns a claim about the
    partitioning into a checkable one.
    """
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    problems: list[str] = []

    group_part: dict[str, str] = {}
    for row in doc["samples"]:
        p = pathlib.Path(row["path"])
        if not p.exists():
            problems.append(f"missing: {p}")
            continue
        if check_hashes and row.get("sha256"):
            if sha256(p) != row["sha256"]:
                problems.append(f"content changed: {p}")
        prior = group_part.setdefault(row["group"], row["partition"])
        if prior != row["partition"]:
            problems.append(
                f"group {row['group']!r} in both {prior!r} and {row['partition']!r}"
            )
    return problems


def summarise(partitions: dict[Partition, list[Sample]]) -> dict:
    """Per-partition counts by label and source -- paste straight into the paper."""
    out: dict[str, dict] = {}
    for part in PARTITIONS:
        rows = partitions.get(part, [])
        by_source: dict[str, dict[str, int]] = {}
        for s in rows:
            d = by_source.setdefault(s.source, {"real": 0, "fake": 0})
            d["fake" if s.label == 1 else "real"] += 1
        out[part] = {
            "n": len(rows),
            "real": sum(1 for s in rows if s.label == 0),
            "fake": sum(1 for s in rows if s.label == 1),
            "groups": len({s.group for s in rows}),
            "by_source": by_source,
        }
    return out


def load_partition(
    manifest: str | pathlib.Path,
    partition: Partition,
    *,
    allow_test: bool = False,
) -> list[Sample]:
    """Read one partition back from a manifest.

    Loading ``test`` requires ``allow_test=True``. This is a speed bump, not a
    security control: its only job is to make opening the test set a visible,
    deliberate line in a script rather than something a threshold sweep does
    by accident.
    """
    if partition == "test" and not allow_test:
        raise PermissionError(
            "refusing to load the test partition. Threshold sweeps, "
            "sensitivity sweeps and hyper-parameter search must read 'dev'. "
            "Pass allow_test=True only in the final evaluation script, which "
            "should run exactly once."
        )
    doc = json.loads(pathlib.Path(manifest).read_text(encoding="utf-8"))
    return [
        Sample(
            path=pathlib.Path(r["path"]), label=r["label"], group=r["group"],
            source=r["source"], offset_s=r["offset_s"],
            duration_s=r["duration_s"],
        )
        for r in doc["samples"] if r["partition"] == partition
    ]
