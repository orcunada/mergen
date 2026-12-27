"""
One selection rule per corpus, written down so the sample set is a decision
rather than an accident.

Everything here produces :class:`ClipRef` records: what a clip is, which
isolation group it belongs to, which class it is in, and where its bytes live.
Nothing here downloads a corpus. Audio arrives through :mod:`mergen.remote`
one clip at a time, as a byte range or a position in a stream, and is never
written to disk.

Three selection facts are encoded deliberately, because each of them is a
place where a plausible-looking selection rule produces a wrong result:

* **SONICS group = song id, not filename.** The corpus holds 49,074 files
  across 25,436 song ids: most ids carry two independent generations from one
  prompt. They are not duplicate audio -- measured sibling distance is only
  1.31x closer than a matched random pair, and splitting on files rather than
  ids changed accuracy by -0.32 points, i.e. nothing (``results/
  sibling_leakage.txt``). Grouping by id is still what gets written down,
  because "we checked and it did not matter" is a reportable result and
  "we never checked" is not.

* **SONICS' own cross-generator holdout is being broken on purpose, and said
  so out loud.** The benchmark places ``chirp-v3``, ``chirp-v2-xxl-alpha`` and
  ``udio-30s`` in valid/test only -- 4,285 chirp-v3 files, none in train. A
  protocol that trains on 900 chirp-v3 songs therefore re-partitions material
  the benchmark designed to be unseen. That is defensible (the split here is
  song-disjoint) but it means the headline number is *within*-generator
  performance, and the paper must not describe it as generalisation. The
  cross-generator question is answered separately, by the Suno-only ablation.

* **``skip_time`` is honoured rather than ignored.** It is never zero in this
  corpus, its median is 5.1 s, and it differs by generator: 4.6 s for chirp-v3
  against 9.1 s for udio-120s. Taking "the first 10 seconds" would feed the
  two classes different amounts of intro, which is a generator-correlated
  difference that has nothing to do with the generator's fingerprint.

Bona-fide corpora are sampled by a hash of the group key, not by archive
order, so the selected set does not depend on how far a stream was read. The
member names that were actually used are recorded in the manifest, so a later
reader can reproduce the exact set even if the upstream archive changes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import pathlib
import posixpath
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Collection, Iterator, Sequence

import numpy as np

from . import remote

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

# Ten seconds of analysed audio per clip, plus a margin so the decoder has
# whole frames to work with at both ends.
ANALYSIS_SECONDS = 10.0
PREFIX_MARGIN_S = 3.0

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".au", ".aiff", ".aif")

# libsndfile in this build is not re-entrant across threads: decoding MP3
# concurrently faults (EXC_ARM_DA_ALIGN, SIGBUS) rather than returning an
# error. Fetching is the slow part and decoding is ~10 ms, so serialising
# decodes behind one lock costs nothing measurable and removes the crash.
_DECODE_LOCK = threading.Lock()


def _decode(blob: bytes):
    """Decode to mono float32 under the lock. Returns (y, sr) or None."""
    import soundfile as sf

    with _DECODE_LOCK:
        try:
            y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        except Exception:
            return None
    return (y if y.ndim == 1 else y.mean(axis=1)), int(sr)


class CorpusError(RuntimeError):
    """A corpus could not be planned or read."""


@dataclasses.dataclass(frozen=True)
class ClipRef:
    """One analysed clip, before its bytes exist anywhere.

    ``group`` is the unit that must not straddle a split: a song id, a
    speaker, a recording. ``locator`` is corpus-specific and is meaningful
    only to that corpus's reader.
    """

    uid: str
    corpus: str
    label: int            # 1 = AI-generated, 0 = bona fide
    domain: str           # "music" | "speech"
    group: str
    locator: str
    offset_s: float = 0.0
    duration_s: float = ANALYSIS_SECONDS
    generator: str = ""
    split_hint: str = ""  # "train" / "test" / "untouched", advisory only
    # Which channel the audio already carries, and therefore whether the
    # encoding-matched views have anything to do. "sonics-mp3" means the clip
    # arrived inside the AI class's own 16 kHz MP3 container, so all three
    # views are the same samples and re-encoding would give one class two
    # codec generations. "native" means the views have to be built.
    #
    # This is deliberately not the label. The two coincided while every AI
    # clip came from SONICS, and treating them as the same thing would have
    # silently mis-encoded the first AI corpus distributed any other way --
    # which FakeMusicCaps, uncompressed at 16 kHz, is.
    channel: str = "native"

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _stable_unit(key: str, salt: str = "") -> float:
    """A deterministic value in [0, 1) for a key. Platform- and run-stable.

    ``hash()`` is salted per process and ``random`` depends on call order;
    neither reproduces. blake2b does.
    """
    h = hashlib.blake2b((salt + "\x00" + key).encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big") / 2 ** 64


def _is_audio(name: str) -> bool:
    base = posixpath.basename(name)
    if base.startswith("._") or base.startswith("."):
        return False          # AppleDouble sidecars; GTZAN's tarball is full of them
    return name.lower().endswith(AUDIO_EXT)


# --------------------------------------------------------------------------
# SONICS -- the AI class
# --------------------------------------------------------------------------

SONICS_INDEX = DATA_ROOT / "sonics_part_index.json"
SONICS_TABLE = DATA_ROOT / "raw" / "sonics-fake_songs" / "fake_songs.csv"


def sonics_part_index(path: pathlib.Path = SONICS_INDEX) -> dict[str, tuple[int, str]]:
    """Map clip stem -> (part number, member name).

    Built once from the ten archives' central directories, which costs about
    30 s of network and no audio bytes at all. Rebuild with
    :func:`build_sonics_part_index` if it is missing.
    """
    if not path.exists():
        raise CorpusError(
            f"{path} is missing; run mergen.corpora.build_sonics_part_index() once"
        )
    raw = json.loads(path.read_text())
    out: dict[str, tuple[int, str]] = {}
    for part, names in raw.items():
        p = int(part)
        for n in names:
            out[posixpath.splitext(posixpath.basename(n))[0]] = (p, n)
    return out


def build_sonics_part_index(path: pathlib.Path = SONICS_INDEX) -> int:
    """Read the ten central directories and cache the member list."""
    idx = {str(i): remote.RemoteZip(url).names()
           for i, url in enumerate(remote.SONICS_PARTS, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(idx))
    return sum(len(v) for v in idx.values())


def plan_sonics(
    *,
    generator: str,
    n_train_ids: int,
    n_test_ids: int,
    n_untouched_ids: int = 0,
    seed: str = "mergen-2026",
    table: pathlib.Path = SONICS_TABLE,
    index: dict[str, tuple[int, str]] | None = None,
) -> list[ClipRef]:
    """Select song-disjoint clips for one generator.

    Ids are ordered by a hash of the id, then cut into untouched / test /
    train in that order. Hashing rather than shuffling means the three sets
    are fixed by ``seed`` alone: asking for more test ids later extends the
    cut instead of reshuffling everything, so a re-run does not silently move
    a song from test into train.

    One clip per id is taken (the lowest-numbered sibling), so "900 songs"
    means 900 songs and the sibling question does not arise at all in the
    delivered set.
    """
    import pandas as pd

    if not table.exists():
        raise CorpusError(f"{table} is missing; fetch SONICS_FAKE_CSV first")
    index = index if index is not None else sonics_part_index()

    df = pd.read_csv(
        table,
        usecols=["id", "algorithm", "filename", "bit_rate", "duration",
                 "skip_time", "split"],
        low_memory=False,
    )
    df = df[df["algorithm"] == generator]
    if df.empty:
        raise CorpusError(f"no rows for generator {generator!r}")

    # A clip must contain skip_time + 10 s of audio to be analysable at all.
    need = df["skip_time"] + ANALYSIS_SECONDS
    df = df[df["duration"] >= need]

    df = df.sort_values("filename")
    first = df.groupby("id", sort=False).first().reset_index()

    ids = sorted(first["id"].astype(str))
    ranked = sorted(ids, key=lambda i: _stable_unit(i, seed + generator))
    want = n_untouched_ids + n_test_ids + n_train_ids
    if want > len(ranked):
        raise CorpusError(
            f"{generator}: asked for {want} song ids, corpus has {len(ranked)} "
            f"usable ones"
        )
    cuts = {
        "untouched": ranked[:n_untouched_ids],
        "test": ranked[n_untouched_ids:n_untouched_ids + n_test_ids],
        "train": ranked[n_untouched_ids + n_test_ids:want],
    }
    role = {i: r for r, group in cuts.items() for i in group}

    first = first[first["id"].astype(str).isin(role)]
    refs: list[ClipRef] = []
    for row in first.itertuples(index=False):
        stem = row.filename
        hit = index.get(stem)
        if hit is None:
            continue
        _, member = hit
        sid = str(row.id)
        refs.append(ClipRef(
            uid=f"sonics:{stem}",
            corpus=f"sonics-{generator}",
            label=1,
            domain="music",
            group=f"song:{sid}",
            locator=member,
            offset_s=float(row.skip_time),
            duration_s=ANALYSIS_SECONDS,
            generator=generator,
            split_hint=role[sid],
            channel="sonics-mp3",
        ))
    missing = want - len(refs)
    if missing:
        raise CorpusError(
            f"{generator}: {missing} selected songs are absent from the archive "
            f"index; rebuild the index"
        )
    return refs


def _sonics_part_for(member: str, index: dict[str, tuple[int, str]]) -> int:
    stem = posixpath.splitext(posixpath.basename(member))[0]
    return index[stem][0]


def stream_sonics(
    refs: Sequence[ClipRef],
    *,
    index: dict[str, tuple[int, str]] | None = None,
    bitrate: int = 40_000,
    workers: int = 8,
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """Fetch only the bytes each clip needs, grouped so each archive opens once.

    The requested prefix covers ``offset_s + duration_s`` plus a margin,
    estimated from a conservative bit rate. A prefix is a truncated deflate
    stream and a truncated MP3; both decode to exactly the audio that arrived,
    which is the whole point of reading this way.

    Fetching is the bottleneck and it is pure latency, so clips within a part
    are fetched by a thread pool. :class:`RemoteZip` is read-only once its
    central directory is parsed -- ``read_prefix`` opens its own connection
    and mutates nothing -- so one instance is shared across the pool.
    """
    index = index if index is not None else sonics_part_index()
    by_part: dict[int, list[ClipRef]] = {}
    for r in refs:
        by_part.setdefault(_sonics_part_for(r.locator, index), []).append(r)

    for part in sorted(by_part):
        z = remote.RemoteZip(remote.SONICS_PART % part)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fetch_one, z, r, bitrate): r
                       for r in by_part[part]}
            for fut in as_completed(futures):
                got = fut.result()
                if got is not None:
                    yield got


def _fetch_one(z: "remote.RemoteZip", r: ClipRef, bitrate: int):
    """One range request plus a decode. Returns None if the clip is unusable."""
    seconds = r.offset_s + r.duration_s + PREFIX_MARGIN_S
    nbytes = int(bitrate / 8 * seconds) + (1 << 15)
    try:
        blob = z.read_prefix(r.locator, nbytes)
    except Exception:
        return None
    if not blob:
        return None
    got = _decode(blob)
    if got is None:
        return None
    y, sr = got
    seg = _slice(y, sr, r.offset_s, r.duration_s)
    if seg is None:
        return None
    return r, seg, sr


def _slice(y: np.ndarray, sr: int, offset_s: float, duration_s: float):
    """Take ``duration_s`` starting at ``offset_s``; None if it is not all there.

    Returning None rather than a short or zero-padded segment keeps clip
    length constant across the corpus. Padding would put silence into one
    class only, and silence has a spectrum.
    """
    a = int(round(offset_s * sr))
    b = a + int(round(duration_s * sr))
    if b > y.size:
        return None
    return np.ascontiguousarray(y[a:b])


# --------------------------------------------------------------------------
# bona fide -- music
# --------------------------------------------------------------------------

def _gtzan_group(name: str) -> str:
    """GTZAN's group is the excerpt itself, with a caveat recorded here.

    Sturm (2013) documents repeated recordings and mislabelled excerpts in
    GTZAN; identical recordings appear under more than one filename. Grouping
    by filename therefore cannot rule out that two partitions share a
    recording. It is the strongest grouping the corpus's metadata supports,
    and the limitation belongs in the paper rather than in a comment that
    claims more than it can.
    """
    return "gtzan:" + posixpath.splitext(posixpath.basename(name))[0]


def plan_gtzan(n_clips: int = 1_000, *, seed: str = "mergen-2026") -> dict:
    """GTZAN is planned by acceptance rule, not by list: the names are not
    known until the stream is read, and reading it twice costs 1.2 GB twice.
    """
    return {"corpus": "gtzan", "n_clips": n_clips, "seed": seed}


def stream_gtzan(
    n_clips: int = 1_000, *, seed: str = "mergen-2026",
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    import soundfile as sf

    taken = 0
    for name, blob in remote.stream_targz(remote.GTZAN_ARCHIVE,
                                          predicate=_is_audio):
        if taken >= n_clips:
            return
        try:
            y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        except Exception:
            continue
        y = y if y.ndim == 1 else y.mean(axis=1)
        # GTZAN excerpts are 30 s; take the middle 10 s, away from the fades
        # that cutting at a fixed offset would otherwise catch.
        off = max(0.0, (y.size / sr - ANALYSIS_SECONDS) / 2.0)
        seg = _slice(y, sr, off, ANALYSIS_SECONDS)
        if seg is None:
            continue
        stem = posixpath.splitext(posixpath.basename(name))[0]
        genre = stem.split(".")[0] if "." in stem else "unknown"
        yield ClipRef(
            uid=f"gtzan:{stem}",
            corpus="gtzan",
            label=0,
            domain="music",
            group=_gtzan_group(name),
            locator=name,
            offset_s=off,
            generator=genre,
        ), seg, int(sr)
        taken += 1


# --------------------------------------------------------------------------
# bona fide -- speech
# --------------------------------------------------------------------------

def _speech_commands_speaker(name: str) -> str | None:
    """``<word>/<speaker_hash>_nohash_<n>.wav`` -> speaker hash."""
    base = posixpath.basename(name)
    if "_" not in base:
        return None
    return base.split("_", 1)[0]


def stream_speech_commands(
    n_clips: int = 2_500,
    *,
    per_speaker: int = 3,
    seed: str = "mergen-2026",
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """Speaker-grouped sample of Speech Commands v0.02.

    Acceptance is by a hash of the *speaker*, so a speaker is either wholly in
    or wholly out and no split can later separate one speaker's clips. The cap
    per speaker spreads the sample over many voices instead of exhausting the
    first few the archive happens to list.

    Clips are 1 s; they are tiled to the analysis length rather than padded,
    since padding would add silence to the bona-fide class only.
    """
    import soundfile as sf

    # Roughly 2,600 speakers; take enough of them to cover the target.
    frac = min(1.0, (n_clips / per_speaker) / 2_600.0 * 1.25)
    taken, counts = 0, {}
    for name, blob in remote.stream_targz(
            remote.SPEECH_COMMANDS,
            predicate=lambda n: _is_audio(n) and not n.startswith("_")):
        if taken >= n_clips:
            return
        spk = _speech_commands_speaker(name)
        if spk is None or _stable_unit(spk, seed) >= frac:
            continue
        if counts.get(spk, 0) >= per_speaker:
            continue
        try:
            y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
        except Exception:
            continue
        y = y if y.ndim == 1 else y.mean(axis=1)
        seg = _tile(y, sr, ANALYSIS_SECONDS)
        if seg is None:
            continue
        counts[spk] = counts.get(spk, 0) + 1
        taken += 1
        stem = posixpath.splitext(posixpath.basename(name))[0]
        yield ClipRef(
            uid=f"speechcommands:{posixpath.dirname(name)}/{stem}",
            corpus="speech-commands",
            label=0,
            domain="speech",
            group=f"spk:sc:{spk}",
            locator=name,
        ), seg, int(sr)


def _tile(y: np.ndarray, sr: int, seconds: float):
    """Repeat a short clip up to ``seconds``. None if there is nothing to repeat.

    Tiling a 1 s word to 10 s keeps every clip the same length without
    inventing silence. It does make the signal periodic at 1 Hz, which is
    noted in the paper: the features used here are frame-level means and
    standard deviations, which are unchanged by repetition.
    """
    if y.size < sr // 4:
        return None
    want = int(round(seconds * sr))
    reps = int(np.ceil(want / y.size))
    return np.ascontiguousarray(np.tile(y, reps)[:want])


def _librispeech_speaker(name: str) -> str | None:
    base = posixpath.basename(name)
    return base.split("-", 1)[0] if "-" in base else None


def stream_librispeech(
    n_clips: int = 2_900,
    *,
    per_speaker: int = 4,
    seed: str = "mergen-2026",
    urls: Sequence[str] = (remote.LIBRISPEECH_DEV_CLEAN,
                           remote.LIBRISPEECH_DEV_OTHER),
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """dev-clean + dev-other, grouped by speaker.

    Both subsets are used because dev-clean alone is a single recording
    condition; dev-other adds the harder channels, which is what keeps the
    bona-fide speech class from being as narrow as the AI class.
    """
    import soundfile as sf

    taken, counts = 0, {}
    for url in urls:
        subset = "dev-other" if "other" in url else "dev-clean"
        for name, blob in remote.stream_targz(url, predicate=_is_audio):
            if taken >= n_clips:
                return
            spk = _librispeech_speaker(name)
            if spk is None:
                continue
            if counts.get(spk, 0) >= per_speaker:
                continue
            try:
                y, sr = sf.read(io.BytesIO(blob), dtype="float32",
                                always_2d=False)
            except Exception:
                continue
            y = y if y.ndim == 1 else y.mean(axis=1)
            if y.size < int(ANALYSIS_SECONDS * sr):
                continue          # utterances vary; take only full-length ones
            off = max(0.0, (y.size / sr - ANALYSIS_SECONDS) / 2.0)
            seg = _slice(y, sr, off, ANALYSIS_SECONDS)
            if seg is None:
                continue
            counts[spk] = counts.get(spk, 0) + 1
            taken += 1
            stem = posixpath.splitext(posixpath.basename(name))[0]
            yield ClipRef(
                uid=f"librispeech:{stem}",
                corpus="librispeech",
                label=0,
                domain="speech",
                group=f"spk:ls:{spk}",
                locator=name,
                offset_s=off,
                generator=subset,
            ), seg, int(sr)


FSDD_ROOT = DATA_ROOT / "extracted" / "free-spoken-digit"


def stream_fsdd(
    n_clips: int | None = None,
    *,
    root: pathlib.Path = FSDD_ROOT,
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """FSDD is already on disk (13 MB), so it is read from there.

    Filenames are ``<digit>_<speaker>_<index>.wav`` and there are only six
    speakers, which is why FSDD is a supporting corpus and not a main one:
    six voices cannot carry a speaker-independent claim by themselves.
    """
    import soundfile as sf

    files = sorted(root.rglob("*.wav"))
    if not files:
        raise CorpusError(f"no wav files under {root}")
    taken = 0
    for path in files:
        if n_clips is not None and taken >= n_clips:
            return
        parts = path.stem.split("_")
        if len(parts) < 2:
            continue
        try:
            y, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception:
            continue
        y = y if y.ndim == 1 else y.mean(axis=1)
        seg = _tile(y, sr, ANALYSIS_SECONDS)
        if seg is None:
            continue
        taken += 1
        yield ClipRef(
            uid=f"fsdd:{path.stem}",
            corpus="fsdd",
            label=0,
            domain="speech",
            group=f"spk:fsdd:{parts[1]}",
            locator=str(path.relative_to(root)),
        ), seg, int(sr)


# --------------------------------------------------------------------------
# the protocol
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class CorpusSpec:
    key: str
    label: int
    domain: str
    target: int
    note: str


PROTOCOL: tuple[CorpusSpec, ...] = (
    CorpusSpec("sonics-chirp-v3", 1, "music", 1_300,
               "900 train + 400 test song ids, song-disjoint"),
    CorpusSpec("sonics-udio-120s", 1, "music", 1_000,
               "900 train + 100 test, first 50 held untouched"),
    CorpusSpec("gtzan", 0, "music", 1_000, "10 genres, middle 10 s"),
    CorpusSpec("speech-commands", 0, "speech", 2_500,
               "speaker-grouped, <=3 clips per speaker"),
    CorpusSpec("librispeech", 0, "speech", 2_900,
               "dev-clean + dev-other, <=4 per speaker"),
    CorpusSpec("fsdd", 0, "speech", 600, "local, 6 speakers"),
)


def plan_ai_class(seed: str = "mergen-2026") -> list[ClipRef]:
    """The AI half of the protocol."""
    index = sonics_part_index()
    return [
        *plan_sonics(generator="chirp-v3", n_train_ids=900, n_test_ids=400,
                     seed=seed, index=index),
        *plan_sonics(generator="udio-120s", n_train_ids=900, n_test_ids=50,
                     n_untouched_ids=50, seed=seed, index=index),
    ]


# --------------------------------------------------------------------------
# bona fide -- 78 RPM transfers from the Internet Archive
# --------------------------------------------------------------------------

IA_SEARCH = ("https://archive.org/advancedsearch.php"
             "?q=collection%3A%28georgeblood%29&fl%5B%5D=identifier"
             "&sort%5B%5D=identifier+asc&rows={rows}&page=1&output=json")
IA_METADATA = "https://archive.org/metadata/%s"
IA_DOWNLOAD = "https://archive.org/download/%s/%s"

IA_INDEX = DATA_ROOT / "ia_78rpm_index.json"


def build_78rpm_index(n_items: int = 600,
                      path: pathlib.Path = IA_INDEX) -> int:
    """Resolve collection items to one playable derivative each, and cache it.

    The collection holds commercial 78 RPM transfers with several derivatives
    per item; the small VBR MP3 is the one worth reading, because only its
    first few hundred kilobytes are ever fetched. Resolution is cached so the
    selection does not depend on the search endpoint's mood on a later day.
    """
    found = json.loads(remote.fetch_text(IA_SEARCH.format(rows=n_items)).decode("utf-8"))
    ids = [d["identifier"] for d in found["response"]["docs"]]

    def resolve(ident: str):
        try:
            meta = json.loads(remote.fetch_text(IA_METADATA % ident).decode("utf-8"))
        except Exception:
            return None
        best = None
        for f in meta.get("files", []):
            name = f.get("name", "")
            if not name.lower().endswith(".mp3"):
                continue
            size = int(f.get("size", 0) or 0)
            if best is None or size < best[1]:
                best = (name, size)
        return (ident, best[0]) if best else None

    # One metadata request per item, ~4 s each serially. They are independent
    # and pure latency, so they go through a pool.
    index: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for got in pool.map(resolve, ids):
            if got is not None:
                index[got[0]] = got[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=0, sort_keys=True))
    return len(index)


def stream_78rpm(
    n_clips: int = 320,
    *,
    seed: str = "mergen-2026",
    path: pathlib.Path = IA_INDEX,
    workers: int = 6,
    only: Collection[str] | None = None,
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """Range-read the opening of each transfer; never fetch a whole file.

    78 RPM transfers matter to the bona-fide class for a reason worth stating:
    they are *also* band-limited, to roughly 5 kHz by the recording technology
    itself. They are the one human-music corpus whose channel resembles the AI
    class's, which makes them the sharpest available test of whether a
    detector is reading a generator or a bandwidth.

    The first seconds of a 78 are run-in groove noise, so the analysed window
    starts well inside the side.

    ``only`` pins the result to an exact set of identifiers. Without it this
    function takes the first ``n_clips`` transfers that answer and decode, in
    a deterministic order -- but *which* ones answer is a property of
    archive.org on the day, so the resulting clip set is not reproducible: a
    transfer that times out once is silently replaced by the next candidate.
    Every other corpus here selects from an index and does not have this
    problem. So any pass that has to land on the same clips as an earlier one
    -- rebuilding the waveform cache, or reproducing the published numbers
    from ``manifest/clips.jsonl`` -- names the identifiers instead of asking
    for a count. A pinned run fetches exactly those, retries the ones that
    fail a second time serially, and reports on stderr any that still did not
    answer rather than substituting a different transfer.
    """
    if not path.exists():
        raise CorpusError(
            f"{path} is missing; run mergen.corpora.build_78rpm_index() once")
    index: dict[str, str] = json.loads(path.read_text())
    items = sorted(index)
    items.sort(key=lambda i: _stable_unit(i, seed))

    offset_s = 20.0           # past the run-in groove and the announcement
    nbytes = int(128_000 / 8 * (offset_s + ANALYSIS_SECONDS + 10)) + (1 << 15)

    def fetch(ident: str):
        url = IA_DOWNLOAD % (ident, index[ident].replace(" ", "%20"))
        try:
            blob = remote.read_range(url, 0, nbytes - 1)
        except Exception:
            return None
        got = _decode(blob)
        if got is None:
            return None
        y, sr = got
        seg = None
        for off in (offset_s, 10.0, 5.0, 0.0):
            seg = _slice(y, sr, off, ANALYSIS_SECONDS)
            if seg is not None:
                offset_used = off
                break
        if seg is None:
            return None
        return ClipRef(
            uid=f"ia78:{ident}",
            corpus="ia-78rpm",
            label=0,
            domain="music",
            group=f"ia78:{ident}",
            locator=index[ident],
            offset_s=offset_used,
            generator="78rpm",
        ), seg, int(sr)

    if only is None:
        candidates = items[:int(n_clips * 2.0)]
    else:
        want = {i.split(":", 1)[1] if i.startswith("ia78:") else i
                for i in only}
        candidates = [i for i in items if i in want]
        unknown = sorted(want - set(candidates))
        if unknown:
            raise CorpusError(
                f"{len(unknown)} pinned identifier(s) are not in {path}, so "
                f"this index cannot reproduce that clip set; first: "
                f"{unknown[0]}")

    taken, failed = 0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ident, got in zip(candidates, pool.map(fetch, candidates)):
            if only is None and taken >= n_clips:
                return
            if got is None:
                failed.append(ident)
            else:
                taken += 1
                yield got

    if only is None or not failed:
        return

    # Pinned, and some transfers did not answer. Substituting another clip is
    # exactly what pinning exists to prevent, so try those again -- serially,
    # since the failures cluster when archive.org is under load -- and then
    # say what is still missing instead of papering over it.
    still = []
    for ident in failed:
        got = fetch(ident)
        if got is None:
            still.append(ident)
        else:
            yield got
    if still:
        print(f"stream_78rpm: {len(still)} of {len(candidates)} pinned "
              f"transfer(s) did not answer", file=sys.stderr)
        for ident in still[:10]:
            print(f"    {ident}", file=sys.stderr)

# --------------------------------------------------------------------------
# FakeMusicCaps -- a second AI class, distributed without a codec
# --------------------------------------------------------------------------

FMC_ZIP = ("https://zenodo.org/api/records/15063698/files/"
           "FakeMusicCaps.zip/content")

# The five text-to-music systems the dataset's authors ran over MusicCaps.
FMC_GENERATORS = ("MusicGen_medium", "audioldm2", "musicldm", "mustango",
                  "stable_audio_open")


def stream_fakemusiccaps(
    n_per_generator: int = 200,
    *,
    seed: str = "mergen-2026",
    url: str = FMC_ZIP,
    workers: int = 8,
) -> Iterator[tuple[ClipRef, np.ndarray, int]]:
    """AI music from five open generators, as uncompressed 16 kHz audio.

    This corpus exists here to separate two cues that the SONICS AI class
    welds together. Suno and Udio audio arrives band-limited *and* MP3-coded,
    so a detector that reads either one scores it. FakeMusicCaps is also
    16 kHz, and therefore carries the same band limit, but it is
    distributed as uncompressed WAV -- so putting the same clips through the
    protocol's MP3 round trip changes the codec and nothing else, with the
    generator held fixed. The difference between those two views is the
    cleanest measurement of the codec cue available, because it needs no
    bona-fide audio at all and no choice of ours about human corpora can
    account for it.

    The clips are label 1 but ``channel="native"``: they have to be encoded to
    reach the AI class's channel, which is the opposite of the SONICS case.
    ``split_hint="crossdata"`` keeps them out of every partition, exactly as
    the held-out generators are kept out, so nothing can be fitted or
    thresholded on them.

    The archive is a single 12.9 GB zip. It is never downloaded: its central
    directory is read once over two range requests and each member after that
    costs one request for the bytes of one clip.
    """
    z = remote.RemoteZip(url)
    by_gen: dict[str, list[str]] = {}
    for name in z.names():
        if name.startswith("__MACOSX/") or not name.lower().endswith(".wav"):
            continue
        gen, _, stem = name.partition("/")
        if stem:
            by_gen.setdefault(gen, []).append(name)

    absent = [g for g in FMC_GENERATORS if g not in by_gen]
    if absent:
        raise CorpusError(
            f"{url} does not contain {', '.join(absent)}; the archive layout "
            f"is not the one this reader was written for "
            f"(found: {', '.join(sorted(by_gen)) or 'nothing'})")

    picked: list[str] = []
    for gen in FMC_GENERATORS:
        names = sorted(by_gen[gen])
        names.sort(key=lambda n: _stable_unit(n, seed))
        picked += names[:n_per_generator]

    def fetch(name: str):
        gen, _, base = name.partition("/")
        ytid = posixpath.splitext(base)[0]
        try:
            blob = z.read_prefix(name)
        except Exception:
            return None
        got = _decode(blob)
        if got is None:
            return None
        y, sr = got
        seg = _slice(y, sr, 0.0, ANALYSIS_SECONDS)
        if seg is None:
            return None
        return ClipRef(
            uid=f"fmc:{gen}/{ytid}",
            corpus="fakemusiccaps",
            label=1,
            domain="music",
            # One MusicCaps caption was rendered by all five systems, so the
            # YouTube id is shared across generators and is the unit that
            # must not straddle anything.
            group=f"fmc:{ytid}",
            locator=name,
            offset_s=0.0,
            generator=gen,
            split_hint="crossdata",
        ), seg, int(sr)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for got in pool.map(fetch, picked):
            if got is not None:
                yield got


# Generators SONICS holds out of its own training split, used here as a
# cross-version test set with the recording channel held constant.
HELDOUT_GENERATORS = ("chirp-v3.5", "chirp-v2-xxl-alpha", "udio-30s")


def plan_heldout_generators(
    n_ids_each: int = 200,
    *,
    seed: str = "mergen-2026",
    generators: Sequence[str] = HELDOUT_GENERATORS,
    index: dict[str, tuple[int, str]] | None = None,
) -> list[ClipRef]:
    """Clips from generators that never appear in training, at any stage.

    This is the generalisation test the study actually needs, and it is
    sharper than a cross-*dataset* test would be. Moving to another corpus
    changes the generator and the recording channel at the same time, so a
    drop cannot be attributed to either. Staying inside SONICS holds the
    channel fixed -- every file here is 16 kHz MPEG-2 Layer III at the same
    nominal bit rate as the training material -- and varies only which model
    produced the audio. A drop measured this way is about generators.

    ``chirp-v3.5`` is a later Suno release than the trained-on ``chirp-v3``,
    ``udio-30s`` a shorter-form Udio configuration than ``udio-120s``, and
    ``chirp-v2-xxl-alpha`` an earlier Suno line. Together they cover newer,
    older and reconfigured, which is the realistic deployment question: a
    detector is always behind the generator it has to catch.

    Selection uses a different hash salt from :func:`plan_sonics`, and the
    generators are disjoint from the trained-on ones, so no song can reach
    both sets.
    """
    index = index if index is not None else sonics_part_index()
    refs: list[ClipRef] = []
    for gen in generators:
        got = plan_sonics(
            generator=gen,
            n_train_ids=0,
            n_test_ids=n_ids_each,
            seed=seed + "|heldout",
            index=index,
        )
        refs += [dataclasses.replace(r, corpus="sonics-heldout",
                                     split_hint="heldout") for r in got]
    return refs
