"""
Registry of the corpora used by Mergen, with provenance and licence recorded.

Every entry carries the licence and the citation, because the paper has to
state where each sample came from and under what terms.

One finding is encoded here deliberately: ``nyuuzyou/suno`` is **metadata
only**. It holds 659,788 rows whose ``audio_url`` points at Suno's CDN; it
contains no audio files, so it cannot be the source of analysed Suno *tracks*.
Audio for the AI class comes from SONICS instead, which is a published,
redistributable
research collection and therefore actually fits the "pre-existing, publicly
shared research collection" description.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

Kind = Literal["audio_archive", "metadata", "audio_index"]


@dataclasses.dataclass(frozen=True)
class Source:
    key: str
    kind: Kind
    url: str
    licence: str
    citation: str
    note: str = ""
    approx_mb: int | None = None
    sha256: str | None = None          # fill in after first verified download
    label: int | None = None           # 1 = AI, 0 = human, None = mixed/meta
    provides_audio: bool = True


# ---------------------------------------------------------------------------
# AI-generated audio  (label = 1)
# ---------------------------------------------------------------------------

SONICS_BASE = "https://huggingface.co/datasets/awsaf49/sonics/resolve/main"

SONICS_PARTS = tuple(
    Source(
        key=f"sonics-fake-part-{i:02d}",
        kind="audio_archive",
        url=f"{SONICS_BASE}/fake_songs/part_{i:02d}.zip",
        licence="CC BY-NC 4.0",
        citation=(
            "Rahman, M. A., Hakim, Z. I. A., Sarker, N. H., Paul, B., & "
            "Fattah, S. A. (2025). SONICS: Synthetic or not - Identifying "
            "counterfeit songs. ICLR 2025."
        ),
        note="End-to-end Suno and Udio songs. Per-song platform is in the "
             "'algorithm' column of fake_songs.csv.",
        approx_mb=3500,
        label=1,
    )
    for i in range(1, 11)
)

SONICS_TABLES = tuple(
    Source(
        key=f"sonics-{name}",
        kind="metadata",
        url=f"{SONICS_BASE}/{name}.csv",
        licence="CC BY-NC 4.0",
        citation="Rahman et al. (2025), ICLR.",
        note=note,
        provides_audio=False,
    )
    for name, note in (
        ("fake_songs",
         "id, algorithm (suno/udio), genre, style, mood, topic, duration, "
         "split. The 'algorithm' column is what gives a Udio development set "
         "independent of any Udio test set."),
        ("real_songs",
         "METADATA ONLY: youtube_id references, no audio. Real audio comes "
         "from FMA instead; do not try to fetch these from YouTube."),
        ("train", "Official split assignment."),
        ("valid", "Official split assignment."),
        ("test", "Official split assignment."),
    )
)

SUNO_METADATA = Source(
    key="suno-metadata",
    kind="metadata",
    url=("https://huggingface.co/datasets/nyuuzyou/suno/resolve/main/"
         "data/train-00000-of-00001.parquet"),
    licence="CC0 1.0 (metadata compilation only)",
    citation="nyuuzyou. Suno.ai Music Generation Dataset (metadata). "
             "Hugging Face.",
    note="659,788 rows. NO AUDIO -- audio_url points to cdn1.suno.ai. "
         "Useful for metadata_tags / metadata_prompt / major_model_version, "
         "which is what the prompt-specificity and genre analysis in Section "
         "5.4 actually needs. Do not cite it as a source of audio.",
    approx_mb=244,
    provides_audio=False,
)


# ---------------------------------------------------------------------------
# Human-performed audio  (label = 0)
# ---------------------------------------------------------------------------

FMA_BASE = "https://os.unil.cloud.switch.ch/fma"

FMA_METADATA = Source(
    key="fma-metadata",
    kind="metadata",
    url=f"{FMA_BASE}/fma_metadata.zip",
    licence="CC BY 4.0 (metadata); per-track licences in the tables",
    citation=("Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. "
              "(2017). FMA: A dataset for music analysis. ISMIR."),
    note="Genre labels, per-track licence, artist id. Artist id is the "
         "isolation group: tracks by one artist must not straddle a split.",
    approx_mb=342,
    provides_audio=False,
)

FMA_SMALL = Source(
    key="fma-small",
    kind="audio_archive",
    url=f"{FMA_BASE}/fma_small.zip",
    licence="Per-track Creative Commons; see metadata",
    citation="Defferrard et al. (2017), ISMIR.",
    note="8,000 clips of 30 s, 8 balanced genres. The right starting point: "
         "human-performed music, full bandwidth, genre-labelled -- which is "
         "what the human class needs in place of a speech-only corpus.",
    approx_mb=7200,
    label=0,
)

FMA_MEDIUM = Source(
    key="fma-medium",
    kind="audio_archive",
    url=f"{FMA_BASE}/fma_medium.zip",
    licence="Per-track Creative Commons; see metadata",
    citation="Defferrard et al. (2017), ISMIR.",
    note="25,000 clips of 30 s, 16 genres. Use only if disk allows.",
    approx_mb=22000,
    label=0,
)


# ---------------------------------------------------------------------------
# Speech corpora. Part of the bona-fide class, but always reported
# separately from music: a 16 kHz or 8 kHz speech corpus cannot carry the
# 8-15 kHz band, so pooling it with music would mask the channel effect.
# ---------------------------------------------------------------------------

LIBRISPEECH_DEV_CLEAN = Source(
    key="librispeech-dev-clean",
    kind="audio_archive",
    url="https://www.openslr.org/resources/12/dev-clean.tar.gz",
    licence="CC BY 4.0",
    citation=("Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). "
              "LibriSpeech. ICASSP."),
    note="16 kHz speech. Nyquist is 8 kHz, so it cannot carry the 8-15 kHz "
         "band the method depends on. This is the same channel confound the "
         "study measures. Retain only for a speech-domain control experiment, "
         "never as the music real class.",
    approx_mb=337,
    label=0,
)

LIBRISPEECH_DEV_OTHER = dataclasses.replace(
    LIBRISPEECH_DEV_CLEAN,
    key="librispeech-dev-other",
    url="https://www.openslr.org/resources/12/dev-other.tar.gz",
    approx_mb=314,
)

SPEECH_COMMANDS = Source(
    key="speech-commands-v0.02",
    kind="audio_archive",
    url="http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    licence="CC BY 4.0",
    citation=("Warden, P. (2018). Speech Commands: A dataset for "
              "limited-vocabulary speech recognition. arXiv:1804.03209."),
    note="16 kHz, one-second utterances. Same Nyquist problem as LibriSpeech.",
    approx_mb=2300,
    label=0,
)

FSDD = Source(
    key="free-spoken-digit",
    kind="audio_archive",
    url=("https://github.com/Jakobovski/free-spoken-digit-dataset/archive/"
         "refs/heads/master.zip"),
    licence="CC BY-SA 4.0",
    citation="Jakobovski. Free Spoken Digit Dataset.",
    note="8 kHz. Nyquist 4 kHz -- even more band-limited.",
    approx_mb=10,
    label=0,
)


ALL: dict[str, Source] = {
    s.key: s
    for s in (
        *SONICS_PARTS, *SONICS_TABLES, SUNO_METADATA,
        FMA_METADATA, FMA_SMALL, FMA_MEDIUM,
        LIBRISPEECH_DEV_CLEAN, LIBRISPEECH_DEV_OTHER, SPEECH_COMMANDS, FSDD,
    )
}

# What the reported protocol actually runs on.
PRIMARY_AI = tuple(s.key for s in SONICS_PARTS)
PRIMARY_HUMAN = (FMA_SMALL.key,)
PRIMARY_TABLES = (*(s.key for s in SONICS_TABLES), FMA_METADATA.key)

# Registered for the speech-domain control only.
SPEECH_CONTROL = (
    LIBRISPEECH_DEV_CLEAN.key, LIBRISPEECH_DEV_OTHER.key,
    SPEECH_COMMANDS.key, FSDD.key,
)


def get(key: str) -> Source:
    try:
        return ALL[key]
    except KeyError:
        raise KeyError(
            f"unknown source {key!r}; known: {sorted(ALL)}"
        ) from None


def licence_table() -> str:
    """Markdown table for the data-availability statement."""
    rows = ["| source | licence | audio | citation |",
            "|---|---|---|---|"]
    for s in ALL.values():
        rows.append(
            f"| `{s.key}` | {s.licence} | "
            f"{'yes' if s.provides_audio else 'no'} | {s.citation} |"
        )
    return "\n".join(rows)
