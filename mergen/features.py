"""
32-dimensional psycho-acoustic feature extraction for Mergen.

The dimensionality is stated explicitly here, component by component, so that
a reader can check that the parts sum to the whole:

    13  MFCC means
    13  MFCC standard deviations
     1  spectral centroid (mean)
     1  spectral flux (mean)
     1  spectral rolloff (mean, 85% energy)
     1  zero-crossing rate (mean)
     1  jitter   (local, relative F0 perturbation)
     1  shimmer  (local, relative amplitude perturbation)
    ---
    32

Extraction is deliberately free of any fitted state: no scaling, no
normalisation, no dataset statistics. Everything that must be fitted
(Z-score, PCA) belongs in a scikit-learn Pipeline fitted on the training
fold only, so that it cannot leak across a split.

Audio is resampled to ``TARGET_SR`` (44.1 kHz by default). A 16 kHz pipeline
cannot represent anything above 8 kHz at all, so decoding at the lower rate
would decide the bandwidth question in advance rather than measure it. Keep
this at 44100; the encoding-matched control in ``encode.py`` is where the band
is deliberately restricted, on audio decoded the same way.
"""

from __future__ import annotations

import dataclasses
import pathlib
import warnings

import numpy as np

try:
    import librosa
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "librosa is required for feature extraction: pip install librosa"
    ) from exc


TARGET_SR = 44_100
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
ROLLOFF_PERCENT = 0.85

# F0 search range for jitter/shimmer. Wide enough for sung voice; pyin returns
# NaN on unvoiced frames, which we drop before computing perturbation measures.
F0_MIN = 65.0    # ~C2
F0_MAX = 1000.0  # ~B5

# F0 tracking dominates extraction cost (~99% of it). "pyin" is the default
# because its voicing decision is more reliable; "yin" is ~27x faster and is
# there for iteration. Whichever is used must be stated in the paper.
DEFAULT_F0_METHOD = "pyin"

FEATURE_NAMES: tuple[str, ...] = (
    *(f"mfcc_{i}_mean" for i in range(N_MFCC)),
    *(f"mfcc_{i}_std" for i in range(N_MFCC)),
    "spectral_centroid_mean",
    "spectral_flux_mean",
    "spectral_rolloff_mean",
    "zcr_mean",
    "jitter_local",
    "shimmer_local",
)
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 32, f"expected 32 features, got {N_FEATURES}"


class FeatureExtractionError(RuntimeError):
    """Raised when a file cannot yield a usable feature vector."""


@dataclasses.dataclass(frozen=True)
class AudioClip:
    """A decoded, mono, resampled excerpt plus its provenance."""

    samples: np.ndarray
    sr: int
    source: pathlib.Path
    offset_s: float
    duration_s: float


def load_clip(
    path: str | pathlib.Path,
    *,
    offset_s: float = 0.0,
    duration_s: float | None = None,
    target_sr: int = TARGET_SR,
) -> AudioClip:
    """Decode one excerpt to mono float32 at ``target_sr``.

    ``duration_s`` is the excerpt length that every reported per-sample timing
    refers to. Record it: a latency figure is meaningless without knowing what
    "a sample" is.
    """
    path = pathlib.Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, sr = librosa.load(
            str(path), sr=target_sr, mono=True,
            offset=offset_s, duration=duration_s,
        )
    if y.size < N_FFT:
        raise FeatureExtractionError(f"{path.name}: shorter than one FFT frame")
    if not np.isfinite(y).all():
        raise FeatureExtractionError(f"{path.name}: non-finite samples")
    peak = float(np.abs(y).max())
    if peak == 0.0:
        raise FeatureExtractionError(f"{path.name}: silent")
    return AudioClip(
        samples=y, sr=sr, source=path, offset_s=offset_s,
        duration_s=float(y.size / sr),
    )


def _spectral_flux(stft_mag: np.ndarray) -> np.ndarray:
    """Half-wave-rectified L2 flux between consecutive frames."""
    if stft_mag.shape[1] < 2:
        return np.zeros(1)
    diff = np.diff(stft_mag, axis=1)
    return np.sqrt((np.maximum(diff, 0.0) ** 2).sum(axis=0))


def _jitter_shimmer(
    y: np.ndarray, sr: int, *, f0_method: str = DEFAULT_F0_METHOD
) -> tuple[float, float]:
    """Local (relative) jitter and shimmer from an F0 track.

    jitter  = mean |T_i - T_{i+1}| / mean T_i      over voiced frames
    shimmer = mean |A_i - A_{i+1}| / mean A_i      over the same frames

    Returns (0.0, 0.0) when too few voiced frames are found, which is the
    normal case for percussive or purely instrumental excerpts. Treat that as
    "measure unavailable", not as "no perturbation".

    ``f0_method`` is "pyin" or "yin". pyin carries a probabilistic voicing
    decision and is the default; yin has no voicing model and is roughly 27x
    faster, which matters because F0 tracking is ~99% of the cost of this
    whole feature vector. The two agree on shimmer (it is computed from RMS)
    but differ on jitter, because yin admits frames pyin would reject. Use
    yin while iterating, pyin for numbers that go in the paper -- and state
    in the paper which was used.
    """
    if f0_method not in ("pyin", "yin"):
        raise ValueError(f"f0_method must be 'pyin' or 'yin', got {f0_method!r}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if f0_method == "pyin":
            f0, voiced, _ = librosa.pyin(
                y, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
                frame_length=N_FFT, hop_length=HOP_LENGTH,
            )
        else:
            f0 = librosa.yin(
                y, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
                frame_length=N_FFT, hop_length=HOP_LENGTH,
            )
            # yin always returns an estimate; treat out-of-range as unvoiced.
            voiced = np.isfinite(f0) & (f0 > F0_MIN) & (f0 < F0_MAX)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]

    n = min(f0.size, rms.size)
    f0, voiced, rms = f0[:n], voiced[:n], rms[:n]
    keep = voiced & np.isfinite(f0) & (f0 > 0) & (rms > 0)
    if keep.sum() < 3:
        return 0.0, 0.0

    periods = 1.0 / f0[keep]
    amps = rms[keep]
    jitter = float(np.abs(np.diff(periods)).mean() / periods.mean())
    shimmer = float(np.abs(np.diff(amps)).mean() / amps.mean())
    return jitter, shimmer


def extract(clip: AudioClip, *, f0_method: str = DEFAULT_F0_METHOD) -> np.ndarray:
    """Return the 32-dim feature vector for one clip, ordered as FEATURE_NAMES."""
    y, sr = clip.samples, clip.sr

    stft_mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))

    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(
            librosa.feature.melspectrogram(S=stft_mag**2, sr=sr)
        ),
        n_mfcc=N_MFCC,
    )
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=stft_mag, sr=sr, roll_percent=ROLLOFF_PERCENT
    )[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT,
                                             hop_length=HOP_LENGTH)[0]
    flux = _spectral_flux(stft_mag)
    jitter, shimmer = _jitter_shimmer(y, sr, f0_method=f0_method)

    vec = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        [centroid.mean(), flux.mean(), rolloff.mean(), zcr.mean(),
         jitter, shimmer],
    ]).astype(np.float64)

    if vec.shape != (N_FEATURES,):
        raise FeatureExtractionError(
            f"{clip.source.name}: produced {vec.shape[0]} features, expected {N_FEATURES}"
        )
    if not np.isfinite(vec).all():
        bad = [FEATURE_NAMES[i] for i in np.flatnonzero(~np.isfinite(vec))]
        raise FeatureExtractionError(f"{clip.source.name}: non-finite {bad}")
    return vec


def extract_file(
    path: str | pathlib.Path,
    *,
    offset_s: float = 0.0,
    duration_s: float | None = None,
    target_sr: int = TARGET_SR,
    f0_method: str = DEFAULT_F0_METHOD,
) -> np.ndarray:
    """Convenience wrapper: decode then extract."""
    return extract(
        load_clip(path, offset_s=offset_s, duration_s=duration_s,
                  target_sr=target_sr),
        f0_method=f0_method,
    )


def band_energy_ratio(clip: AudioClip, lo_hz: float) -> float:
    """Fraction of spectral energy above ``lo_hz``.

    Not part of the 32-dim vector. It exists so the bandwidth confound can be
    measured on exactly the same decoded audio the classifier sees, rather
    than on a separate decode path.
    """
    spec = np.abs(np.fft.rfft(clip.samples * np.hanning(clip.samples.size))) ** 2
    freqs = np.fft.rfftfreq(clip.samples.size, d=1.0 / clip.sr)
    total = spec.sum()
    if total <= 0:
        return 0.0
    return float(spec[freqs > lo_hz].sum() / total)
