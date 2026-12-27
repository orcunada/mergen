"""Encoding-matched controls: making the bona-fide class share the AI class's channel.

Measured facts about the AI corpus, from ``results/sonics_encoding_audit.txt``:

* every SONICS clip is **MPEG2 Layer III at 16 kHz** (12/12 clips sampled
  across three archive parts and both generators, confirmed by MPEG frame
  header and by libsndfile independently),
* ``fake_songs.csv`` reports a mean bit rate of 36,889 bps (VBR),
* measured 85% spectral rolloff averages 3,243 Hz and energy above 8 kHz is
  ~1.6e-14, i.e. the effective band is 0-6 kHz.

The bona-fide corpora do not share that channel. GTZAN is 22.05 kHz, the
78 RPM transfers are something else again, and speech is 16 kHz. So a
classifier separating AI music from GTZAN can succeed on "is there energy
between 8 and 11 kHz?" while learning nothing whatsoever about Suno or Udio.
Sample rate is perfectly correlated with the label for the music half of the
data, and no amount of leakage-safe *splitting* removes a confound that lives
in the channel rather than in the partition.

This module therefore provides the control that decides whether the headline
number is a generator fingerprint or a codec detector:

    y_matched, sr_matched = match_channel(y, sr)   # 16 kHz, ~37 kbps MP3 round trip

Run the whole protocol twice, once raw and once matched, and report both. If
TPR survives matching, the fingerprint is real and this becomes the paper's
strongest defence. If it collapses, the number was measuring the channel.

A matched channel is still *a* channel, though, and that matters most for a
model strong enough to read it. The bona-fide side carries LAME at a
calibrated quality; the AI side carries whatever encoder the generator shipped
with. A convolutional model can learn that difference, and would then score
highly under the control while knowing nothing about Suno or Udio -- the same
failure one level down. So ``match_channel(..., codec_format="vorbis")``
gives the control its own control: the
bona-fide side is put through a codec the model never saw, at the same bit
rate and sample rate, and the AI side is left untouched. Nothing about the
generators changes between the two, so a detector reading the generator should
be unmoved and a detector reading the negative class's codec should collapse.
Reporting both is what separates those two readings.

``band_only_features`` supports the companion ablation: hand a classifier
*nothing but* bandwidth descriptors and see how far that alone gets. A high
AUC there localises the confound; a chance-level AUC rules it out. On
Suno-vs-Udio -- where both classes share the channel exactly -- rolloff alone
gave AUC 0.4593, below chance, which is what "no bandwidth confound" looks
like.
"""

from __future__ import annotations

import io
import warnings

import numpy as np

try:
    import soundfile as sf
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "soundfile (libsndfile >= 1.1) is required for the encoding-matched "
        "control; install with: pip install soundfile"
    ) from exc

try:
    import librosa
except ImportError as exc:  # pragma: no cover
    raise ImportError("librosa is required; install with: pip install librosa") from exc

from scipy import signal

# The AI channel, as measured. Changing these invalidates the control, so they
# are named constants rather than call-site defaults.
SONICS_SR = 16_000
SONICS_MEAN_BITRATE = 36_889
SONICS_EFFECTIVE_BAND_HZ = 6_000

# libsndfile rejects compression_level == 1.0, so the grid stops short of it.
# 0.4 in VARIABLE mode measured 37,901 bps at 16 kHz against SONICS's 36,889.
DEFAULT_COMPRESSION = 0.4
COMPRESSION_GRID = (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7)

# The alternate codec, for the codec-swap control described below. Vorbis is
# used rather than Opus because Opus only reaches ~37 kbps at the very end of
# its quality dial, where its own behaviour changes, while Vorbis sits in the
# middle of its range at that bit rate: level 0.6 measured 37,040 bps at
# 16 kHz on a music-like signal. Matching bit rate matters, because a codec
# swap that also moved the bit rate would confound the two.
ALT_FORMAT, ALT_SUBTYPE = "OGG", "VORBIS"
ALT_COMPRESSION = 0.6
ALT_COMPRESSION_GRID = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)


class EncodingError(RuntimeError):
    """A round trip failed to produce decodable audio."""


def to_mono(y: np.ndarray) -> np.ndarray:
    return y if y.ndim == 1 else y.mean(axis=1)


def lowpass(y: np.ndarray, sr: int, cutoff_hz: float = SONICS_EFFECTIVE_BAND_HZ,
            order: int = 8) -> np.ndarray:
    """Zero-phase Butterworth low-pass.

    Used for the cheap half of the control: it equalises *bandwidth* without
    introducing codec artifacts, which separates "the classifier was reading
    bandwidth" from "the classifier was reading MP3 quantisation noise". Those
    are different confounds with different fixes, and a single combined
    control cannot tell them apart.
    """
    nyq = sr / 2.0
    if cutoff_hz >= nyq:
        return y
    sos = signal.butter(order, cutoff_hz / nyq, btype="low", output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32, copy=False)


def _round_trip(y: np.ndarray, sr: int, fmt: str, subtype: str,
                compression: float, bitrate_mode: str | None,
                ) -> tuple[np.ndarray, int]:
    """Encode and decode through one lossy codec, returning the result."""
    y = np.ascontiguousarray(to_mono(y), dtype=np.float32)
    kw = {} if bitrate_mode is None else {"bitrate_mode": bitrate_mode}
    buf = io.BytesIO()
    try:
        sf.write(buf, y, sr, format=fmt, subtype=subtype,
                 compression_level=compression, **kw)
    except Exception as exc:  # pragma: no cover - libsndfile build dependent
        raise EncodingError(
            f"{fmt}/{subtype} encoding unavailable in this libsndfile build "
            f"({exc})."
        ) from exc
    buf.seek(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y2, sr2 = sf.read(buf, dtype="float32", always_2d=False)
    if y2.size == 0:
        raise EncodingError(f"{fmt}/{subtype} round trip produced no samples")
    return to_mono(y2), int(sr2)


def vorbis_round_trip(y: np.ndarray, sr: int, *,
                      compression: float = ALT_COMPRESSION,
                      ) -> tuple[np.ndarray, int]:
    """Round-trip through Ogg Vorbis at a bit rate matched to the MP3 control.

    This is the other half of the codec-swap control: the negative class is
    put through a codec the model never saw, at the same bit rate and the same
    sample rate, while the positive class is left exactly as it was. Nothing
    about the generators changes, so a detector that reads the generator
    should be unmoved, and a detector that reads the negative class's codec
    should fall apart.
    """
    return _round_trip(y, sr, ALT_FORMAT, ALT_SUBTYPE, compression, None)


def mp3_round_trip(y: np.ndarray, sr: int, *,
                   bitrate_mode: str = "VARIABLE",
                   compression: float = DEFAULT_COMPRESSION) -> tuple[np.ndarray, int]:
    """Encode to MP3 and decode back, returning the degraded signal.

    libsndfile exposes LAME's quality dial as ``compression`` in [0, 1) where
    higher is smaller; it does not expose a target kbps directly, and exactly
    1.0 is rejected by the encoder. The default was measured, not guessed: in
    VARIABLE mode at 16 kHz, level 0.4 produced 37,901 bps against SONICS's
    36,889 bps mean. Bitrate depends on content, so call
    :func:`calibrate_compression` on a sample of the actual corpus rather than
    trusting this constant across a libsndfile upgrade.
    """
    return _round_trip(y, sr, "MP3", "MPEG_LAYER_III", compression,
                       bitrate_mode)


def effective_bitrate(y: np.ndarray, sr: int, *,
                      compression: float = DEFAULT_COMPRESSION,
                      bitrate_mode: str | None = "VARIABLE",
                      fmt: str = "MP3",
                      subtype: str = "MPEG_LAYER_III") -> float:
    """Bits per second the encoder actually produced for this signal."""
    y = np.ascontiguousarray(to_mono(y), dtype=np.float32)
    kw = {} if bitrate_mode is None else {"bitrate_mode": bitrate_mode}
    buf = io.BytesIO()
    sf.write(buf, y, sr, format=fmt, subtype=subtype,
             compression_level=compression, **kw)
    seconds = len(y) / sr
    return 8.0 * buf.getbuffer().nbytes / max(seconds, 1e-9)


def calibrate_compression(y: np.ndarray, sr: int,
                          target_bps: int = SONICS_MEAN_BITRATE,
                          grid: tuple[float, ...] = COMPRESSION_GRID,
                          *, fmt: str = "MP3",
                          subtype: str = "MPEG_LAYER_III",
                          bitrate_mode: str | None = "VARIABLE",
                          ) -> tuple[float, float]:
    """Pick the compression level whose output bitrate is closest to SONICS.

    Returns ``(compression, measured_bps)``. Report the measured value in the
    paper next to SONICS's 36,889 bps so a reader can see how close the match
    actually was, instead of taking "matched" on trust.
    """
    best, best_err, best_bps = grid[len(grid) // 2], float("inf"), 0.0
    for c in grid:
        try:
            bps = effective_bitrate(y, sr, compression=c, fmt=fmt,
                                    subtype=subtype,
                                    bitrate_mode=bitrate_mode)
        except Exception:          # a level this libsndfile build rejects
            continue
        err = abs(bps - target_bps)
        if err < best_err:
            best, best_err, best_bps = c, err, bps
    if best_bps == 0.0:
        raise EncodingError("no usable compression level found")
    return best, best_bps


def match_channel(y: np.ndarray, sr: int, *,
                  target_sr: int = SONICS_SR,
                  compression: float = DEFAULT_COMPRESSION,
                  codec: bool = True,
                  codec_format: str = "mp3") -> tuple[np.ndarray, int]:
    """Put bona-fide audio through the AI class's channel.

    Resample to 16 kHz -- which alone removes the sample-rate confound, since
    it caps the band at the AI class's Nyquist -- then optionally round-trip
    through low-bitrate MP3 to match quantisation artifacts too.

    Set ``codec=False`` for the resample-only variant. Reporting both tells a
    reader which part of any change came from bandwidth and which from the
    codec, and the two are distinct confounds with distinct remedies.
    """
    y = to_mono(np.asarray(y, dtype=np.float32))
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr,
                             res_type="soxr_hq")
        sr = target_sr
    if codec:
        if codec_format == "mp3":
            y, sr = mp3_round_trip(y, sr, compression=compression)
        elif codec_format == "vorbis":
            y, sr = vorbis_round_trip(y, sr, compression=compression)
        else:
            raise ValueError(f"unknown codec_format {codec_format!r}")
    return y, sr


# --------------------------------------------------------------------------
# the companion ablation: can bandwidth alone do the job?
# --------------------------------------------------------------------------

BAND_FEATURE_NAMES: tuple[str, ...] = (
    "rolloff85_hz", "rolloff95_hz", "band_6k_ratio", "band_8k_ratio",
    "band_11k_ratio", "nyquist_hz", "spectral_centroid_hz",
)


def band_only_features(y: np.ndarray, sr: int, n_fft: int = 2048) -> np.ndarray:
    """Seven descriptors of *where the energy stops*, and nothing else.

    Deliberately carries no timbral information: no MFCCs, no jitter, no
    shimmer. A classifier given only these is being asked "can you tell the
    classes apart from the channel alone?". Note ``nyquist_hz`` is included on
    purpose -- if the corpora differ in sample rate, that single number is the
    label, and seeing it dominate a permutation-importance ranking is the
    cleanest possible demonstration of the confound.
    """
    y = to_mono(np.asarray(y, dtype=np.float32))
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 4))
    total = S.sum(axis=0) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    def band_ratio(lo_hz: float) -> float:
        m = freqs >= lo_hz
        if not m.any():
            return 0.0
        return float(np.mean(S[m].sum(axis=0) / total))

    r85 = float(np.mean(librosa.feature.spectral_rolloff(
        S=S, sr=sr, roll_percent=0.85)))
    r95 = float(np.mean(librosa.feature.spectral_rolloff(
        S=S, sr=sr, roll_percent=0.95)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))

    return np.array([
        r85, r95,
        band_ratio(6_000), band_ratio(8_000), band_ratio(11_000),
        float(sr) / 2.0, centroid,
    ], dtype=np.float64)
