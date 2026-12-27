# MERGEN

Source code, selection manifests and result files for *MERGEN: A Controlled
Protocol for AI-Generated Music Detection and What It Reveals About the
Standard Evaluation Set*.

The repository carries no audio. Every corpus used here is public, and
`mergen/remote.py` reads the clips it needs directly out of the published
archives over HTTP range requests, a few hundred kilobytes per clip instead
of the 31 GiB the archives weigh. What is committed is the *selection*:
`manifest/clips.jsonl` names every archive member that contributed a feature
vector, so the sample set can be rebuilt exactly, or checked against, without
anyone redistributing a byte of copyrighted audio.

## What is measured

Three representations are put to the same question under the same controls. A
32-dimensional psycho-acoustic representation (13 MFCC means, 13 MFCC standard
deviations, spectral centroid, spectral flux, 85 % rolloff, zero-crossing rate,
jitter, shimmer) feeds a gradient-boosted ensemble; a small convolutional
network is trained from scratch on 64-band log-mel spectrograms of the same
clips; and the penultimate embedding of a published speech anti-spoofing
detector is frozen and probed with a logistic regression. A first-order Sugeno
ANFIS sits beside the ensemble as an explanation layer rather than as a
classifier, and is measured by its fidelity to the decisions it explains.

## The control that decides the result

Every clip in the AI class is MPEG-2 Layer III at **16 kHz**, mean bit rate
36 889 bps. This was verified on twelve clips across three archive parts and
both generators, by manual MPEG frame-header parsing and by libsndfile
independently (`results/sonics_encoding_audit.txt`). Its spectrum therefore
ends at 8 kHz, and in practice at about 6 kHz. The bona-fide music class
(GTZAN) is 22.05 kHz.

On the pilot sample the ratio of energy above 8 kHz is 3.4 × 10⁻⁷ for AI music
and 2.1 × 10⁻² for human music: five orders of magnitude apart on a single
descriptor that says nothing whatsoever about Suno or Udio. A detector can
score very highly on that difference alone while having learned nothing about
generators. No amount of leakage-safe *splitting* removes it, because the
confound lives in the recording channel and not in the partition.

So every clip is processed twice. In the `raw44` view the protocol runs
uncontrolled, as the field normally runs it. In the `match16` view the
bona-fide class is put through the AI class's channel, resampled to 16 kHz and
round-tripped through MP3 at a calibrated bit rate (37 699 bps measured against SONICS's 36 889), so
each side carries exactly one codec generation. Both numbers are reported.
A third view, seven bandwidth descriptors and nothing else, localises how much
of any gap the channel can account for by itself.

A matched channel is still a channel, though, and that matters most for a
model strong enough to read it: the bona-fide side carries LAME at a
calibrated quality while the AI side carries the generator's own encoder. So
there is a fourth view, in which the bona-fide side is round-tripped through
Ogg Vorbis at the same sample rate and the same measured bit rate while the AI
side is left byte-identical. A model fitted on the MP3-matched view and scored
on this one cannot change its TPR -- the positive rows are the same rows --
so any movement is specificity, and specificity is then a direct measurement
of how much of the controlled result was the codec rather than the generator.

## Layout

```
mergen/          library code
  remote.py      range-reads inside remote ZIP64 archives and live tar streams
  corpora.py     one selection rule per corpus, with its isolation group
  encode.py      the encoding-matched control and the bandwidth probe
  features.py    the 32-dimensional representation
  splits.py      group-isolating partitioner and the reproducibility manifest
  metrics.py     every reported quantity, derived from a single pass
  anfis.py       first-order Sugeno ANFIS, clustered rules, MDL pruning
  aasist.py      the published detector at a pinned commit, weights checksummed
scripts/         01-06 run in order, see RUNNING.md
  07_cnn_...     the learned baseline: the same question put to a CNN
  08_check_...   diffs two feature builds; the reproducibility claim, tested
  09_build_...   the raw-waveform cache the published detector reads
  10_aasist.py   the published detector, zero-shot and as a frozen probe
manifest/        which clip went where, and which archive member it came from
results/         numbers.json plus the standalone audits
  figure_data...  the per-clip values and ROC curve the figures draw, so that
                  a clone can redraw them without the 656 MiB of features
```

## Reproducing

See `RUNNING.md`, or `make all`. In short: create the virtualenv, build the
archive index once, run `scripts/01_build_features.py`, then
`scripts/02_experiments.py`. Nothing writes audio to disk, and nothing needs a
GPU -- the learned baseline trains in about four minutes per view on Apple
silicon and will fall back to the CPU.

The paper itself needs none of that. `results/` is committed, so a fresh clone
compiles `tex/mergen.pdf` from the measurements alone: `make paper` regenerates
every table and figure from the JSON, re-runs the audit and calls pdflatex. The
feature build is only needed to *re-measure*.

`make determinism` rebuilds every corpus from the archives and diffs the
result against the build already on disk. It is the claim of reproducibility
stated as a command. It is worth running: an earlier version of the
partitioner shuffled the list of isolation groups rather than hashing each
group's name, so one corpus delivering a slightly different set of clips moved
unrelated speakers across the train/test line, and two builds of the same
protocol disagreed by fourteen points on cross-generator TPR. The features
themselves were bit-exact the whole time.

## Data

| Corpus | Role | Source |
| --- | --- | --- |
| SONICS (chirp-v3, udio-120s) | AI music | huggingface.co/datasets/awsaf49/sonics |
| GTZAN | human music | huggingface.co/datasets/marsyas/gtzan |
| Internet Archive 78 RPM | human music | archive.org/details/georgeblood |
| Google Speech Commands v0.02 | human speech | download.tensorflow.org |
| LibriSpeech dev-clean + dev-other | human speech | openslr.org/12 |
| FSDD | human speech | github.com/Jakobovski/free-spoken-digit-dataset |

Each corpus is used under its own licence; `mergen/sources.py` records them.
The AI class comes from SONICS rather than from generator CDN links: those
links expire, and a corpus that cannot be refetched cannot be checked by a
reader. SONICS is published, citable and addressable by archive member, which
is what `manifest/clips.jsonl` records.

## Known limitations recorded in code, not only in the paper

- SONICS places `chirp-v3`, `chirp-v2-xxl-alpha` and `udio-30s` in its
  validation and test splits only. Training on chirp-v3 songs re-partitions
  material the benchmark designed to be unseen. The split used here is
  song-disjoint, so it is not leakage, but the resulting figure is
  *within*-generator performance and must not be described as generalisation.
- GTZAN contains repeated and mislabelled excerpts (Sturm, 2013). Grouping by
  filename is the strongest grouping its metadata supports and cannot rule out
  two partitions sharing a recording.
- LibriSpeech dev-clean and dev-other together contain far fewer speakers than
  Speech Commands; speaker diversity in the bona-fide speech class comes
  mostly from the latter.
- FSDD is 8 kHz, i.e. narrower than the AI class rather than wider. It is a
  supporting corpus with six speakers and cannot carry a speaker-independent
  claim on its own.

## Citing

See `CITATION.cff`. Please cite the paper rather than the repository; the
repository exists so that the paper's numbers can be checked.

## Licence

MIT, see `LICENSE`. It covers the code and the generated result files only,
as `NOTICE` states: the corpora and the published model weights carry their
own licences and are not redistributed here; `mergen/sources.py` records the
licence and citation of each source.
