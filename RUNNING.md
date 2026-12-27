# Run order

Everything runs from scratch on one machine without downloading the datasets.
Audio is never written to disk: each clip is read over HTTP byte-range and
reduced to features in flight. A few hundred megabytes of traffic come out of
31 GiB of archives, and what stays on disk is 3 MB of features.

`make all` runs the whole chain. One step at a time:

## 0. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The libsndfile under `soundfile` must be 1.1 or newer and built with LAME,
because the encoding-matched control writes MP3. If it is not, `mergen/encode.py`
raises `EncodingError` rather than silently skipping the control.

## 1. Archive indices -- `make index`

```bash
python -c "from mergen import corpora; print(corpora.build_sonics_part_index(), 'members')"
python -c "from mergen import corpora; print(corpora.build_78rpm_index(700), 'items')"
```

Resolves the central directory of SONICS's ten zip archives (49074 members,
about 30 s) and the playable derivatives of the archive.org 78 RPM transfers.
No audio bytes are fetched. Runs once; the result is cached under `data/`.

## 2. Features -- `make features`

```bash
python scripts/01_build_features.py --pilot          # ~40 clips per corpus
python scripts/01_build_features.py --workers 6      # the real run (~1 h)
python scripts/01_build_features.py --only gtzan     # refresh one corpus
```

Every clip is stored in five views:

| View | What |
| --- | --- |
| `raw44` | the uncontrolled protocol, 44.1 kHz, 32 features |
| `match16` | encoding-matched control: bona fide at 16 kHz through MP3 |
| `alt16` | codec swap: bona fide at 16 kHz through Vorbis, same bit rate |
| `band` / `band16` | 7 channel descriptors, the confound probe |
| `M_*` | 64-band log-mel spectrogram, for the learned baseline |

In `alt16` the AI rows are **byte-identical** to `match16`, deliberately. The
true positive rate therefore cannot move between the two views by
construction, and the only thing that changes is the negative class's codec.

Output is `data/features_v3/<corpus>.npz` and `manifest/clips.jsonl`. With
`--only` the manifest is merged rather than replaced, so rows that were not
touched are not deleted. `--out` writes elsewhere, manifest included, so the
real manifest on disk is not overwritten.

## 3. Experiments -- `make experiments` and `make anfis`

```bash
python scripts/02_experiments.py                        # all of them
python scripts/02_experiments.py --only main,codec_swap # a selection
python scripts/03_anfis.py --optimiser adam             # pso also exists, slower
python scripts/07_cnn_baseline.py                       # the learned baseline
```

The experiments are `main`, `band`, `transfer`, `no_music`, `heldout`,
`codec_swap`, `generator_id` and `importance`.

Output is `results/numbers.json`, `results/anfis.json` and `results/cnn.json`.
**Every** number in the paper comes from these; not one figure is computed by
hand.

`02_experiments.py` also writes `results/figure_data.json`: the per-clip values
and the ROC curve that the `channel` and `roc` figures need. It is rewritten on
every run even under `--only`, because it depends on the partition rather than
on the experiments. The audit does **not** read it: it holds thousands of raw
values, and a pool that wide finds a coincidental match for almost any number
in the prose, which would stop the audit being a gate at all.

`07_cnn_baseline.py` needs torch and will use MPS where it exists, at about
four minutes per view. Without torch the rest of the paper still builds; the
representation table and figure simply lose their convolutional row.

## 4. Tables and figures -- `make tables figures`

```bash
python scripts/04_tables.py     # tex/tables/*.tex
python scripts/05_figures.py    # tex/figures/*.pdf and *.png
```

Both read `results/` and nothing else: no figure opens the feature directory
and none of them trains a model. `channel` and `roc` used to do both, which
meant anyone cloning the repository could not redraw those two figures, since
the features are not distributed; the AUC in the ROC legend was also a second,
unaudited copy of the number the tables report.

## 5. Audit and build -- `make paper`

```bash
python scripts/06_audit.py      # ties every number in the prose to numbers.json
```

It exits non-zero if a single number cannot be traced, and then `make paper`
produces no PDF. `make paper` runs the tables, the figures and the audit in
order and compiles `tex/mergen.pdf`.

## 6. Determinism -- `make determinism`

```bash
python scripts/01_build_features.py --workers 6 --out build/rebuild
python scripts/08_check_determinism.py data/features_v3 build/rebuild --quiet
```

Streams every corpus from the archives again and compares the result against
the build on disk, array by array. It is the reproducibility claim in
executable form. The measured result: everything but `ia-78rpm` is identical
bit for bit.

`ia-78rpm` was the exception for a long time. The selection rule read "the
first 320 transfers in deterministic order that **respond**", so membership of
the set depended on what archive.org was serving that day. Two early builds
differed on 4 of 8327 clips, and a build months later on 38. The selection is
now pinned to an explicit list of identifiers, and `manifest/clips.jsonl` is
that list: a pinned run fetches exactly those transfers, retries the ones that
do not answer, and reports a transfer it still cannot get rather than quietly
substituting another.

The bug this test exposed is worth recording. The partitioner originally
shuffled the *list* of isolation groups, so whenever one corpus contributed
several clips, unrelated speakers crossed the train/test boundary and every
number moved with them, by 14 points on cross-generator transfer. Each group's
role now comes from the blake2b hash of its own name, and the same four-clip
difference moves reported values by a median of 0.15 points and at most 4.6.

## 7. Waveform cache -- `make waveforms`

```bash
python scripts/09_build_waveforms.py --pilot            # ~40 clips per corpus
python scripts/09_build_waveforms.py --workers 6        # the real run (~2.5 h, 3 GB)
python scripts/09_build_waveforms.py --only ia-78rpm --resume   # fill the gaps
python scripts/09_build_waveforms.py --verify           # check against the manifest
```

Raw-waveform models such as AASIST read samples rather than features, so the
same clips are written as `int16` windows in the same three views into
`data/waveforms_v1/<corpus>.npz`: 64600 samples at 16 kHz, the released AASIST
configuration. The window is held constant across every raw-waveform model, so
that a difference between two of them is the model and not the amount of audio
it was given.

The corpus selection is **imported** from `_streams` in
`scripts/01_build_features.py` rather than restated: both passes have to choose
the same clips, and a second copy of the selection rules is a second thing that
can drift. `ia-78rpm` is pinned to the manifest, as in section 6.

`--resume` keeps the clips already cached, fetches the ones missing from the
pin and merges them, and refuses to merge if the calibration settings differ.
`--verify` installs nothing: it compares the cache on disk against the manifest
and writes the result to `results/waveform_cache.json`, which is the reader's
way of checking the paper's claim that the two passes describe the same clips.

## 8. The published detector -- `make aasist`

```bash
git clone https://github.com/clovaai/aasist third_party/aasist   # once
python scripts/10_aasist.py --only embed,zero_shot,probe   # ~12 min (GPU)
python scripts/10_aasist.py --only finetuned,scratch,heldout
python scripts/10_aasist.py --only crossdata               # FakeMusicCaps
```

`mergen/aasist.py` pins the checkout to a fixed commit and the weights to a
SHA-256, and raises an error telling you what to do if either is missing. The
model itself is never modified.

The cost is staged. One forward pass caches the 160-dimensional embedding and
the two logits for all three views (`data/aasist_embeddings.npz`), after which
the zero-shot numbers and the linear probe on the frozen representation are
immediate. Fine-tuning is something added on top rather than a precondition, so
a fine-tune that has to be cut short leaves no hole in the paper.

The sign conversion lives in one place. AASIST emits two logits and its own
code reads index 1 as *bona fide*, the opposite of the label convention here. An
inverted sign raises nothing and merely drops the AUC to around 0.3, which is
why `aasist.p_ai_from_logits` is the single source of it.

`crossdata` reads FakeMusicCaps: uncompressed 16 kHz AI music from five open
text-to-music models. It measures what happens when the generator is held fixed
and the codec moves, and it enters no fold at all; if a clip of it is ever found
in one, the run fails.

## Moving to a journal class

`tex/mergen.tex` is written against the neutral `article` class and compiles on
a basic TeX Live installation. Moving to a journal's class is a preamble change
only; nothing below `\begin{document}` depends on the class. On a system with
`siunitx` installed, delete the `\providecommand{\SI}` line from the preamble
and use `\usepackage{siunitx}` instead.
