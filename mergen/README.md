# `mergen` — library code

The measurement code behind the study. Nothing in this package reads or writes
audio files to disk: `remote.py` range-reads the clips it needs out of the
published archives, and what the repository carries is the selection rather
than the bytes.

Results are not documented here. Every reported quantity lives in
`results/numbers.json` and its companions, every table and figure is generated
from those files by `scripts/04_tables.py` and `scripts/05_figures.py`, and
`scripts/06_audit.py` refuses to build the paper if a number in the prose
cannot be traced back to one of them.

## Install

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest mergen/test_mergen.py mergen/test_models.py    # 55 tests
```

`soundfile` needs a libsndfile built with LAME, because the encoding-matched
control writes MP3; a build without it raises `EncodingError` rather than
silently skipping the control.

On macOS with NumPy built against Apple's Accelerate BLAS, ordinary matrix
products emit `RuntimeWarning: divide by zero encountered in matmul`. `a @ a`
on random finite data at n >= 50 reproduces it. It is a floating-point-flag
artifact of that BLAS and is deliberately not suppressed, because suppressing
it would hide real warnings.

## Modules

| file | what it does |
|---|---|
| `remote.py` | range-reads inside remote ZIP64 archives and live tar streams |
| `sources.py` | corpus registry, with the licence and citation of each source |
| `ingest.py` | streaming fetch and decode; nothing is written to disk |
| `catalog.py` | corpus metadata to grouped samples, one rule per corpus |
| `corpora.py` | the selection rules themselves, with their isolation groups |
| `encode.py` | the encoding-matched control, the codec swap, the band probe |
| `features.py` | the 32-dimensional representation, at 44.1 kHz, no fitted state |
| `splits.py` | group-isolating partitioner and the reproducibility manifest |
| `metrics.py` | every reported quantity, derived from a single pass |
| `baselines.py` | majority, crisp rules, logistic, boosting, in one harness |
| `anfis.py` | first-order Sugeno ANFIS: clustered rule base, MDL pruning |
| `aasist.py` | the published detector: pinned commit, checksummed weights |
| `exp_sibling_leakage.py` | does SONICS sibling pairing inflate a test score |
| `test_mergen.py`, `test_models.py` | the self-checks |

## What the design enforces

- **Extraction holds no fitted state.** Scaling and PCA belong in a
  scikit-learn Pipeline fitted on the training fold.
  `test_extraction_carries_no_fitted_state` checks that a file extracts
  identically alone and inside a batch.
- **The 32 dimensions are enumerated** component by component in
  `features.py`, so that the parts can be checked against the whole.
- **`dev` and `test` are different partitions.** `load_partition(..., "test")`
  raises unless `allow_test=True` is passed. Every threshold and sensitivity
  sweep reads `dev`; `test` is opened once.
- **Roles are assigned by hashing each group's own name**, not by shuffling the
  list of groups. With a shuffle, a group's role depends on how many other
  groups there are and in what order, so one corpus delivering one extra clip
  moves unrelated groups across the train and test boundary.
- **Undefined metrics return `None`, not a number.** A set containing only
  synthetic audio has no negatives, so specificity, AUC and EER are not
  computed for it.
- **Metrics come from one pass.** `evaluate()` returns the confusion matrix,
  accuracy, precision, recall, specificity, F1, FPR, AUC, EER and Wilson
  intervals together, each with the n it rests on, so that two of them cannot
  be computed at different times by different code and then disagree.

## What the fuzzy layer costs

Three consequences of running ANFIS at this width are worth knowing before
reading any result from it.

- **The rule base is clustered, not gridded.** Three membership functions over
  32 features would be 3^32 = 1,853,020,188,851,841 rules. `summary()` prints
  both that figure and the rule count actually in the model.
- **Every firing strength is a logarithm.** The product of 32 membership
  degrees underflows float64; for narrow membership functions every rule
  underflows on some samples and the normaliser becomes 0/0.
  `test_log_space_normalisation_survives_32_features` demonstrates both the
  collapse and that the log path survives it.
- **A rule costs 4d+1 parameters.** At d = 32 that is 129 per rule, so twelve
  rules is 1,548 parameters and wants on the order of 15,000 training samples.
  `min_recommended_samples()` states the figure and `summary()` prints it.

The layer is fitted on the ensemble's decisions rather than on the ground
truth, and what is reported for it is fidelity to those decisions. An
explanation that disagrees with the decision it accompanies is not a
transparency mechanism, and its own accuracy is a property of the thing being
explained rather than of the explanation.
