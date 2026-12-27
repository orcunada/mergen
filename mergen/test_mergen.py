"""
Self-checks for the Mergen pipeline.

Several cases below pin the arithmetic that reported quantities rest on, so
that a published figure cannot disagree with the interval printed beside it.
Run with:  python -m pytest mergen/test_mergen.py -q
(or plain:        python mergen/test_mergen.py)
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from mergen import features, metrics, splits  # noqa: E402

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _aasist_script():
    """scripts/10_aasist.py as a module.

    The scripts directory is not a package and the file name starts with a
    digit, so it cannot be imported by name. Loading it by path is still
    better than copying the class under test into the suite.
    """
    spec = importlib.util.spec_from_file_location(
        "_aasist_script", _ROOT / "scripts" / "10_aasist.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def test_wilson_interval_small_n():
    """29/30 -> 83.3-99.4%, against the interval worked by hand."""
    lo, hi = metrics.wilson_interval(29, 30)
    assert round(lo * 100, 1) == 83.3
    assert round(hi * 100, 1) == 99.4


def test_wilson_interval_is_not_symmetric_about_the_estimate():
    """47/50 -> 83.8-97.9%. The estimate, 94.0%, is not the midpoint, 90.8%."""
    lo, hi = metrics.wilson_interval(47, 50)
    assert round(lo * 100, 1) == 83.8
    assert round(hi * 100, 1) == 97.9


def test_human_reference_n_is_about_250():
    """A human-reference CI of 92.7-97.9% implies n of about 250.

    A Wilson interval pins the n behind it, so the arithmetic is checked here
    and the n is reported rather than left implicit.
    """
    lo, hi = metrics.wilson_interval(240, 250)
    assert round(lo * 100, 1) == 92.8
    assert round(hi * 100, 1) == 97.8
    lo_k, hi_k = metrics.wilson_interval(960, 1000)
    assert round(lo_k * 100, 1) == 94.6  # what n=1000 would have given
    assert round(hi_k * 100, 1) == 97.0


def test_confusion_matrix_determines_every_derived_rate():
    """Four counts fix all five rates; none of them is free to be reported.

    Accuracy, precision, F1, specificity and FPR are not five independent
    quantities. Given TN, FP, FN and TP there is exactly one value each can
    take, so a rate printed beside a confusion matrix that does not produce
    it is an arithmetic error rather than a different measurement.
    """
    y = np.r_[np.zeros(1000, int), np.ones(1000, int)]
    s = np.r_[
        np.zeros(972), np.ones(28),      # real: 972 correct, 28 false positives
        np.zeros(42), np.ones(958),      # fake: 42 missed, 958 caught
    ]
    r = metrics.evaluate(y, s, threshold=0.5)
    assert (r.tn, r.fp, r.fn, r.tp) == (972, 28, 42, 958)
    assert round(r.accuracy * 100, 2) == 96.50       # (972 + 958) / 2000
    assert round(r.precision * 100, 1) == 97.2       # 958 / (958 + 28)
    assert round(r.f1 * 100, 2) == 96.48
    assert round(r.specificity * 100, 1) == 97.2     # 972 / 1000
    assert round(r.fpr * 100, 1) == 2.8              # 28 / 1000, i.e. 1 - spec.


def test_auc_and_eer_cannot_both_be_degenerate():
    """AUC 0.50 beside EER 0.00 is an impossible pair, so it is asserted here.

    A detector at chance has an equal error rate near a half, not zero. The
    two statistics are computed from the same scores and cannot be degenerate
    in opposite directions at the same time.
    """
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500, int), np.ones(500, int)]
    s = np.r_[rng.normal(0, 1, 500), rng.normal(0, 1, 500)]  # no signal
    auc = metrics.auc_score(y, s)
    eer, _ = metrics.equal_error_rate(y, s)
    assert 0.44 < auc < 0.56      # chance
    assert eer > 0.40             # and EER must be near 0.5, never 0.0

    s_sep = np.r_[np.zeros(500), np.ones(500)]  # perfect separation
    assert metrics.auc_score(y, s_sep) == 1.0
    assert metrics.equal_error_rate(y, s_sep)[0] < 1e-9


def test_single_class_set_refuses_specificity_and_auc():
    """A set of only AI audio has no negatives, so specificity is undefined."""
    y = np.ones(79, int)
    s = np.linspace(0, 1, 79)
    r = metrics.evaluate(y, s, threshold=0.5)
    assert r.n_real == 0
    assert np.isnan(r.specificity)
    assert r.auc is None and r.eer is None


def test_threshold_selection_is_separable_from_evaluation():
    rng = np.random.default_rng(1)
    y_dev = np.r_[np.zeros(200, int), np.ones(200, int)]
    s_dev = np.r_[rng.normal(0.3, 0.2, 200), rng.normal(0.7, 0.2, 200)]
    t = metrics.select_threshold(y_dev, s_dev)
    assert 0.2 < t < 0.8
    r = metrics.evaluate(y_dev, s_dev, threshold=t)
    assert r.threshold == t


def test_bootstrap_interval_brackets_the_mean():
    rng = np.random.default_rng(2)
    vals = rng.normal(0.9, 0.05, 500)
    lo, hi = metrics.bootstrap_interval(vals, n_boot=2000, seed=3)
    assert lo < vals.mean() < hi


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------

def _sample(tmp: pathlib.Path, name: str, label: int, group: str, source: str):
    p = tmp / name
    p.write_bytes(name.encode())
    return splits.Sample(path=p, label=label, group=group, source=source)


def test_groups_never_straddle_partitions():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = []
        for spk in range(40):
            for take in range(4):
                rows.append(_sample(tmp, f"r{spk}_{take}.wav", 0,
                                    f"spk{spk}", "librispeech"))
                # the simulated fake carries the SAME group as its original
                rows.append(_sample(tmp, f"f{spk}_{take}.wav", 1,
                                    f"spk{spk}", "simulated-fake"))
        parts = splits.build_splits(rows, seed=7)

        seen = {}
        for name, items in parts.items():
            for s in items:
                assert seen.setdefault(s.group, name) == name
        assert sum(len(v) for v in parts.values()) == len(rows)
        assert all(len(v) > 0 for v in parts.values())


def test_paired_fake_cannot_be_split_from_its_original():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = []
        for i in range(30):
            rows.append(_sample(tmp, f"real{i}.wav", 0, f"song{i}", "archive78"))
            rows.append(_sample(tmp, f"fake{i}.wav", 1, f"song{i}", "simulated-fake"))
        parts = splits.build_splits(rows, seed=11)
        where = {s.path.name: p for p, items in parts.items() for s in items}
        for i in range(30):
            assert where[f"real{i}.wav"] == where[f"fake{i}.wav"]


def test_holdout_sources_go_entirely_to_test():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = [_sample(tmp, f"r{i}.wav", 0, f"spk{i}", "librispeech")
                for i in range(60)]
        rows += [_sample(tmp, f"s{i}.wav", 1, f"sunoprompt{i}", "suno-v3")
                 for i in range(30)]
        rows += [_sample(tmp, f"u{i}.wav", 1, f"udioprompt{i}", "udio-v1")
                 for i in range(50)]
        parts = splits.build_splits(rows, seed=3,
                                    holdout_sources=("suno-v3", "udio-v1"))
        for part in ("train", "dev"):
            assert not any(s.source in ("suno-v3", "udio-v1") for s in parts[part])
        assert sum(1 for s in parts["test"] if s.source == "suno-v3") == 30
        assert sum(1 for s in parts["test"] if s.source == "udio-v1") == 50


def test_straddling_group_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = [
            _sample(tmp, "a.wav", 1, "shared", "suno-v3"),
            _sample(tmp, "b.wav", 0, "shared", "librispeech"),
        ]
        try:
            splits.build_splits(rows, seed=1, holdout_sources=("suno-v3",))
        except splits.LeakageError:
            return
        raise AssertionError("expected LeakageError for a straddling group")


def test_manifest_roundtrip_and_tamper_detection():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = [_sample(tmp, f"x{i}.wav", i % 2, f"g{i}", "corpus")
                for i in range(40)]
        man = tmp / "manifest.json"
        splits.build_splits(rows, seed=5, manifest_path=man)

        assert splits.verify_manifest(man) == []

        (tmp / "x0.wav").write_bytes(b"different content")
        problems = splits.verify_manifest(man)
        assert any("content changed" in p for p in problems)


def test_loading_test_partition_requires_explicit_opt_in():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        rows = [_sample(tmp, f"y{i}.wav", i % 2, f"g{i}", "corpus")
                for i in range(30)]
        man = tmp / "m.json"
        splits.build_splits(rows, seed=2, manifest_path=man, hash_files=False)

        assert splits.load_partition(man, "dev") is not None
        try:
            splits.load_partition(man, "test")
        except PermissionError:
            pass
        else:
            raise AssertionError("test partition loaded without allow_test")
        assert splits.load_partition(man, "test", allow_test=True) is not None


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

def _tone(path: pathlib.Path, sr=44_100, secs=1.5, f0=220.0, bandlimit=None):
    t = np.arange(int(sr * secs)) / sr
    y = (0.4 * np.sin(2 * np.pi * f0 * t)
         + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)
         + 0.05 * np.random.default_rng(0).normal(0, 1, t.size))
    if bandlimit is not None:
        Y = np.fft.rfft(y)
        Y[np.fft.rfftfreq(y.size, 1 / sr) > bandlimit] = 0
        y = np.fft.irfft(Y, y.size)
    sf.write(path, y, sr)
    return path


def test_feature_vector_is_32_dimensional_and_named():
    assert features.N_FEATURES == 32
    assert len(features.FEATURE_NAMES) == 32
    assert len(set(features.FEATURE_NAMES)) == 32
    with tempfile.TemporaryDirectory() as d:
        p = _tone(pathlib.Path(d) / "a.wav")
        v = features.extract_file(p)
        assert v.shape == (32,)
        assert np.isfinite(v).all()


def test_extraction_is_deterministic():
    with tempfile.TemporaryDirectory() as d:
        p = _tone(pathlib.Path(d) / "a.wav")
        a, b = features.extract_file(p), features.extract_file(p)
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_extraction_carries_no_fitted_state():
    """Two files must extract identically whether seen alone or together."""
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        p1 = _tone(tmp / "a.wav", f0=220.0)
        p2 = _tone(tmp / "b.wav", f0=440.0)
        solo1, solo2 = features.extract_file(p1), features.extract_file(p2)
        batch = [features.extract_file(p) for p in (p1, p2)]
        np.testing.assert_allclose(solo1, batch[0])
        np.testing.assert_allclose(solo2, batch[1])


def test_band_energy_ratio_detects_the_bandwidth_confound():
    """A band-limited 'real' and a full-band 'fake' separate on this alone."""
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        narrow = features.load_clip(_tone(tmp / "n.wav", bandlimit=7_000))
        wide = features.load_clip(_tone(tmp / "w.wav", bandlimit=None))
        assert features.band_energy_ratio(narrow, 8_000) < 1e-6
        assert features.band_energy_ratio(wide, 8_000) > \
            features.band_energy_ratio(narrow, 8_000)


def test_silent_and_tiny_files_raise_rather_than_return_garbage():
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        sf.write(tmp / "silent.wav", np.zeros(44_100), 44_100)
        try:
            features.extract_file(tmp / "silent.wav")
        except features.FeatureExtractionError:
            pass
        else:
            raise AssertionError("silent file should raise")

        sf.write(tmp / "tiny.wav", np.random.default_rng(0).normal(0, .1, 100), 44_100)
        try:
            features.extract_file(tmp / "tiny.wav")
        except features.FeatureExtractionError:
            pass
        else:
            raise AssertionError("too-short file should raise")


# --------------------------------------------------------------------------
# the published detector
# --------------------------------------------------------------------------

def test_p_ai_is_index_zero_not_index_one():
    """The AASIST sign convention, as a check rather than a comment.

    AASIST trains with bonafide=1 and spoof=0, so P(AI) is the probability of
    index 0. Flipping it does not raise anything: it inverts the detector and
    shows up only as an AUC below a half, which is why the conversion is
    confined to a single function. This is that confinement, tested.
    """
    from mergen import aasist

    # one row that AASIST calls spoof, one it calls bonafide
    L = np.array([[4.0, -4.0], [-4.0, 4.0]])
    p = aasist.p_ai_from_logits(L)
    assert p[0] > 0.98, "a confident spoof verdict must give P(AI) near 1"
    assert p[1] < 0.02, "a confident bonafide verdict must give P(AI) near 0"

    # and it is a softmax, not something that merely has the right order
    assert abs(p[0] - 1 / (1 + np.exp(-8.0))) < 1e-12


def test_p_ai_survives_logits_that_would_overflow():
    """Large logits are real: the fine-tuned model produces them by epoch 3."""
    from mergen import aasist

    p = aasist.p_ai_from_logits(np.array([[900.0, -900.0], [-900.0, 900.0]]))
    assert np.isfinite(p).all()
    assert p[0] == 1.0 and p[1] == 0.0


def _meta_npz(tmp: pathlib.Path, name: str, **over) -> pathlib.Path:
    meta = {"corpus": name, "nb_samp": 64_600, "sample_rate": 16_000,
            "dtype": "int16", "views": ["raw16", "match16", "alt16"],
            "mp3_compression": 0.45, "mp3_measured_bps": 37_699.2,
            "alt_codec": "OGG", "alt_compression": 0.65,
            "alt_measured_bps": 37_231.2, "seed": "mergen-2026",
            "written": "2026-01-01T00:00:00"}
    meta.update(over)
    path = tmp / f"{name}.npz"
    np.savez(path, meta=np.array([json.dumps(meta)]))
    return path


def test_cache_meta_ignores_per_file_fields():
    """Adding a corpus must not look like a different experimental setup.

    ``corpus`` and ``written`` differ between files by definition. While the
    build record was read from whichever file sorted first, caching one more
    corpus changed it, and the partial-run guard in scripts/10_aasist.py then
    refused to merge an hour of fine-tuning into results produced under the
    identical protocol.
    """
    WaveData = _aasist_script().WaveData
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        files = [_meta_npz(tmp, "alpha"),
                 _meta_npz(tmp, "omega", written="2026-06-06T06:06:06")]
        parts = [np.load(f, allow_pickle=False) for f in files]
        meta = WaveData._shared_meta(files, parts)
        assert "corpus" not in meta and "written" not in meta
        assert meta["mp3_measured_bps"] == 37_699.2


def test_cache_meta_rejects_a_corpus_encoded_differently():
    """A bitrate that differs between corpora turns the matched view into a
    comparison of bitrates, and nothing downstream would notice."""
    WaveData = _aasist_script().WaveData
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        files = [_meta_npz(tmp, "alpha"),
                 _meta_npz(tmp, "omega", mp3_measured_bps=96_000.0)]
        parts = [np.load(f, allow_pickle=False) for f in files]
        try:
            WaveData._shared_meta(files, parts)
        except SystemExit as exc:
            assert "mp3_measured_bps" in str(exc)
        else:
            raise AssertionError("a differently encoded corpus should raise")


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
