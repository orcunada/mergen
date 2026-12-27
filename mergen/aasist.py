"""
The published detector, as published: official code, official weights.

A comparison against a published detector is worth reporting only if the
detector really is the published one. A simplified reimplementation that
scores at chance is evidence of nothing except that it was not working, and it
is indistinguishable from a genuine domain-mismatch finding, so the two cannot
be told apart after the fact. This module removes the ambiguity in advance: it
loads Naver's released implementation at a pinned commit, loads the released
ASVspoof-LA weights, verifies their checksum, and refuses to run on anything it
cannot identify.

The checkout is not vendored into this repository. It carries its own MIT
licence and its own history, and a copy here would be one more thing that can
drift from upstream; `require_checkout` prints the exact command instead, with
the commit this paper's numbers were produced at.

Scoring convention, which is easy to get backwards and expensive to get wrong:
AASIST emits two logits and the released code reads ``out[:, 1]`` as the
*bonafide* score, with its training labels bonafide=1 and spoof=0. In this
project label 1 is the AI class, so the quantity comparable to every other
score in the paper is the spoof probability, ``softmax(out)[:, 0]``. Scoring
with the sign flipped would turn a strong detector into a perfectly inverted
one and show up as an AUC near zero rather than as an error, so
`p_ai_from_logits` is the only place the convention is applied and everything
that scores -- `spoof_scores`, the fine-tuning loop, and every experiment that
reads cached logits -- goes through it.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKOUT = PROJECT_ROOT / "third_party" / "aasist"
REPO_URL = "https://github.com/clovaai/aasist"

# The commit and weight files this paper's AASIST numbers were produced with.
PINNED_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
WEIGHT_SHA256 = {
    "AASIST.pth":
        "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
    "AASIST-L.pth":
        "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
}
# AASIST's released configuration reads this many samples at 16 kHz (~4.04 s).
NB_SAMP = 64_600
SAMPLE_RATE = 16_000


class AasistError(RuntimeError):
    """The checkout is missing, or is not the one these numbers came from."""


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_checkout(variant: str = "AASIST") -> pathlib.Path:
    """The checkout, verified. Raises with instructions when it is absent."""
    weights = CHECKOUT / "models" / "weights" / f"{variant}.pth"
    if not weights.exists():
        raise AasistError(
            f"{weights} not found. The comparison needs the official "
            f"implementation, which this repository does not vendor:\n\n"
            f"    git clone {REPO_URL} third_party/aasist\n"
            f"    git -C third_party/aasist checkout {PINNED_COMMIT}\n")
    want = WEIGHT_SHA256.get(f"{variant}.pth")
    got = _sha256(weights)
    if want and got != want:
        raise AasistError(
            f"{weights} has sha256 {got}, expected {want}. These are not the "
            f"weights the reported numbers were produced with; re-clone at "
            f"commit {PINNED_COMMIT} rather than reporting from these.")
    return CHECKOUT


@contextlib.contextmanager
def _on_path(root: pathlib.Path):
    """Import the checkout's modules without leaving it on sys.path."""
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(root))


def model_config(root: pathlib.Path, variant: str = "AASIST") -> dict:
    conf = json.loads((root / "config" / f"{variant}.conf").read_text())
    return conf["model_config"]


def build_model(*, variant: str = "AASIST", pretrained: bool = True,
                device: str = "cpu"):
    """AASIST with its released weights, ready to score or to fine-tune.

    ``pretrained=False`` gives the same architecture at random initialisation,
    which is the honest control for "did the ASVspoof weights matter, or is it
    the architecture": both are reported.
    """
    import torch

    root = require_checkout(variant)
    with _on_path(root):
        spec = importlib.util.spec_from_file_location(
            "_aasist_model", root / "models" / "AASIST.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    model = mod.Model(model_config(root, variant))
    if pretrained:
        state = torch.load(root / "models" / "weights" / f"{variant}.pth",
                           map_location="cpu", weights_only=True)
        # strict: a silently partial load is how a "comparison" ends up
        # measuring a half-initialised network.
        model.load_state_dict(state, strict=True)
    return model.to(device)


def n_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def to_float(w: np.ndarray) -> np.ndarray:
    """int16 cache -> the float range soundfile would have handed AASIST."""
    return (w.astype(np.float32) / 32768.0)


def p_ai_from_logits(L: np.ndarray) -> np.ndarray:
    """P(AI) from the two logits, under AASIST's bonafide=1 / spoof=0 labels.

    The single place the convention is applied. Cached logits have to be
    converted in more than one experiment, and a second copy of this
    expression is a second chance to get the index the wrong way round --
    which would not raise, it would invert the detector.
    """
    L = np.asarray(L, dtype=np.float64)
    L = L - L.max(axis=1, keepdims=True)      # stable, same result
    e = np.exp(L)
    return e[:, 0] / e.sum(axis=1)


def spoof_scores(model, W: np.ndarray, *, device: str = "cpu",
                 batch: int = 32) -> np.ndarray:
    """P(AI) per row, under AASIST's own bonafide=1 / spoof=0 convention."""
    import torch

    model.eval()
    out = np.empty(len(W), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(W), batch):
            x = torch.from_numpy(to_float(W[i:i + batch])).to(device)
            _, logits = model(x)
            out[i:i + batch] = p_ai_from_logits(
                logits.float().cpu().numpy())
    return out
