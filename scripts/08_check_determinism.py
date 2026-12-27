#!/usr/bin/env python3
"""
Compare two feature builds and report, array by array, whether they agree.

A paper that claims its numbers can be reproduced is claiming that running the
pipeline twice gives the same answer. That is a testable claim, and it was
false here once: two builds of the same protocol disagreed by fourteen points
on cross-generator TPR. The cause was not the feature extraction, which is
bit-exact -- it was the partition, which shuffled the list of isolation groups
and so moved unrelated speakers across the train/test line whenever one corpus
delivered a slightly different set. That is fixed in 02_experiments.py by
hashing each group's own name, and this script is what makes the underlying
claim checkable rather than asserted.

Usage::

    python scripts/01_build_features.py --out /tmp/rebuild
    python scripts/08_check_determinism.py data/features_v3 /tmp/rebuild

What it reports, per corpus and per array:

* identical -- bit-for-bit equal,
* a maximum absolute difference and how many rows carry one, when not.

``meta`` is excluded from the verdict because it records the wall-clock time
the file was written, which differs by construction and means nothing. Rows
are matched by ``uid`` rather than by position, so a build that selected the
same clips in a different order still compares correctly, and a build that
selected *different* clips is reported as such instead of being silently
compared row against mismatched row.

Exit status 0 means the two builds agree; 1 means they do not.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

# Written at build time, differs between runs by design.
IGNORE = {"meta"}


def load(path: pathlib.Path) -> dict[str, np.lib.npyio.NpzFile]:
    files = sorted(path.glob("*.npz"))
    if not files:
        raise SystemExit(f"no feature files in {path}")
    return {f.stem: np.load(f, allow_pickle=False) for f in files}


def align(a, b) -> tuple[np.ndarray, np.ndarray] | None:
    """Index arrays putting the two builds' rows in a common uid order."""
    ua, ub = a["uid"], b["uid"]
    common = sorted(set(ua.tolist()) & set(ub.tolist()))
    if not common:
        return None
    pa = {u: i for i, u in enumerate(ua.tolist())}
    pb = {u: i for i, u in enumerate(ub.tolist())}
    return (np.array([pa[u] for u in common]),
            np.array([pb[u] for u in common]))


def compare_array(A: np.ndarray, B: np.ndarray) -> tuple[bool, str]:
    if A.shape != B.shape:
        return False, f"shape {A.shape} vs {B.shape}"
    if A.dtype.kind in "USO":
        n = int((A != B).sum())
        return n == 0, "identical" if n == 0 else f"{n} entries differ"
    A64, B64 = A.astype(np.float64), B.astype(np.float64)
    both_nan = np.isnan(A64) & np.isnan(B64)
    d = np.where(both_nan, 0.0, np.abs(A64 - B64))
    if not np.isfinite(d).all():
        return False, "non-finite difference (one build has inf/nan)"
    mx = float(d.max()) if d.size else 0.0
    if mx == 0.0:
        return True, "identical"
    rows = (d.reshape(len(A64), -1) > 0).any(axis=1).sum() if A64.ndim else 1
    return False, f"max|d|={mx:.3e} across {int(rows)}/{len(A64)} rows"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=pathlib.Path)
    ap.add_argument("right", type=pathlib.Path)
    ap.add_argument("--quiet", action="store_true",
                    help="print only the arrays that differ")
    args = ap.parse_args()

    L, R = load(args.left), load(args.right)
    only_left, only_right = sorted(set(L) - set(R)), sorted(set(R) - set(L))
    for name in only_left:
        print(f"! {name}: present only in {args.left}")
    for name in only_right:
        print(f"! {name}: present only in {args.right}")

    bad = bool(only_left or only_right)
    for name in sorted(set(L) & set(R)):
        a, b = L[name], R[name]
        idx = align(a, b)
        if idx is None:
            print(f"! {name}: the two builds share no clip ids")
            bad = True
            continue
        ia, ib = idx
        n_a, n_b = len(a["uid"]), len(b["uid"])
        note = "" if n_a == n_b == len(ia) else \
            f"  [{len(ia)} shared of {n_a}/{n_b}]"
        if len(ia) != n_a or len(ib) != n_b:
            bad = True
        print(f"--- {name}{note}")

        keys = sorted((set(a.files) | set(b.files)) - IGNORE)
        for k in keys:
            if k not in a.files or k not in b.files:
                print(f"  ! {k}: present in only one build")
                bad = True
                continue
            A, B = a[k], b[k]
            # per-clip arrays get aligned; anything else compares whole
            if A.ndim and len(A) == n_a and len(B) == n_b:
                A, B = A[ia], B[ib]
            ok, msg = compare_array(A, B)
            bad |= not ok
            if not ok or not args.quiet:
                print(f"  {'ok  ' if ok else 'DIFF'} {k}: {msg}")

    print()
    if bad:
        print("determinism check FAILED: the two builds do not agree.",
              file=sys.stderr)
        return 1
    print("determinism check OK: the two builds are bit-for-bit identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
