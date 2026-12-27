"""Does SONICS sibling pairing (fake_<id>_suno_0 / _1) inflate a test score?

Measured two ways on 5,000 SONICS clips whose 32 features are already on disk:
  (1) feature-space proximity of siblings vs same-generator non-siblings
  (2) the same classifier trained under group=id vs group=file splits, and --
      the cleanest estimate -- within one leaky run, test accuracy on clips
      whose sibling is in train vs clips whose sibling is not.

No audio is touched; only the cached feature matrix and the SONICS metadata.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import pathlib
# Resolved from this file rather than hard-coded, so the script runs from
# any clone and the repository carries no one's home directory.
ROOT = pathlib.Path(__file__).resolve().parent.parent
z = np.load(f"{ROOT}/data/features/sonics-fake-part-01.npz", allow_pickle=False)
X, paths = z["features"], [str(p) for p in z["paths"]]
stems = [p.split("/")[-1] for p in paths]

def key(name):
    p = name.replace(".mp3", "").split("_")
    return (int(p[1]), p[2], int(p[3]))

df = pd.read_csv(f"{ROOT}/data/raw/sonics-fake_songs/fake_songs.csv", low_memory=False)
df["key"] = df["filename"].astype(str).str.split("/").str[-1].map(key)
df = df.drop_duplicates("key").set_index("key")
fk = [key(s) for s in stems]
keep = np.array([k in df.index for k in fk])
X = X[keep]
meta = df.loc[[k for k in fk if k in df.index]]
algo = meta["algorithm"].to_numpy()
song = meta["id"].to_numpy().astype(str)
variant = np.array([k[2] for k in fk if k in df.index])
y = np.isin(algo, ["udio-30s", "udio-120s"]).astype(int)   # 1 = Udio, 0 = Suno
n = len(y)
print(f"n = {n}   Udio = {y.sum()}   Suno = {n - y.sum()}   ids = {len(set(song))}")

# which clips have their sibling present in this feature matrix?
cnt = pd.Series(song).value_counts()
has_sib = np.array([cnt[s] > 1 for s in song])
print(f"clips whose sibling is also in this matrix: {has_sib.sum()} ({has_sib.mean():.1%})")
print(f"variant counts: {dict(zip(*np.unique(variant, return_counts=True)))}")

# ---------------------------------------------------------------- (1) distance
Z = StandardScaler().fit_transform(X)
rng = np.random.default_rng(0)
sib_d, rand_d = [], []
by_id = {}
for i, s in enumerate(song):
    by_id.setdefault(s, []).append(i)
for s, idx in by_id.items():
    if len(idx) == 2:
        sib_d.append(np.linalg.norm(Z[idx[0]] - Z[idx[1]]))
# random same-generator, different-id pairs, matched in count
for _ in range(len(sib_d)):
    while True:
        i, j = rng.integers(0, n, 2)
        if algo[i] == algo[j] and song[i] != song[j]:
            rand_d.append(np.linalg.norm(Z[i] - Z[j])); break
sib_d, rand_d = np.array(sib_d), np.array(rand_d)
print("\n--- (1) feature-space distance (32-d, z-scored) ---")
print(f"sibling pairs            n={len(sib_d):5d}  median {np.median(sib_d):.2f}  "
      f"mean {sib_d.mean():.2f}  p10 {np.quantile(sib_d,.1):.2f}")
print(f"same-generator non-sibs  n={len(rand_d):5d}  median {np.median(rand_d):.2f}  "
      f"mean {rand_d.mean():.2f}  p10 {np.quantile(rand_d,.1):.2f}")
print(f"ratio of medians: {np.median(rand_d)/np.median(sib_d):.2f}x")

# nearest-neighbour test: how often is a clip's 1-NN its own sibling?
D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2) if n <= 6000 else None
np.fill_diagonal(D, np.inf)
nn = D.argmin(axis=1)
sib_hit = np.array([song[i] == song[nn[i]] for i in range(n)])
print(f"1-NN is the clip's own sibling: {sib_hit[has_sib].mean():.1%} of clips that have one "
      f"(chance would be ~{1/ (n-1):.3%})")

# ---------------------------------------------------------------- (2) splits
def run(seed, by_group):
    rng = np.random.default_rng(seed)
    if by_group:                       # honest: whole id goes to one side
        ids = np.array(sorted(set(song))); rng.shuffle(ids)
        cut = int(.70 * len(ids)); tr_ids = set(ids[:cut])
        itr = np.array([s in tr_ids for s in song])
    else:                              # leaky: split individual files
        perm = rng.permutation(n); itr = np.zeros(n, bool)
        itr[perm[:int(.70 * n)]] = True
    ite = ~itr
    sc = StandardScaler().fit(X[itr])
    out = {}
    for nm, m in (("gradient-boosting", GradientBoostingClassifier(random_state=0)),
                  ("logistic", LogisticRegression(max_iter=2000))):
        m.fit(sc.transform(X[itr]), y[itr])
        p = m.predict_proba(sc.transform(X[ite]))[:, 1]
        acc = ((p >= .5).astype(int) == y[ite]).mean()
        out[nm] = (acc, roc_auc_score(y[ite], p), (p >= .5).astype(int) == y[ite])
    tr_ids = set(song[itr])
    sib_in_train = np.array([s in tr_ids for s in song[ite]])
    return out, ite, sib_in_train

print("\n--- (2) same model, two split rules, 5 seeds ---")
print(f"{'seed':>4}  {'model':<18} {'group=id (honest)':>18} {'group=file (leaky)':>19} {'gap':>8}")
agg = {}
for seed in range(5):
    h, _, _ = run(seed, True)
    l, ite, sib = run(seed, False)
    for nm in h:
        agg.setdefault(nm, []).append((h[nm][0], l[nm][0]))
        print(f"{seed:>4}  {nm:<18} {h[nm][0]:>17.2%} {l[nm][0]:>18.2%} "
              f"{l[nm][0]-h[nm][0]:>+8.2%}")
print()
for nm, v in agg.items():
    a = np.array(v)
    print(f"{nm:<18} honest {a[:,0].mean():.2%} +- {a[:,0].std():.2%}   "
          f"leaky {a[:,1].mean():.2%} +- {a[:,1].std():.2%}   "
          f"inflation {100*(a[:,1]-a[:,0]).mean():+.2f} pts")

print("\n--- (3) within one leaky run: did having your sibling in train help? ---")
print(f"{'seed':>4}  {'model':<18} {'sibling IN train':>17} {'sibling NOT in train':>21} {'gap':>8}  {'n_in':>6} {'n_out':>6}")
gaps = {}
for seed in range(5):
    l, ite, sib = run(seed, False)
    for nm, (acc, auc, correct) in l.items():
        a_in, a_out = correct[sib].mean(), correct[~sib].mean()
        gaps.setdefault(nm, []).append(a_in - a_out)
        print(f"{seed:>4}  {nm:<18} {a_in:>16.2%} {a_out:>20.2%} {a_in-a_out:>+8.2%}  "
              f"{sib.sum():>6} {(~sib).sum():>6}")
print()
for nm, g in gaps.items():
    g = np.array(g)
    print(f"{nm:<18} mean per-clip advantage from having a sibling in train: "
          f"{100*g.mean():+.2f} pts  (sd {100*g.std():.2f})")
