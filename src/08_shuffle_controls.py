"""Step 11: shuffled-label controls -- the noise floor.

With ~130 accessions and 3 folds, a correlation of +0.2 might be a real signal
or might be luck. This measures luck directly: shuffle the tolerance values
among accessions WITHIN each ancestry group, rerun the whole pipeline, and see
what correlations come out. Shuffling within groups keeps population structure
intact, so the null answers "could ancestry alone produce this?"

Observed scores are recomputed here with the same (faster) model settings used
for the shuffles, so the comparison is apples to apples.

Outputs:
  results/null_distributions.csv
  results/shuffle_test.csv
  figures/null_<stress>.png

Run:  python src/08_shuffle_controls.py          (100 shuffles)
      python src/08_shuffle_controls.py 20       (quick trial first)
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, norm
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_SHUFFLE = int(sys.argv[1]) if len(sys.argv) > 1 else 100
# PLAN.md rule, applied automatically to whichever panel is loaded.
MIN_ACCESSIONS = 100
SEED = 0

# Fast settings. Binary SNPs need very few histogram bins, and all cores are used.
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", max_bin=16,
              n_jobs=-1, random_state=0)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def rint(y):
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def pooled_rho(yv, rows, folds_of_rows, Xn):
    """Out-of-fold predictions across all folds, scored once."""
    pred = np.full(len(yv), np.nan)
    for k in np.unique(folds_of_rows):
        te = folds_of_rows == k
        tr = ~te
        if te.sum() < 5 or tr.sum() < 20:
            continue
        m = XGBRegressor(**PARAMS).fit(Xn[rows[tr]], yv[tr])
        pred[te] = m.predict(Xn[rows[te]])
    ok = ~np.isnan(pred)
    return spearmanr(pred[ok], yv[ok])[0]


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)
    Xn = np.ascontiguousarray(X.values, dtype=np.float32)
    pos = {a: i for i, a in enumerate(X.index)}

    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    fold = pd.read_csv("results/folds.csv", index_col=0)["fold"]
    fold.index = fold.index.astype(str)
    grp = pd.read_csv("results/pca_coords.csv", index_col=0)["group"]
    grp.index = grp.index.astype(str)

    rng = np.random.default_rng(SEED)
    results, nulls = [], {}

    for stress, d in tidy.groupby("stress"):
        y = d.set_index("accession_id")["value"]
        y.index = y.index.astype(str)
        y = y.loc[y.index.intersection(X.index)]
        if len(y) < MIN_ACCESSIONS:
            print(f"{stress:<11} n={len(y):>4}   SKIPPED: under the {MIN_ACCESSIONS}-accession minimum")
            continue
        y = rint(y)

        rows = np.array([pos[a] for a in y.index])
        f = fold.loc[y.index].values
        g = grp.loc[y.index].values
        yv = y.values

        t0 = time.time()
        obs = pooled_rho(yv, rows, f, Xn)
        per_fit = time.time() - t0
        print(f"\n{stress}: observed rho = {obs:+.3f}  "
              f"({per_fit:.1f}s per run, ~{per_fit * N_SHUFFLE / 60:.0f} min for "
              f"{N_SHUFFLE} shuffles)")

        null = []
        for i in range(N_SHUFFLE):
            ys = yv.copy()
            for gg in np.unique(g):                 # shuffle within ancestry group
                m = g == gg
                ys[m] = rng.permutation(ys[m])
            null.append(pooled_rho(ys, rows, f, Xn))
            if (i + 1) % 10 == 0:
                print(f"   {i + 1}/{N_SHUFFLE}", end="\r")
        null = np.array(null)
        nulls[stress] = null

        p = (1 + (null >= obs).sum()) / (len(null) + 1)
        lo, hi = np.percentile(null, [2.5, 97.5])
        results.append(dict(stress=stress, n=len(y), observed=round(float(obs), 3),
                            null_mean=round(float(null.mean()), 3),
                            null_sd=round(float(null.std()), 3),
                            null_2_5pct=round(float(lo), 3),
                            null_97_5pct=round(float(hi), 3),
                            p_value=round(float(p), 4),
                            passes_gate=bool(p < 0.05)))
        print(f"   null {null.mean():+.3f} +/- {null.std():.3f}   "
              f"95% of noise falls in [{lo:+.3f}, {hi:+.3f}]   p = {p:.3f}")

        plt.figure(figsize=(5.5, 3.6))
        plt.hist(null, bins=25, color="#bbbbbb", edgecolor="white")
        plt.axvline(obs, color="#b5473f", linewidth=2.2,
                    label=f"observed {obs:+.3f}")
        plt.axvline(hi, color="#555555", linestyle="--", linewidth=1,
                    label="95th pct of noise")
        plt.xlabel("Spearman correlation"); plt.ylabel("shuffles")
        plt.title(f"{stress}: real score vs noise (n={len(y)})")
        plt.legend(fontsize=8, frameon=False)
        plt.tight_layout(); plt.savefig(f"figures/null_{stress}.png", dpi=200); plt.close()

    res = pd.DataFrame(results).sort_values("p_value")
    res.to_csv("results/shuffle_test.csv", index=False)
    pd.DataFrame(nulls).to_csv("results/null_distributions.csv", index=False)
    print("\n" + res.to_string(index=False))
    passed = res.loc[res["passes_gate"], "stress"].tolist()
    print(f"\nStresses passing the gate (p < 0.05): {passed if passed else 'NONE'}")
