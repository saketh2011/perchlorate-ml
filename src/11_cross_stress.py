"""Step 10: cross-stress prediction -- the project's central question.

Train a model on one stress, test it on a DIFFERENT stress. If tolerance to one
stress partly predicts tolerance to another, the genetic basis is shared, which
is the premise behind predicting a stress nobody has measured.

Two tiers, decided in advance:

  PRIMARY (hypothesis tests): only pairs where BOTH stresses passed the
  within-stress gate in results/shuffle_test.csv. A model trained on a stress
  whose own trait is unpredictable cannot be expected to transfer. Each pair
  gets its own shuffled null, and p-values are Bonferroni-corrected across the
  primary tests.

  EXPLORATORY (no claims): observed scores for every ordered pair, reported as
  a heatmap and explicitly labelled exploratory.

No leakage: folds are global, so a test accession is held out of training no
matter which stress the model was trained on.

Run:  python src/11_cross_stress.py            (100 shuffles)
      python src/11_cross_stress.py 20          (quick trial)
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
MIN_ACCESSIONS = 100
SEED = 0
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", max_bin=16,
              n_jobs=-1, random_state=0)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def rint(y):
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def cross(train, test, Xn, pos, fold):
    """Train on `train`'s accessions, predict `test`'s, fold by fold."""
    te_idx = test.index
    pred = pd.Series(np.nan, index=te_idx)
    for k in fold.unique():
        tr = train.index[fold.loc[train.index] != k]
        te = te_idx[fold.loc[te_idx] == k]
        if len(te) < 5 or len(tr) < 20:
            continue
        m = XGBRegressor(**PARAMS).fit(Xn[[pos[a] for a in tr]], train.loc[tr].values)
        pred.loc[te] = m.predict(Xn[[pos[a] for a in te]])
    ok = pred.dropna()
    if len(ok) < 10:
        return np.nan
    return spearmanr(ok.values, test.loc[ok.index].values)[0]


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

    ys = {}
    for stress, d in tidy.groupby("stress"):
        y = d.set_index("accession_id")["value"]
        y.index = y.index.astype(str)
        y = y.loc[y.index.intersection(X.index)]
        if len(y) >= MIN_ACCESSIONS:
            ys[stress] = rint(y)
    names = sorted(ys)
    print(f"Stresses: {names}")

    gate = pd.read_csv("results/shuffle_test.csv")
    gated = sorted(set(gate.loc[gate["passes_gate"], "stress"]) & set(names))
    print(f"Passed the within-stress gate: {gated}")

    # ---- exploratory: every ordered pair ----------------------------------
    print("\nObserved cross-stress scores (exploratory):")
    M = pd.DataFrame(np.nan, index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            M.loc[a, b] = cross(ys[a], ys[b], Xn, pos, fold)
        print(f"  trained on {a:<11} " +
              "  ".join(f"{b[:4]}:{M.loc[a, b]:+.3f}" for b in names))
    M.to_csv("results/cross_stress_matrix.csv")

    # ---- primary: gated pairs, with nulls ---------------------------------
    pairs = [(a, b) for a in gated for b in gated if a != b]
    print(f"\nPrimary tests ({len(pairs)} pairs, Bonferroni alpha = "
          f"{0.05 / max(len(pairs), 1):.4f}):")
    rng = np.random.default_rng(SEED)
    rows, nulls = [], {}
    for a, b in pairs:
        obs = M.loc[a, b]
        t0 = time.time()
        null = []
        for i in range(N_SHUFFLE):
            ysh = ys[a].copy()
            g = grp.loc[ysh.index]
            for gg in g.unique():                 # shuffle within ancestry group
                m = g == gg
                ysh.loc[m.index[m]] = rng.permutation(ysh.loc[m.index[m]].values)
            null.append(cross(ysh, ys[b], Xn, pos, fold))
            if i == 0:
                print(f"  {a} -> {b}: observed {obs:+.3f}  "
                      f"({time.time() - t0:.0f}s per shuffle, "
                      f"~{(time.time() - t0) * N_SHUFFLE / 60:.0f} min)")
            if (i + 1) % 10 == 0:
                print(f"     {i + 1}/{N_SHUFFLE}", end="\r")
        null = np.array(null)
        nulls[f"{a}->{b}"] = null
        p = (1 + (null >= obs).sum()) / (len(null) + 1)
        alpha = 0.05 / len(pairs)
        rows.append(dict(train=a, test=b, observed=round(float(obs), 3),
                         null_mean=round(float(null.mean()), 3),
                         null_sd=round(float(null.std()), 3),
                         p_value=round(float(p), 4),
                         bonferroni_alpha=round(alpha, 4),
                         significant=bool(p < alpha)))
        print(f"     null {null.mean():+.3f} +/- {null.std():.3f}   p = {p:.4f}"
              f"   {'SIGNIFICANT' if p < alpha else 'not significant'}")

    if rows:
        res = pd.DataFrame(rows)
        res.to_csv("results/cross_stress_tests.csv", index=False)
        pd.DataFrame(nulls).to_csv("results/cross_stress_nulls.csv", index=False)
        print("\n" + res.to_string(index=False))

    # ---- heatmap ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    lim = float(np.nanmax(np.abs(M.values)))
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("tested on"); ax.set_ylabel("trained on")
    for i in range(len(names)):
        for j in range(len(names)):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > lim * 0.6 else "black")
    ax.set_title("Cross-stress prediction\n(diagonal = within-stress)")
    fig.colorbar(im, label="Spearman correlation", shrink=0.8)
    plt.tight_layout(); plt.savefig("figures/cross_stress_heatmap.png", dpi=200)
    print("\nSaved results/cross_stress_matrix.csv and figures/cross_stress_heatmap.png")
