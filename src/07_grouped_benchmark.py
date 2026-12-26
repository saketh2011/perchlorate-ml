"""Step 9: benchmark every stress TWICE -- random folds vs ancestry-grouped
folds -- and score both per-fold and pooled.

The gap between the two is the point. Random folds let a model recognise a
relative in the training set; grouped folds do not. How much the score drops
tells you how much of the apparent signal was population structure.

Both schemes use the same number of folds, so the comparison is fair.

Outputs:
  results/benchmark_comparison.csv
  results/oof_predictions.csv          (out-of-fold predictions, grouped)
  figures/random_vs_grouped.png

Run:  python src/07_grouped_benchmark.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, norm
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PLAN.md rule, applied automatically to whichever panel is loaded.
MIN_ACCESSIONS = 100

PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", random_state=0)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def rint(y):
    """Rank-based normal transform: puts every stress on the same scale."""
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def run(y, X, fold_of):
    """Return pooled rho, per-fold mean, per-fold sd, and the predictions."""
    preds = pd.Series(np.nan, index=y.index)
    per_fold = []
    for k in sorted(fold_of.unique()):
        te = y.index[fold_of.loc[y.index] == k]
        tr = y.index[fold_of.loc[y.index] != k]
        if len(te) < 5 or len(tr) < 20:
            continue
        m = XGBRegressor(**PARAMS).fit(X.loc[tr], y.loc[tr])
        p = m.predict(X.loc[te])
        preds.loc[te] = p
        per_fold.append(spearmanr(p, y.loc[te])[0])
    pooled = spearmanr(preds.dropna(), y.loc[preds.dropna().index])[0]
    return pooled, float(np.mean(per_fold)), float(np.std(per_fold)), preds


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)
    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    grouped = pd.read_csv("results/folds.csv", index_col=0)["fold"]
    grouped.index = grouped.index.astype(str)
    n_folds = grouped.nunique()

    rows, oof = [], {}
    for stress, d in tidy.groupby("stress"):
        y = d.set_index("accession_id")["value"]
        y.index = y.index.astype(str)
        y = y.loc[y.index.intersection(X.index)]
        if len(y) < MIN_ACCESSIONS:
            print(f"{stress:<11} n={len(y):>4}   SKIPPED: under the "
                  f"{MIN_ACCESSIONS}-accession minimum")
            continue
        y = rint(y)

        # matched random folds, so only the grouping differs
        rnd = pd.Series(0, index=y.index)
        for k, (_, te) in enumerate(KFold(n_folds, shuffle=True,
                                          random_state=0).split(y.index)):
            rnd.iloc[te] = k

        rp, rm, rs, _ = run(y, X, rnd)
        gp, gm, gs, preds = run(y, X, grouped)
        oof[stress] = preds
        rows.append(dict(stress=stress, n=len(y),
                         random_pooled=round(rp, 3),
                         random_fold_mean=round(rm, 3), random_fold_sd=round(rs, 3),
                         grouped_pooled=round(gp, 3),
                         grouped_fold_mean=round(gm, 3), grouped_fold_sd=round(gs, 3),
                         drop=round(rp - gp, 3)))
        print(f"{stress:<11} n={len(y):>4}  random {rp:+.3f}   grouped {gp:+.3f}"
              f"   drop {rp - gp:+.3f}")

    res = pd.DataFrame(rows).sort_values("grouped_pooled", ascending=False)
    res.to_csv("results/benchmark_comparison.csv", index=False)
    pd.DataFrame(oof).to_csv("results/oof_predictions.csv")
    print("\n" + res.to_string(index=False))

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(res))
    w = 0.38
    ax.bar(x - w/2, res["random_pooled"], w, label="random folds",
           color="#c6a15b", edgecolor="black", linewidth=0.6)
    ax.bar(x + w/2, res["grouped_pooled"], w, label="ancestry-grouped folds",
           color="#3b7a57", edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(res["stress"])
    ax.set_ylabel("Spearman correlation (pooled out-of-fold)")
    ax.set_title("Population structure inflates apparent prediction accuracy")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("figures/random_vs_grouped.png", dpi=200)
    print("\nSaved results/benchmark_comparison.csv and figures/random_vs_grouped.png")
