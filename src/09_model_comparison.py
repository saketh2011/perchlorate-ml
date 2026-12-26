"""Step 9b: is XGBoost the wrong tool?

Trees look for a few variables with strong effects. Polygenic traits are the
opposite: thousands of variants each nudging the trait slightly. Ridge
regression sums many small effects with shrinkage, and is what plant and animal
breeders actually use for genomic prediction (it is equivalent to GBLUP/rrBLUP
when applied to standardised marker data).

This scores every stress with both model classes under the SAME ancestry-grouped
folds, so the only thing that differs is the model.

Outputs:
  results/model_comparison.csv
  figures/model_comparison.png

Run:  python src/09_model_comparison.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, norm
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PLAN.md rule, applied automatically to whichever panel is loaded.
MIN_ACCESSIONS = 100
ALPHAS = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]      # shrinkage strengths to try
XGB = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.2, tree_method="hist", max_bin=16,
           n_jobs=-1, random_state=0)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def rint(y):
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def fit_ridge(Xtr, ytr, Xte):
    """Ridge with alpha chosen inside the training data only (no leakage)."""
    n = len(ytr)
    inner = np.arange(n) % 3
    best, best_score = ALPHAS[0], -2.0
    for a in ALPHAS:
        rh = []
        for k in range(3):
            tr, te = inner != k, inner == k
            if te.sum() < 5:
                continue
            m = Ridge(alpha=a).fit(Xtr[tr], ytr[tr])
            rh.append(spearmanr(m.predict(Xtr[te]), ytr[te])[0])
        s = np.nanmean(rh) if rh else -2.0
        if s > best_score:
            best, best_score = a, s
    m = Ridge(alpha=best).fit(Xtr, ytr)
    return m.predict(Xte), best


def evaluate(yv, rows, folds, Xn, kind):
    pred = np.full(len(yv), np.nan)
    alphas = []
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        if te.sum() < 5 or tr.sum() < 20:
            continue
        if kind == "xgboost":
            m = XGBRegressor(**XGB).fit(Xn[rows[tr]], yv[tr])
            pred[te] = m.predict(Xn[rows[te]])
        else:
            pred[te], a = fit_ridge(Xn[rows[tr]], yv[tr], Xn[rows[te]])
            alphas.append(a)
    ok = ~np.isnan(pred)
    return spearmanr(pred[ok], yv[ok])[0], alphas


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)
    Xn = np.ascontiguousarray(X.values, dtype=np.float32)
    Xn -= Xn.mean(axis=0)                 # centring matters for ridge
    pos = {a: i for i, a in enumerate(X.index)}

    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    fold = pd.read_csv("results/folds.csv", index_col=0)["fold"]
    fold.index = fold.index.astype(str)

    rows_out = []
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
        yv = y.values

        rx, _ = evaluate(yv, rows, f, Xn, "xgboost")
        rr, alphas = evaluate(yv, rows, f, Xn, "ridge")
        rows_out.append(dict(stress=stress, n=len(y),
                             xgboost=round(float(rx), 3),
                             ridge=round(float(rr), 3),
                             gain=round(float(rr - rx), 3),
                             alphas=alphas))
        print(f"{stress:<11} n={len(y):>4}   xgboost {rx:+.3f}   ridge {rr:+.3f}"
              f"   gain {rr - rx:+.3f}")

    res = pd.DataFrame(rows_out).sort_values("ridge", ascending=False)
    res.to_csv("results/model_comparison.csv", index=False)
    print("\n" + res.drop(columns=["alphas"]).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(res)); w = 0.38
    ax.bar(x - w/2, res["xgboost"], w, label="XGBoost (trees)",
           color="#c6a15b", edgecolor="black", linewidth=0.6)
    ax.bar(x + w/2, res["ridge"], w, label="Ridge (additive, GBLUP-like)",
           color="#3b7a57", edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(res["stress"])
    ax.set_ylabel("Spearman correlation (pooled, ancestry-grouped folds)")
    ax.set_title("Model class comparison")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig("figures/model_comparison.png", dpi=200)
    print("\nSaved results/model_comparison.csv and figures/model_comparison.png")
