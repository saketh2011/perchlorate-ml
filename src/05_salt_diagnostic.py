"""Diagnostic: is the salt pipeline broken, or is the salt ratio just noisy?

Runs the same model on three versions of the SAME salt dataset:
  MRL0    (640) root length with no salt  -- an ordinary growth trait
  MRL125  (680) root length at 125 mM NaCl
  ratio   (680/640) the tolerance index, our pre-registered primary trait

If MRL0 predicts well but the ratio does not, the pipeline is fine and the
ratio is simply noisy. If nothing predicts, the data handling is wrong.

This does NOT change the primary trait. It only explains the result.

Run:  python src/05_salt_diagnostic.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

os.makedirs("results", exist_ok=True)

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

BASE = "https://arapheno.1001genomes.org/rest"
PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", random_state=0)


def values_for(pid):
    local = f"data/raw_pheno_{pid}.csv"
    raw = pd.read_csv(local) if os.path.exists(local) else pd.read_csv(
        f"{BASE}/phenotype/{pid}/values.csv")
    acc = next(c for c in raw.columns if "accession" in c.lower() and "id" in c.lower())
    val = next(c for c in raw.columns if "value" in c.lower())
    s = raw[[acc, val]].dropna().groupby(acc)[val].mean()
    s.index = s.index.astype(int).astype(str)
    return s


def score(y, X):
    ids = y.index.intersection(X.index)
    rhos = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(ids):
        m = XGBRegressor(**PARAMS).fit(X.loc[ids[tr]], y.loc[ids[tr]])
        rhos.append(spearmanr(m.predict(X.loc[ids[te]]), y.loc[ids[te]])[0])
    return len(ids), float(np.mean(rhos)), float(np.std(rhos))


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)

    mrl0, mrl125 = values_for(640), values_for(680)
    ids = mrl0.index.intersection(mrl125.index)
    ratio = (mrl125.loc[ids] / mrl0.loc[ids].replace(0, np.nan)).dropna()
    lo, hi = ratio.quantile([0.001, 0.999])
    ratio = ratio[(ratio >= lo) & (ratio <= hi)]

    rows = []
    for label, y in [("MRL0 (no salt, control)", mrl0),
                     ("MRL125 (salt, raw)", mrl125),
                     ("ratio 125/0 (primary trait)", ratio)]:
        n, rho, sd = score(y, X)
        rows.append(dict(trait=label, n=n, rho=round(rho, 3), sd=round(sd, 3)))
        print(f"  {label:<30} n={n:>4}  rho={rho:+.3f} +/- {sd:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv("results/salt_diagnostic.csv", index=False)

    base = out.loc[0, "rho"]
    print()
    if base > 0.15:
        print("Pipeline works on this dataset: the unstressed trait predicts fine.")
        print("The ratio's near-zero score is a property of the trait, not a bug.")
    else:
        print("The unstressed trait also fails. Paste this output to Claude --")
        print("something may be wrong with how this study's data is handled.")
