"""Step 6: match phenotypes to genotypes and run a first model per stress.
python src/04_benchmark.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

os.makedirs("results", exist_ok=True)
X = pd.read_pickle("data/X.pkl")
X.index = X.index.astype(str)
tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})

PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", random_state=0)
rows = []
for stress, d in tidy.groupby("stress"):
    y = d.set_index("accession_id")["value"]
    ids = y.index.intersection(X.index)
    rhos = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(ids):
        m = XGBRegressor(**PARAMS).fit(X.loc[ids[tr]], y.loc[ids[tr]])
        rhos.append(spearmanr(m.predict(X.loc[ids[te]]), y.loc[ids[te]])[0])
    rows.append(dict(stress=stress, phenotyped=len(y), matched=len(ids),
                     dropped=len(y) - len(ids), rho_mean=round(np.mean(rhos), 3),
                     rho_sd=round(np.std(rhos), 3)))
    print(rows[-1])

res = pd.DataFrame(rows)
res.to_csv("results/benchmark_random_cv.csv", index=False)
print(f"\nGenotypes: {X.shape[0]} accessions x {X.shape[1]} SNPs")
print(res.to_string(index=False))
