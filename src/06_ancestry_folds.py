"""Step 8: find ancestry groups from the genotypes and build grouped folds.

Why: Arabidopsis accessions from the same region share both DNA and traits for
boring reasons. With random folds, a model can score well by recognising a
relative in the training set rather than learning anything about the trait.
Grouping whole ancestry clusters into the same fold removes that shortcut.

Groups are derived from the genotype data itself with PCA + k-means, so no
extra download is needed.

Outputs:
  results/pca_coords.csv   accession PCA coordinates + group label
  results/folds.csv        the fold assignment every later script reuses
  figures/pca_ancestry.png the PCA figure for your board

Run:  python src/06_ancestry_folds.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_GROUPS = 9      # the 1001 Genomes paper describes ~9 admixture groups
N_FOLDS = 3       # see LOG: 5 folds left test folds with as few as 3 accessions
SEED = 0

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

X = pd.read_pickle("data/X.pkl")
X.index = X.index.astype(str)
print(f"Genotypes: {X.shape[0]} accessions x {X.shape[1]} SNPs")

# ---- PCA ------------------------------------------------------------------
Xc = X.values.astype(np.float32)
Xc -= Xc.mean(axis=0)
pca = PCA(n_components=10, random_state=SEED)
pcs = pca.fit_transform(Xc)
var = pca.explained_variance_ratio_ * 100
print("Variance explained: " + ", ".join(f"PC{i+1} {v:.1f}%" for i, v in enumerate(var[:5])))

# ---- groups ---------------------------------------------------------------
groups = KMeans(n_clusters=N_GROUPS, n_init=10, random_state=SEED).fit_predict(pcs[:, :5])
counts = pd.Series(groups).value_counts().sort_index()
print("\nGroup sizes:")
print(counts.to_string())

coords = pd.DataFrame(pcs[:, :5], index=X.index,
                      columns=[f"PC{i+1}" for i in range(5)])
coords["group"] = groups
coords.to_csv("results/pca_coords.csv")

# ---- folds ----------------------------------------------------------------
# Whole ancestry groups stay together, but groups are assigned to folds so that
# the PHENOTYPED accessions are spread evenly -- otherwise a fold can end up
# with too few measured accessions to give a meaningful correlation.
g = pd.Series(groups, index=X.index)
load = np.zeros((N_FOLDS, 1))
weights = pd.DataFrame(1.0, index=range(N_GROUPS), columns=["all"])

if os.path.exists("data/tidy.csv"):
    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    cols = {}
    for stress, d in tidy.groupby("stress"):
        ids = pd.Index(d["accession_id"].astype(str)).intersection(X.index)
        c = g.loc[ids].value_counts().reindex(range(N_GROUPS), fill_value=0)
        cols[stress] = c / max(c.sum(), 1)       # each stress weighted equally
    weights = pd.DataFrame(cols)
    print("\nPhenotyped accessions per ancestry group:")
    print(pd.DataFrame({s: (g.loc[pd.Index(d["accession_id"].astype(str))
                            .intersection(X.index)].value_counts()
                            .reindex(range(N_GROUPS), fill_value=0))
                        for s, d in tidy.groupby("stress")}).to_string())
else:
    weights = pd.DataFrame({"all": g.value_counts().reindex(range(N_GROUPS), fill_value=0)})
    weights = weights / weights.sum()

load = np.zeros((N_FOLDS, weights.shape[1]))
assign = {}
for grp in weights.sum(axis=1).sort_values(ascending=False).index:
    k = int(np.argmin(load.sum(axis=1) + load.max(axis=0).sum() * 0))
    k = int(np.argmin([(load[i] + weights.loc[grp].values).max() for i in range(N_FOLDS)]))
    assign[grp] = k
    load[k] += weights.loc[grp].values

fold = g.map(assign).rename("fold")
fold.to_csv("results/folds.csv")
print("\nGroup -> fold:", {int(k): v for k, v in sorted(assign.items())})

print("\nFold sizes:")
print(fold.value_counts().sort_index().to_string())
print("\nWhich ancestry groups land in which fold:")
print(pd.crosstab(fold, groups).to_string())

# ---- figure ---------------------------------------------------------------
plt.figure(figsize=(6, 5))
cmap = plt.get_cmap("tab10")
for gi in range(N_GROUPS):
    m = groups == gi
    plt.scatter(pcs[m, 0], pcs[m, 1], s=12, color=cmap(gi % 10),
                label=f"group {gi} (n={m.sum()})", alpha=0.75, linewidths=0)
plt.xlabel(f"PC1 ({var[0]:.1f}% of variance)")
plt.ylabel(f"PC2 ({var[1]:.1f}% of variance)")
plt.title(f"Population structure of {X.shape[0]:,} Arabidopsis accessions")
plt.legend(fontsize=7, markerscale=1.5, frameon=False)
plt.tight_layout()
plt.savefig("figures/pca_ancestry.png", dpi=200)
plt.close()
print("\nSaved results/folds.csv, results/pca_coords.csv, figures/pca_ancestry.png")
