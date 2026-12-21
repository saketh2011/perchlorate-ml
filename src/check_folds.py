"""How many accessions of each stress land in each ancestry-grouped fold?

A fold with very few accessions gives a meaningless correlation, so check this
before running the cross-stress analysis.

Run:  python src/check_folds.py
"""
import pandas as pd

fold = pd.read_csv("results/folds.csv", index_col=0, dtype={0: str})["fold"]
fold.index = fold.index.astype(str)
tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})

folds = sorted(fold.unique())
print(f"{len(folds)} folds\n")
rows = {}
for stress, d in tidy.groupby("stress"):
    ids = pd.Index(d["accession_id"].astype(str)).intersection(fold.index)
    rows[stress] = fold.loc[ids].value_counts().reindex(folds, fill_value=0)

tab = pd.DataFrame(rows).T
tab.columns = [f"fold{c}" for c in tab.columns]
tab["total"] = tab.sum(axis=1)
tab["smallest"] = tab[[c for c in tab.columns if c.startswith("fold")]].min(axis=1)
print(tab.to_string())

bad = tab[tab["smallest"] < 15]
print()
if len(bad) == 0:
    print("All folds have 15+ accessions for every stress. Good to proceed.")
else:
    print("These stresses have a thin fold (<15 accessions):")
    print(bad[["total", "smallest"]].to_string())
    print("\nPaste this to Claude before running the cross-stress analysis.")
