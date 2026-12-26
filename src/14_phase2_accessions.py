"""Pick the ~16 accessions to grow on perchlorate in Phase 2.

The experiment has to answer two questions at once, so the selection is a
2 x 2 design on existing data:

                        predicted tolerant | predicted sensitive
    salt-tolerant                 4        |        4
    salt-sensitive                4        |        4

  - Spread along SALT TOLERANCE tests the real question: does tolerance to one
    stress predict tolerance to perchlorate, at the whole-plant level?
  - Spread along the MODEL'S PREDICTED RANKING tests the falsification
    prediction: the ranking is expected to fail, and crossing it with salt
    tolerance means a model effect cannot be confused with a salt effect.

The ranking comes from the two models that passed the gate (molybdate and
iron_def). It is NOT a supported prediction of perchlorate tolerance -- cross-
trait transfer was not detected. It is generated here only so that Phase 2 can
test it and, most likely, refute it.

Run:  python src/14_phase2_accessions.py
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, spearmanr
from xgboost import XGBRegressor

GATED = ["molybdate", "iron_def"]     # passed the within-trait gate
PER_CELL = 4                          # accessions per quadrant -> 16 total
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", max_bin=16,
              n_jobs=-1, random_state=0)

os.makedirs("results", exist_ok=True)


def rint(y):
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def accession_names():
    """Ecotype ID -> accession name, from the raw AraPheno downloads."""
    out = {}
    for f in glob.glob("data/raw_pheno_*.csv"):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        idc = next((c for c in d.columns if "accession" in c.lower() and "id" in c.lower()), None)
        nmc = next((c for c in d.columns if "accession" in c.lower() and "name" in c.lower()), None)
        if idc and nmc:
            for i, n in zip(d[idc], d[nmc]):
                try:
                    out[str(int(i))] = str(n)
                except (ValueError, TypeError):
                    pass
    return out


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)
    Xn = np.ascontiguousarray(X.values, dtype=np.float32)
    pos = {a: i for i, a in enumerate(X.index)}
    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    fold = pd.read_csv("results/folds.csv", index_col=0)["fold"]
    fold.index = fold.index.astype(str)

    # ---- predicted ranking from the gated models -------------------------
    preds = {}
    for stress in GATED:
        d = tidy[tidy["stress"] == stress]
        y = d.set_index("accession_id")["value"]
        y.index = y.index.astype(str)
        y = rint(y.loc[y.index.intersection(X.index)])
        p = pd.Series(np.nan, index=X.index)
        # out-of-fold for trained accessions, full model for everyone else
        for k in fold.unique():
            tr = y.index[fold.loc[y.index] != k]
            te = X.index[fold == k]
            m = XGBRegressor(**PARAMS).fit(Xn[[pos[a] for a in tr]], y.loc[tr].values)
            p.loc[te] = m.predict(Xn[[pos[a] for a in te]])
        preds[stress] = p.rank(pct=True)
        print(f"{stress}: predicted all {p.notna().sum()} accessions")

    P = pd.DataFrame(preds)
    consensus = P.mean(axis=1)
    agree = spearmanr(P[GATED[0]], P[GATED[1]])[0]
    print(f"\nThe two models' rankings agree at rho = {agree:+.3f} "
          f"(low agreement is expected, given no transfer was detected)")

    # ---- join with measured salt tolerance -------------------------------
    salt = tidy[tidy["stress"] == "salt"].set_index("accession_id")["value"]
    salt.index = salt.index.astype(str)
    salt = salt.loc[salt.index.intersection(X.index)]

    df = pd.DataFrame({"salt_tolerance": salt,
                       "salt_pct": salt.rank(pct=True),
                       "predicted_pct": consensus.loc[salt.index]}).dropna()
    print(f"Accessions with both salt data and a prediction: {len(df)}")

    # ---- 2 x 2 selection --------------------------------------------------
    df["salt_group"] = np.where(df["salt_pct"] >= 0.5, "salt_tolerant", "salt_sensitive")
    df["pred_group"] = np.where(df["predicted_pct"] >= 0.5, "pred_tolerant", "pred_sensitive")

    picks = []
    for sg in ["salt_tolerant", "salt_sensitive"]:
        for pg in ["pred_tolerant", "pred_sensitive"]:
            cell = df[(df["salt_group"] == sg) & (df["pred_group"] == pg)].copy()
            # most extreme corner of this quadrant: furthest from the centre
            cell["extremity"] = ((cell["salt_pct"] - 0.5).abs()
                                 + (cell["predicted_pct"] - 0.5).abs())
            chosen = cell.nlargest(PER_CELL, "extremity")
            chosen["cell"] = f"{sg} / {pg}"
            picks.append(chosen)
    sel = pd.concat(picks)

    names = accession_names()
    sel.insert(0, "accession_name", [names.get(i, "?") for i in sel.index])
    sel.index.name = "ecotype_id"
    sel = sel.reset_index()
    sel = sel[["ecotype_id", "accession_name", "cell", "salt_tolerance",
               "salt_pct", "predicted_pct"]].round(3)
    sel.to_csv("results/phase2_accessions.csv", index=False)
    consensus.rename("predicted_pct").to_csv("results/perchlorate_ranking.csv")

    print(f"\nSelected {len(sel)} accessions:\n")
    print(sel.to_string(index=False))
    missing = (sel["accession_name"] == "?").sum()
    if missing:
        print(f"\n{missing} accessions have no name in your raw AraPheno files. "
              f"Look them up on the 1001 Genomes accessions page before ordering.")
    print("\nSaved results/phase2_accessions.csv and results/perchlorate_ranking.csv")
    print("\nCheck each line is in stock at ABRC before ordering; not every "
          "accession in these panels is available.")
