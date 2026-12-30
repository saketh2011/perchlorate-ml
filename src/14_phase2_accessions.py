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

Within each cell, accessions are chosen for GENETIC DIVERSITY rather than
pure extremity. You can only observe variation that is present in the
accessions you picked: if all 16 happened to carry the same alleles at
whatever gene matters for perchlorate, the screen would find nothing and you
could not tell that apart from "perchlorate tolerance does not vary".

Diversity is measured genome-wide (mean pairwise difference across all SNPs),
which assumes nothing about mechanism. Coverage of anion transporter genes is
reported as a secondary check but is not optimised for, because nobody has
shown perchlorate actually moves through them.

The ranking comes from the two models that passed the gate (molybdate and
iron_def). It is NOT a supported prediction of perchlorate tolerance -- cross-
trait transfer was not detected. It is generated here only so that Phase 2 can
test it and, most likely, refute it.

Run:  python src/14_phase2_accessions.py
"""
import glob
import gzip
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, spearmanr
from xgboost import XGBRegressor

GATED = ["molybdate", "iron_def"]     # passed the within-trait gate
PER_CELL = 4                          # accessions per quadrant -> 16 total
POOL_PER_CELL = 12                    # most extreme candidates to choose from
ANION_FAMILIES = (r"nitrate transporter|nitrate/peptide|\bNRT\d|\bNPF\d|"
                  r"sulfate transporter|\bSULTR|chloride channel|\bCLC-|"
                  r"\bCLCa|slow anion channel|\bSLAC1|\bSLAH\d|\bALMT\d|"
                  r"malate transporter|anion channel|anion transporter")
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


def mean_pairwise(ids, G, pos_of):
    """Average fraction of SNPs at which two accessions differ."""
    rows = G[[pos_of[a] for a in ids]].astype(np.int16)
    n = len(rows)
    if n < 2:
        return 0.0
    tot = 0.0
    for i in range(n):
        tot += np.abs(rows[i + 1:] - rows[i]).mean(axis=1).sum()
    return float(tot / (n * (n - 1) / 2))


def pick_diverse(pool, k, G, pos_of):
    """Greedy: keep the most extreme, then add whoever is least like the rest."""
    chosen = [pool[0]]
    while len(chosen) < k and len(chosen) < len(pool):
        best, best_d = None, -1.0
        for cand in pool:
            if cand in chosen:
                continue
            d = mean_pairwise(chosen + [cand], G, pos_of)
            if d > best_d:
                best, best_d = cand, d
        chosen.append(best)
    return chosen


def anion_snp_mask(columns):
    """Which SNP columns sit within 10 kb of an anion transporter gene."""
    gff = next(iter(sorted(glob.glob("data/*.gff3.gz")) +
                    sorted(glob.glob("data/*.gff3"))), None)
    if not gff:
        return None, 0
    chrom = np.array([re.match(r"chr(\w+)_", c).group(1) for c in columns])
    pos = np.array([int(re.match(r"chr\w+_(\d+)", c).group(1)) for c in columns])
    mask = np.zeros(len(columns), dtype=bool)
    ngenes = 0
    opener = gzip.open if gff.endswith(".gz") else open
    with opener(gff, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            attrs = f[8].replace("%20", " ")
            if not re.search(ANION_FAMILIES, attrs, re.I):
                continue
            ngenes += 1
            c = re.sub(r"^Chr", "", f[0], flags=re.I)
            s_, e_ = int(f[3]) - 10_000, int(f[4]) + 10_000
            mask |= (chrom == c) & (pos >= s_) & (pos <= e_)
    return mask, ngenes


def polymorphic(ids, G, pos_of, mask):
    """How many SNPs in `mask` actually differ within this set of accessions."""
    rows = G[[pos_of[a] for a in ids]][:, mask]
    return int((rows.min(axis=0) != rows.max(axis=0)).sum()), int(mask.sum())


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

    G = np.ascontiguousarray(X.values, dtype=np.int8)
    pos_of = {a: i for i, a in enumerate(X.index)}
    mask, ngenes = anion_snp_mask(X.columns)
    if mask is None:
        print("\nNo GFF in data/ - skipping the anion-transporter check.")
    else:
        print(f"\nAnion transporter genes found: {ngenes}; "
              f"SNPs within 10 kb of one: {int(mask.sum())}")

    picks, extreme_only = [], []
    for sg in ["salt_tolerant", "salt_sensitive"]:
        for pg in ["pred_tolerant", "pred_sensitive"]:
            cell = df[(df["salt_group"] == sg) & (df["pred_group"] == pg)].copy()
            cell["extremity"] = ((cell["salt_pct"] - 0.5).abs()
                                 + (cell["predicted_pct"] - 0.5).abs())
            cell = cell.sort_values("extremity", ascending=False)
            pool = list(cell.index[:POOL_PER_CELL])
            extreme_only += pool[:PER_CELL]
            keep = pick_diverse(pool, PER_CELL, G, pos_of)
            chosen = cell.loc[keep].copy()
            chosen["cell"] = f"{sg} / {pg}"
            picks.append(chosen)
    sel = pd.concat(picks)

    # ---- did choosing for diversity actually change anything? -------------
    print("\nSelection check (extremity alone vs extremity + diversity):")
    rows_cmp = []
    for label, ids in [("extremity only", extreme_only),
                       ("extremity + diversity", list(sel.index))]:
        d = mean_pairwise(ids, G, pos_of)
        groups = None
        if os.path.exists("results/pca_coords.csv"):
            g = pd.read_csv("results/pca_coords.csv", index_col=0)["group"]
            g.index = g.index.astype(str)
            groups = g.loc[[i for i in ids if i in g.index]].nunique()
        poly = polymorphic(ids, G, pos_of, mask)[0] if mask is not None else None
        rows_cmp.append(dict(selection=label,
                             mean_pairwise_difference=round(d, 4),
                             ancestry_groups=groups,
                             anion_SNPs_varying=poly))
    cmp_df = pd.DataFrame(rows_cmp)
    print(cmp_df.to_string(index=False))
    cmp_df.to_csv("results/phase2_selection_check.csv", index=False)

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
