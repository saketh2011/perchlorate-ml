"""Analysis A: does the molybdate model rediscover the known molybdenum gene?

Leaf molybdenum content in Arabidopsis is largely controlled by natural
variation in MOT1 (AT2G25680), a molybdate transporter on chromosome 2
(TAIR10: 10,933,005-10,934,604).  Baxter et al. 2008, PLoS Genetics 4:e1000004.

If the SNPs the model leans on cluster around that gene, the model found real
biology, independently, without being told the answer. That is the strongest
possible validation of the pipeline.

Iron deficiency is run as a specificity control: MOT1 should NOT stand out
there.

Run:  python src/12_mot1_check.py
"""
import os
import re
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor
from scipy.stats import rankdata, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENE = dict(name="MOT1 (AT2G25680)", chrom=2, start=10_933_005, end=10_934_604)
WINDOW = 25_000          # how far either side of the gene counts as "near"
TOP_N = 100              # how many SNPs count as the model's favourites
N_DRAWS = 10_000         # random SNP sets for the significance test
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.2, tree_method="hist", max_bin=16,
              n_jobs=-1, random_state=0)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def rint(y):
    return pd.Series(norm.ppf((rankdata(y) - 0.5) / len(y)), index=y.index)


def parse_cols(cols):
    ch, po = [], []
    for c in cols:
        m = re.match(r"chr(\w+)_(\d+)", str(c))
        ch.append(m.group(1) if m else "?")
        po.append(int(m.group(2)) if m else -1)
    return np.array(ch), np.array(po)


def analyse(stress, y, X, chrom, pos, rng):
    m = XGBRegressor(**PARAMS).fit(X.values, y.values)
    sv = shap.TreeExplainer(m).shap_values(X.values)
    imp = np.abs(sv).mean(axis=0)

    lo, hi = GENE["start"] - WINDOW, GENE["end"] + WINDOW
    in_win = (chrom == str(GENE["chrom"])) & (pos >= lo) & (pos <= hi)
    order = np.argsort(-imp)
    top = order[:TOP_N]

    hits = int(in_win[top].sum())
    n_win = int(in_win.sum())
    expected = TOP_N * n_win / len(imp)
    draws = rng.choice(len(imp), size=(N_DRAWS, TOP_N), replace=True)
    null_hits = in_win[draws].sum(axis=1)
    p = (1 + (null_hits >= hits).sum()) / (N_DRAWS + 1)

    best_rank = int(np.where(in_win[order])[0][0]) + 1 if n_win and in_win.any() else None
    nearest = int(np.min(np.abs(pos[top][chrom[top] == str(GENE["chrom"])]
                                - GENE["start"]))) if (chrom[top] == str(GENE["chrom"])).any() else None

    print(f"\n{stress}  (n = {len(y)})")
    print(f"  SNPs within {WINDOW // 1000} kb of {GENE['name']}: {n_win} of {len(imp)}")
    print(f"  Of the top {TOP_N} SNPs by SHAP, {hits} fall in that window "
          f"(expected by chance {expected:.2f})")
    print(f"  p = {p:.4f}")
    if best_rank:
        print(f"  Best-ranked SNP near the gene is #{best_rank} of {len(imp)}")
    if nearest is not None:
        print(f"  Closest top-{TOP_N} SNP on chr{GENE['chrom']} is {nearest/1000:.0f} kb from the gene")
    return dict(stress=stress, n=len(y), snps_in_window=n_win, top_n=TOP_N,
                hits=hits, expected=round(expected, 3), p_value=round(float(p), 4),
                best_rank_near_gene=best_rank), imp


if __name__ == "__main__":
    X = pd.read_pickle("data/X.pkl")
    X.index = X.index.astype(str)
    chrom, pos = parse_cols(X.columns)
    print(f"Genotypes: {X.shape[0]} accessions x {X.shape[1]} SNPs")
    print(f"Chromosomes found: {sorted(set(chrom))}")

    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    rng = np.random.default_rng(0)
    rows, imps = [], {}
    for stress in ["molybdate", "iron_def"]:
        d = tidy[tidy["stress"] == stress]
        y = d.set_index("accession_id")["value"]
        y.index = y.index.astype(str)
        y = rint(y.loc[y.index.intersection(X.index)])
        r, imp = analyse(stress, y, X.loc[y.index], chrom, pos, rng)
        rows.append(r)
        imps[stress] = imp

    res = pd.DataFrame(rows)
    res.to_csv("results/mot1_check.csv", index=False)
    pd.DataFrame(imps, index=X.columns).to_csv("results/shap_importance.csv")
    print("\n" + res.to_string(index=False))

    # ---- genome-wide SHAP plot, MOT1 marked ----
    offs, cum, order_ch = {}, 0, sorted(set(chrom))
    for c in order_ch:
        offs[c] = cum
        cum += pos[chrom == c].max() + 2_000_000
    xs = np.array([offs[c] + p for c, p in zip(chrom, pos)])

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, stress in zip(axes, ["molybdate", "iron_def"]):
        imp = imps[stress]
        for i, c in enumerate(order_ch):
            m = chrom == c
            ax.scatter(xs[m], imp[m], s=3, alpha=0.5,
                       color="#3b7a57" if i % 2 == 0 else "#9bbfa9", linewidths=0)
        gx = offs.get(str(GENE["chrom"]), 0) + GENE["start"]
        ax.axvline(gx, color="#b5473f", linewidth=1.4, linestyle="--")
        ax.text(gx, ax.get_ylim()[1] * 0.92, "  MOT1", color="#b5473f", fontsize=9)
        ax.set_ylabel("mean |SHAP|")
        ax.set_title(f"{stress}", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xticks([offs[c] + pos[chrom == c].max() / 2 for c in order_ch])
    axes[1].set_xticklabels([f"chr{c}" for c in order_ch])
    plt.tight_layout()
    plt.savefig("figures/shap_genome.png", dpi=200)
    print("\nSaved results/mot1_check.csv, results/shap_importance.csv, "
          "figures/shap_genome.png")
