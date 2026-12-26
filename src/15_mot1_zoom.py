"""Figure: SHAP importance across the MOT1 region of chromosome 2.

Shows the cluster of high-importance SNPs directly, instead of relying on an
arbitrary 25 kb window. Iron deficiency is plotted below as a negative control,
and a gene track runs along the bottom.

Run:  python src/15_mot1_zoom.py
"""
import glob
import gzip
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

GENE = dict(name="MOT1", chrom="2", start=10_933_005, end=10_934_604)
LO, HI = 10_850_000, 11_050_000
LABEL_TOP = 4
plt.rcParams.update({"font.size": 11})

os.makedirs("figures", exist_ok=True)
imp = pd.read_csv("results/shap_importance.csv", index_col=0)
chrom = np.array([re.match(r"chr(\w+)_", c).group(1) for c in imp.index])
pos = np.array([int(re.match(r"chr\w+_(\d+)", c).group(1)) for c in imp.index])
sel = (chrom == GENE["chrom"]) & (pos >= LO) & (pos <= HI)
p = pos[sel]
print(f"{sel.sum()} SNPs in chr{GENE['chrom']}:{LO:,}-{HI:,}")


def dist(x):
    if GENE["start"] <= x <= GENE["end"]:
        return 0
    return min(abs(x - GENE["start"]), abs(x - GENE["end"]))


# ---- genes in the window -------------------------------------------------
genes = []
gff = next(iter(sorted(glob.glob("data/*.gff3.gz")) + sorted(glob.glob("data/*.gff3"))), None)
if gff:
    opener = gzip.open if gff.endswith(".gz") else open
    with opener(gff, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            if re.sub(r"^Chr", "", f[0], flags=re.I) != GENE["chrom"]:
                continue
            s, e = int(f[3]), int(f[4])
            if e < LO or s > HI:
                continue
            nm = re.search(r"Name=([^;]+)", f[8])
            genes.append((s, e, (nm.group(1) if nm else "").replace("%3B", ";")))
    print(f"{len(genes)} genes in the window")

traits = [c for c in ["molybdate", "iron_def"] if c in imp.columns]
fig = plt.figure(figsize=(9.5, 6.4))
gs = GridSpec(len(traits) + 1, 1, height_ratios=[4] * len(traits) + [1.5],
              hspace=0.32, figure=fig)
axes = [fig.add_subplot(gs[i]) for i in range(len(traits))]
gax = fig.add_subplot(gs[len(traits)], sharex=axes[0])

for k, (ax, trait) in enumerate(zip(axes, traits)):
    v = imp[trait].values[sel]
    ax.axvspan(GENE["start"] - 500, GENE["end"] + 500, color="#b5473f",
               alpha=0.3, zorder=0, linewidth=0)
    ax.vlines(p, 0, v, color="#9bbfa9", linewidth=0.9, zorder=1)
    ax.scatter(p, v, s=18, color="#3b7a57", zorder=2, linewidths=0)
    ax.set_ylim(0, v.max() * 1.42)
    ax.set_ylabel("mean |SHAP|")
    ax.spines[["top", "right"]].set_visible(False)

    if trait == "molybdate":
        ax.set_title("Molybdenum accumulation", loc="left", fontsize=12, pad=14)
        # label the biggest, nudging left/right so labels do not overlap
        order = sorted(np.argsort(-v)[:LABEL_TOP], key=lambda i: p[i])
        prev, level = None, 0
        for i in order:
            rank = int((imp[trait].values > v[i]).sum()) + 1
            if prev is not None and (p[i] - prev) < (HI - LO) * 0.10:
                level = 1 - level          # stagger vertically when crowded
            else:
                level = 0
            prev = p[i]
            ax.annotate(f"#{rank}  ·  {dist(p[i])/1000:.0f} kb",
                        (p[i], v[i]), textcoords="offset points",
                        xytext=(0, 9 + level * 15), ha="center",
                        fontsize=8.5, color="#333333")
        ax.annotate(GENE["name"], (GENE["start"], ax.get_ylim()[1]),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=11, color="#b5473f", fontweight="bold")
    else:
        ax.set_title("Iron-deficiency tolerance  (negative control)",
                     loc="left", fontsize=12, pad=14)
        best = int(np.argmax(v))
        rank = int((imp[trait].values > v[best]).sum()) + 1
        ax.annotate(f"best SNP here ranks #{rank:,} genome-wide",
                    (0.985, 0.88), xycoords="axes fraction", ha="right",
                    fontsize=9, color="#666666")
    ax.tick_params(labelbottom=False)

# ---- gene track ----------------------------------------------------------
# All genes are drawn, but only MOT1 and the genes hosting the top SNPs are
# labelled -- otherwise the ~50 genes in this window are unreadable.
top_snps = []
if "molybdate" in imp.columns:
    vmol = imp["molybdate"].values[sel]
    top_snps = [p[i] for i in np.argsort(-vmol)[:LABEL_TOP]]

def of_interest(s_, e_, nm):
    if nm == GENE["name"]:
        return True
    return any(s_ <= q <= e_ for q in top_snps)

genes = sorted(genes)
rows, ends = [], []
for s_, e_, nm in genes:
    pad = (HI - LO) * 0.002
    r = next((j for j, last in enumerate(ends) if s_ > last + pad), len(ends))
    if r == len(ends):
        ends.append(e_)
    else:
        ends[r] = e_
    rows.append(r)
nrows = max(rows) + 1 if rows else 1

lab_prev, lab_level = None, 0
for (s_, e_, nm), r in zip(genes, rows):
    y = -r
    hot = of_interest(s_, e_, nm)
    gax.plot([max(s_, LO), min(e_, HI)], [y, y],
             color="#b5473f" if nm == GENE["name"] else
                   ("#2f6b4f" if hot else "#bbbbbb"),
             linewidth=6 if hot else 3.5, solid_capstyle="butt",
             zorder=3 if hot else 2)
    if hot and nm:
        mid = (max(s_, LO) + min(e_, HI)) / 2
        if lab_prev is not None and (mid - lab_prev) < (HI - LO) * 0.085:
            lab_level = 1 - lab_level
        else:
            lab_level = 0
        lab_prev = mid
        gax.annotate(nm, (mid, y), textcoords="offset points",
                     xytext=(0, 7 + lab_level * 12), ha="center", fontsize=8.5,
                     color="#b5473f" if nm == GENE["name"] else "#2f6b4f",
                     fontweight="bold", zorder=4)

gax.set_ylim(-nrows - 0.6, 1.9)
gax.set_yticks([])
gax.spines[["top", "right", "left"]].set_visible(False)
gax.set_xlim(LO, HI)
ticks = np.arange(LO, HI + 1, 25_000)
gax.set_xticks(ticks)
gax.set_xticklabels([f"{t/1e6:.3f}" for t in ticks], fontsize=9)
gax.set_xlabel(f"position on chromosome {GENE['chrom']} (Mb)")
gax.annotate(f"all {len(genes)} genes in view; only MOT1 and genes hosting a "
             f"top-{LABEL_TOP} SNP are named",
             (0.0, 1.06), xycoords="axes fraction", ha="left", va="bottom",
             fontsize=8, color="#888888")

fig.suptitle("Model importance clusters in the region containing MOT1",
             x=0.5, y=0.985, fontsize=13)
plt.savefig("figures/mot1_zoom.png", dpi=220, bbox_inches="tight")
print("Saved figures/mot1_zoom.png")
