"""Analysis B: do the model's SNPs cluster near anion transporter genes?

Perchlorate (ClO4-) is an anion. Plants have no dedicated perchlorate
transporter, so it is thought to enter through carriers meant for other
anions -- nitrate, sulfate and chloride. If the genetic variation your models
detect sits in those families, it is variation in the machinery that would
also handle perchlorate.

Reuses the SHAP importances already computed by 12_mot1_check.py.

MOT1 itself belongs to the sulfate transporter family, so for molybdate the
family test would be partly circular. Every family is therefore scored twice:
once as-is, and once with the MOT1 region removed.

Usage:
    python src/13_anion_genes.py data/Arabidopsis_thaliana.TAIR10.62.gff3.gz
"""
import gzip
import os
import re
import sys
import numpy as np
import pandas as pd

WINDOW = 10_000
TOP_N = 100
N_DRAWS = 10_000
MOT1 = dict(chrom="2", start=10_933_005, end=10_934_604)

FAMILIES = {
    "nitrate transport":  r"nitrate transporter|nitrate/peptide|\bNRT\d|\bNPF\d",
    "sulfate transport":  r"sulfate transporter|\bSULTR",
    "chloride transport": r"chloride channel|\bCLC-|\bCLCa|slow anion channel|\bSLAC1|\bSLAH\d",
    "other anion":        r"\bALMT\d|malate transporter|anion channel|anion transporter",
}

gff = sys.argv[1] if len(sys.argv) > 1 else None
if not gff or not os.path.exists(gff):
    raise SystemExit(__doc__ + "\nGFF file not found. Pass its path as an argument.")

# ---- read gene coordinates and descriptions --------------------------------
print(f"Reading {gff} ...")
opener = gzip.open if gff.endswith(".gz") else open
genes = []
with opener(gff, "rt", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9 or f[2] != "gene":
            continue
        attr = f[8]
        gid = re.search(r"(?:^|;)(?:ID=gene:|ID=|gene_id=)([^;]+)", attr)
        name = re.search(r"(?:^|;)Name=([^;]+)", attr)
        desc = re.search(r"(?:^|;)description=([^;]+)", attr)
        genes.append((f[0], int(f[3]), int(f[4]),
                      gid.group(1) if gid else "",
                      name.group(1) if name else "",
                      desc.group(1) if desc else ""))
G = pd.DataFrame(genes, columns=["chr", "start", "end", "id", "name", "desc"])
G["chr"] = G["chr"].astype(str).str.replace("^Chr", "", regex=True, case=False)
G = G[G["chr"].isin(list("12345"))]
print(f"Genes on chromosomes 1-5: {len(G):,}")

hay = (G["name"].fillna("") + " " + G["desc"].fillna("")).str.replace("%20", " ")
if hay.str.strip().eq("").all():
    print("\nWARNING: this GFF carries no gene names or descriptions, so families "
          "cannot be identified. Use the Ensembl Plants GFF3, which includes them.")

# ---- SHAP importances ------------------------------------------------------
imp = pd.read_csv("results/shap_importance.csv", index_col=0)
chrom = np.array([re.match(r"chr(\w+)_", c).group(1) for c in imp.index])
pos = np.array([int(re.match(r"chr\w+_(\d+)", c).group(1)) for c in imp.index])
print(f"SNPs: {len(imp):,}   stresses: {list(imp.columns)}")


def mask_for(sub, exclude_mot1=False):
    """Which SNPs sit within WINDOW of any gene in `sub`."""
    m = np.zeros(len(imp), dtype=bool)
    for c, s, e in zip(sub["chr"], sub["start"], sub["end"]):
        m |= (chrom == c) & (pos >= s - WINDOW) & (pos <= e + WINDOW)
    if exclude_mot1:
        near = ((chrom == MOT1["chrom"]) &
                (pos >= MOT1["start"] - 25_000) & (pos <= MOT1["end"] + 25_000))
        m &= ~near
    return m


def test(label, m, stress, rng):
    if m.sum() == 0:
        return None
    order = np.argsort(-imp[stress].values)
    top = order[:TOP_N]
    hits = int(m[top].sum())
    expected = TOP_N * m.sum() / len(imp)
    draws = rng.choice(len(imp), size=(N_DRAWS, TOP_N), replace=True)
    p = (1 + (m[draws].sum(axis=1) >= hits).sum()) / (N_DRAWS + 1)
    return dict(gene_set=label, stress=stress, genes=None, snps_near=int(m.sum()),
                hits=hits, expected=round(float(expected), 2),
                fold=round(hits / expected, 1) if expected > 0 else np.nan,
                p_value=round(float(p), 4))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []

    # positive control: MOT1 alone, should reproduce analysis A
    mot1_mask = ((chrom == MOT1["chrom"]) &
                 (pos >= MOT1["start"] - 25_000) & (pos <= MOT1["end"] + 25_000))
    for stress in imp.columns:
        r = test("MOT1 only (control)", mot1_mask, stress, rng)
        if r:
            r["genes"] = 1
            rows.append(r)

    all_mask = np.zeros(len(imp), dtype=bool)
    for fam, pattern in FAMILIES.items():
        sub = G[hay.str.contains(pattern, case=False, regex=True, na=False)]
        print(f"\n{fam}: {len(sub)} genes")
        if len(sub):
            print("  e.g. " + ", ".join(sub["name"].head(6).astype(str)))
        if not len(sub):
            continue
        m = mask_for(sub)
        all_mask |= m
        for stress in imp.columns:
            for excl in (False, True):
                mm = mask_for(sub, exclude_mot1=excl)
                r = test(fam + (" (MOT1 region removed)" if excl else ""),
                         mm, stress, rng)
                if r:
                    r["genes"] = len(sub)
                    rows.append(r)

    for stress in imp.columns:
        for excl in (False, True):
            mm = all_mask.copy()
            if excl:
                mm &= ~mot1_mask
            r = test("all anion transport" + (" (MOT1 region removed)" if excl else ""),
                     mm, stress, rng)
            if r:
                r["genes"] = int(sum(
                    len(G[hay.str.contains(p_, case=False, regex=True, na=False)])
                    for p_ in FAMILIES.values()))
                rows.append(r)

    res = pd.DataFrame(rows)
    res.to_csv("results/anion_gene_enrichment.csv", index=False)
    print("\n" + res.to_string(index=False))
    print("\nSaved results/anion_gene_enrichment.csv")
    print("\nRead 'fold' as observed hits divided by hits expected from chance.")
    print("The MOT1-removed rows are the ones that say something beyond analysis A.")
