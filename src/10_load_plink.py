"""Build a thinned genotype table from PLINK .bed/.bim/.fam (2,029 accessions).

The .bed file packs 4 genotypes per byte, so the whole matrix would be ~2.8 GB
in memory. This reads only every Nth SNP by seeking straight to it, which keeps
memory small and takes a couple of minutes instead of much longer.

Usage:
    python src/10_load_plink.py data/arabidopsis_2029_Maf001_filter95

Pass the path WITHOUT the extension -- the three files share a stem.

Outputs:
    data/X_2029.pkl          genotype table (accessions x SNPs)
    data/snp_info_2029.csv   chromosome and position of each kept SNP
    data/genotype_counts_2029.txt
"""
import os
import sys
import numpy as np
import pandas as pd

TARGET_SNPS = 100_000     # how many to keep before the frequency filter
MAF = 0.05

stem = sys.argv[1] if len(sys.argv) > 1 else "data/arabidopsis_2029_Maf001_filter95"
stem = stem.rsplit(".", 1)[0] if stem.endswith((".bed", ".bim", ".fam")) else stem

for ext in (".bed", ".bim", ".fam"):
    if not os.path.exists(stem + ext):
        raise SystemExit(f"Missing {stem + ext}\nAll three files must sit together "
                         f"in the same folder with the same name.")

# ---- who is in the file -----------------------------------------------------
fam = pd.read_csv(stem + ".fam", sep=r"\s+", header=None,
                  names=["fid", "iid", "pat", "mat", "sex", "pheno"], dtype=str)
n_samples = len(fam)
print(f"Accessions in .fam: {n_samples}")
print("First few IDs -- fid / iid:")
print(fam[["fid", "iid"]].head(5).to_string(index=False))

# ---- which SNPs -------------------------------------------------------------
print("\nReading .bim (this takes a moment on a 70 MB file) ...")
bim = pd.read_csv(stem + ".bim", sep=r"\s+", header=None,
                  names=["chr", "snp", "cm", "pos", "a1", "a2"],
                  usecols=["chr", "snp", "pos"])
n_snps = len(bim)
step = max(1, n_snps // TARGET_SNPS)
keep = np.arange(0, n_snps, step)
print(f"SNPs in .bim: {n_snps:,}  -> keeping every {step}th = {len(keep):,}")

# ---- read those SNPs out of the packed .bed ---------------------------------
bytes_per_snp = (n_samples + 3) // 4
with open(stem + ".bed", "rb") as fh:
    magic = fh.read(3)
    if magic[:2] != b"\x6c\x1b":
        raise SystemExit("Not a PLINK .bed file.")
    if magic[2] != 1:
        raise SystemExit("This .bed is sample-major; expected SNP-major.")

    # PLINK packs 2 bits per genotype: 00 = hom A1, 01 = missing, 10 = het, 11 = hom A2
    lookup = np.array([0, -1, 1, 2], dtype=np.int8)
    out = np.empty((len(keep), n_samples), dtype=np.int8)
    for i, s in enumerate(keep):
        fh.seek(3 + s * bytes_per_snp)
        raw = np.frombuffer(fh.read(bytes_per_snp), dtype=np.uint8)
        bits = np.empty(bytes_per_snp * 4, dtype=np.int8)
        for k in range(4):
            bits[k::4] = lookup[(raw >> (2 * k)) & 0b11]
        out[i] = bits[:n_samples]
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1:,} / {len(keep):,}", end="\r")

print(f"  {len(keep):,} / {len(keep):,}")

# ---- clean up ---------------------------------------------------------------
G = out.astype(np.float32)
G[G < 0] = np.nan                      # missing
freq = np.nanmean(G, axis=1) / 2.0     # allele frequency (genotypes are 0/1/2)
ok = (freq > MAF) & (freq < 1 - MAF) & ~np.isnan(freq)
G, keep = out[ok], keep[ok]

X = pd.DataFrame(G.T, index=pd.Index(fam["iid"].values, name="accession_id"),
                 columns=[f"chr{c}_{p}" for c, p in
                          zip(bim["chr"].values[keep], bim["pos"].values[keep])])
X.to_pickle("data/X_2029.pkl")
bim.iloc[keep].to_csv("data/snp_info_2029.csv", index=False)

msg = (f"\nAccessions: {X.shape[0]:,}\nSNPs in file: {n_snps:,}\n"
       f"After keeping every {step}th: {len(ok):,}\n"
       f"After MAF > {MAF}: {X.shape[1]:,}\n")
print(msg)
open("data/genotype_counts_2029.txt", "w").write(msg)

# ---- how many phenotyped accessions does this actually gain? ----------------
if os.path.exists("data/tidy.csv"):
    tidy = pd.read_csv("data/tidy.csv", dtype={"accession_id": str})
    old = pd.read_pickle("data/X.pkl") if os.path.exists("data/X.pkl") else None
    rows = []
    for stress, d in tidy.groupby("stress"):
        ids = pd.Index(d["accession_id"].astype(str))
        new_n = len(ids.intersection(X.index.astype(str)))
        old_n = len(ids.intersection(old.index.astype(str))) if old is not None else np.nan
        rows.append(dict(stress=stress, phenotyped=len(ids),
                         matched_1135=old_n, matched_2029=new_n,
                         gained=new_n - old_n if old is not None else np.nan))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nIf matched_2029 is not much bigger than matched_1135, the accession "
          "IDs in .fam use a different naming scheme -- paste the output above.")
