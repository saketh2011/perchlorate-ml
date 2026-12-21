"""Step 5: turn the huge 1001 Genomes SNP matrix into a small table.
python src/03_make_genotypes.py path/to/imputed_snps_binary.hdf5
"""
import sys
import numpy as np
import pandas as pd
import h5py

STEP = 100        # keep every 100th SNP
MAF = 0.05        # drop SNPs where the rarer version is in <5% of accessions
BLOCK = 500_000

path = sys.argv[1] if len(sys.argv) > 1 else "data/1001_SNP_MATRIX/imputed_snps_binary.hdf5"
f = h5py.File(path, "r")
print("Inside the file:")
for k in f:
    print("  ", k, f[k].shape, f[k].dtype)

snps = f["snps"]
acc = [a.decode() if isinstance(a, bytes) else str(a) for a in f["accessions"][:]]
n_snps = snps.shape[0]
if snps.shape[1] != len(acc):
    raise SystemExit("Unexpected layout: paste the lines above to Claude.")

pos = f["positions"][:]
chrom = np.zeros(n_snps, dtype=int)
regions = f["positions"].attrs.get("chr_regions")
if regions is not None:
    for i, (a, b) in enumerate(regions):
        chrom[a:b] = i + 1

rows = []
for start in range(0, n_snps, BLOCK):
    rows.append(snps[start:min(start + BLOCK, n_snps):STEP])
    print(f"  read {min(start + BLOCK, n_snps):,} / {n_snps:,}", end="\r")
G = np.vstack(rows)
keep = np.concatenate([np.arange(s, min(s + BLOCK, n_snps), STEP) for s in range(0, n_snps, BLOCK)])

freq = G.mean(axis=1)
ok = (freq > MAF) & (freq < 1 - MAF)
G, keep = G[ok], keep[ok]
names = [f"chr{chrom[i]}_{pos[i]}" for i in keep]

X = pd.DataFrame(G.T.astype(np.int8), index=pd.Index(acc, name="accession_id"), columns=names)
X.to_pickle("data/X.pkl")
pd.DataFrame({"snp": names, "chr": chrom[keep], "pos": pos[keep]}).to_csv("data/snp_info.csv", index=False)

msg = (f"\nSNPs in file: {n_snps:,}\nAfter keeping every {STEP}th: {len(ok):,}\n"
       f"After MAF > {MAF}: {X.shape[1]:,}\nAccessions: {X.shape[0]:,}\n")
print(msg)
open("data/genotype_counts.txt", "w").write(msg)
