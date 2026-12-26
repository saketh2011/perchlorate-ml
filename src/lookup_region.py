"""What genes sit near a position in the genome?

    python src/lookup_region.py 5 18605421
    python src/lookup_region.py 2 10933005 --window 20000
    python src/lookup_region.py 5 18605421 --gff data/Arabidopsis_thaliana.TAIR10.63.gff3.gz
"""
import argparse
import glob
import gzip
import re

ap = argparse.ArgumentParser()
ap.add_argument("chrom")
ap.add_argument("pos", type=int)
ap.add_argument("--window", type=int, default=50_000)
ap.add_argument("--gff", default=None)
a = ap.parse_args()

gff = a.gff or next(iter(sorted(glob.glob("data/*.gff3.gz")) +
                         sorted(glob.glob("data/*.gff3")) +
                         sorted(glob.glob("data/*.gff"))), None)
if not gff:
    raise SystemExit("No GFF found in data/. Pass one with --gff.")

opener = gzip.open if gff.endswith(".gz") else open
lo, hi = a.pos - a.window, a.pos + a.window
hits = []
with opener(gff, "rt", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) < 9 or f[2] != "gene":
            continue
        c = re.sub(r"^Chr", "", f[0], flags=re.I)
        if c != str(a.chrom):
            continue
        s, e = int(f[3]), int(f[4])
        if e < lo or s > hi:
            continue
        gid = re.search(r"ID=(?:gene:)?([^;]+)", f[8])
        nm = re.search(r"Name=([^;]+)", f[8])
        de = re.search(r"description=([^;\n]+)", f[8])
        dist = 0 if s <= a.pos <= e else min(abs(a.pos - s), abs(a.pos - e))
        hits.append((dist, gid.group(1) if gid else "?",
                     (nm.group(1) if nm else "").replace("%3B", ";").replace("%20", " "),
                     s, e, (de.group(1) if de else "").replace("%20", " ")[:90]))

print(f"{gff}\nGenes within {a.window//1000} kb of chr{a.chrom}:{a.pos:,}\n")
if not hits:
    print("  none found")
for d, gid, nm, s, e, de in sorted(hits):
    tag = "INSIDE GENE" if d == 0 else f"{d/1000:7.1f} kb"
    print(f"  {tag}  {gid:<12} {nm:<14} {s:,}-{e:,}\n                 {de}")
