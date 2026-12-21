"""Step 2: list every AraPheno phenotype and flag the stress-related ones.
Run from the project folder:  python src/01_find_stresses.py
"""
import os
import pandas as pd

BASE = "https://arapheno.1001genomes.org/rest"
os.makedirs("data", exist_ok=True)

studies = pd.read_csv(f"{BASE}/study/list.csv")
phenos = pd.read_csv(f"{BASE}/phenotype/list.csv")
studies.to_csv("data/arapheno_studies.csv", index=False)
phenos.to_csv("data/arapheno_phenotypes.csv", index=False)
print("Studies:", len(studies), "| Phenotypes:", len(phenos))
print("Phenotype columns:", phenos.columns.tolist())

KEYWORDS = ("salt|salin|sodium|NaCl|Na23|drought|water deficit|cold|freez|heat|"
            "alumin|arsen|cadmium|zinc|copper|iron|oxidat|chlor|nitrate|sulf|"
            "molybd|flood|submerg|osmotic|ABA|stress")
text = phenos.astype(str).agg(" ".join, axis=1)
hits = phenos[text.str.contains(KEYWORDS, case=False, regex=True)]
hits.to_csv("data/stress_hits.csv", index=False)

pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 50)
show = [c for c in phenos.columns if any(k in c.lower() for k in ("id", "name", "study", "num", "count"))]
print(f"\n{len(hits)} possible stress phenotypes (full table saved to data/stress_hits.csv):\n")
print(hits[show].to_string(index=False))
