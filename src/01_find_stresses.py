"""Step 2: list every AraPheno phenotype and flag the stress-related ones.
Run from the project folder:  python src/01_find_stresses.py
"""
import os
import pandas as pd

BASE = "https://arapheno.1001genomes.org/rest"
os.makedirs("data", exist_ok=True)

# Use the Windows/macOS certificate store, which fixes "certificate verify failed".
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def fetch(url, local):
    """Read `local` if it exists; otherwise download `url` and save it there."""
    if os.path.exists(local):
        print("Using saved file", local)
        return pd.read_csv(local)
    try:
        df = pd.read_csv(url)
    except Exception as e:
        raise SystemExit(
            f"\nCould not download:\n  {url}\n({type(e).__name__}: {e})\n\n"
            f"Fix: run  pip install truststore  and try again.\n"
            f"Or open that link in your browser, save the file as\n  {local}\n"
            f"and run this script again.")
    df.to_csv(local, index=False)
    return df


studies = fetch(f"{BASE}/study/list.csv", "data/arapheno_studies.csv")
phenos = fetch(f"{BASE}/phenotype/list.csv", "data/arapheno_phenotypes.csv")
print("Studies:", len(studies), "| Phenotypes:", len(phenos))
print("Phenotype columns:", phenos.columns.tolist())

KEYWORDS = ("salt|salin|sodium|NaCl|Na23|drought|water deficit|cold|freez|heat|"
            "alumin|arsen|cadmium|zinc|copper|iron|oxidat|chlor|nitrate|sulf|"
            "molybd|flood|submerg|osmotic|ABA|stress|toxic|ion")

# Join every column of a row into one searchable string (NaNs included safely).
text = phenos.apply(lambda row: " ".join(map(str, row.values)), axis=1)
hits = phenos[text.str.contains(KEYWORDS, case=False, regex=True, na=False)].copy()

# Rough accession count: values divided by replicates.
reps = pd.to_numeric(hits["number_replicates"], errors="coerce").fillna(1).replace(0, 1)
vals = pd.to_numeric(hits["num_values"], errors="coerce")
hits["approx_accessions"] = (vals / reps).round().astype("Int64")
hits = hits.sort_values("approx_accessions", ascending=False)
hits.to_csv("data/stress_hits.csv", index=False)

SHOW = ["phenotype_id", "name", "study", "num_values", "number_replicates",
        "approx_accessions", "eo_name", "growth_conditions"]
SHOW = [c for c in SHOW if c in hits.columns]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 600)
pd.set_option("display.max_colwidth", 45)

big = hits[hits["approx_accessions"] >= 100]
print(f"\n{len(hits)} phenotypes matched a stress keyword; {len(big)} have ~100+ accessions.")
print("Full table saved to data/stress_hits.csv\n")
print(big[SHOW].to_string(index=False))
