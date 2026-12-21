"""Step 3: download the stresses you picked, tidy them, draw histograms.
EDIT the STRESSES dictionary first, then:  python src/02_get_phenotypes.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# name you choose : AraPheno phenotype ID (from data/stress_hits.csv)
STRESSES = {
    "stress1": 0,
    "stress2": 0,
    "stress3": 0,
}

BASE = "https://arapheno.1001genomes.org/rest"
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)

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



def find_col(df, *words):
    for c in df.columns:
        if all(w in c.lower() for w in words):
            return c
    raise SystemExit(f"No column containing {words}. Columns are: {df.columns.tolist()}")


def tidy_one(df, stress):
    acc, val = find_col(df, "accession", "id"), find_col(df, "value")
    df = df[[acc, val]].dropna()
    out = df.groupby(acc)[val].mean().reset_index()   # average replicates
    out.columns = ["accession_id", "value"]
    out["accession_id"] = out["accession_id"].astype(int).astype(str)
    out.insert(1, "stress", stress)
    return out


if __name__ == "__main__":
    if 0 in STRESSES.values():
        raise SystemExit("Open this file and put your phenotype IDs in STRESSES first.")
    parts = []
    for stress, pid in STRESSES.items():
        raw = fetch(f"{BASE}/phenotype/{pid}/values.csv", f"data/raw_{stress}_{pid}.csv")
        t = tidy_one(raw, stress)
        parts.append(t)
        print(f"{stress} (ID {pid}): {len(raw)} rows -> {len(t)} accessions")
        plt.figure(figsize=(5, 3.5))
        plt.hist(t["value"], bins=30, color="#3b7a57", edgecolor="white")
        plt.title(f"{stress} (n = {len(t)} accessions)")
        plt.xlabel("trait value"); plt.ylabel("accessions")
        plt.tight_layout(); plt.savefig(f"figures/hist_{stress}.png", dpi=200); plt.close()
    pd.concat(parts).to_csv("data/tidy.csv", index=False)
    print("Saved data/tidy.csv and figures/hist_*.png")
