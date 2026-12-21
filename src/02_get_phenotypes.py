"""Step 3: download the stresses you chose, build a tolerance value per
accession, and draw a histogram for each.

A stress is either
    "name": 123                              -> use that phenotype's value
    "name": {"stress": 123, "control": 456}  -> tolerance index = stress / control

Run:  python src/02_get_phenotypes.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- your picks
STRESSES = {
    # salt: main root length at 125 mM NaCl / at 0 mM  (Julkowska, ~328 accessions)
    "salt":          {"stress": 680, "control": 640},
    # zinc deficiency: root length day 7 without Zn / with Zn  (Bouain, ~231)
    "zinc_def":      {"stress": 767, "control": 760},
    # iron deficiency: relative growth rate on -Fe / on full MS  (~227)
    "iron_def":      {"stress": 717, "control": 718},
    # lead mine soil: growth rate on contaminated soil, no control available (~207)
    "lead_soil":     1389,
    # molybdate accumulation: leaf Mo98, an anion like perchlorate (large n)
    "molybdate":     286,
    # add or remove lines freely; 3 is the minimum
}
# ---------------------------------------------------------------------------

BASE = "https://arapheno.1001genomes.org/rest"
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def fetch(url, local):
    """Read `local` if it exists, otherwise download `url` and save it there."""
    if os.path.exists(local):
        print("  using saved", local)
        return pd.read_csv(local)
    try:
        df = pd.read_csv(url)
    except Exception as e:
        raise SystemExit(
            f"\nCould not download:\n  {url}\n({type(e).__name__}: {e})\n\n"
            f"Fix: pip install truststore, then run again.\n"
            f"Or open that link in a browser, save the file as\n  {local}\n"
            f"and run this script again.")
    df.to_csv(local, index=False)
    return df


def find_col(df, *words):
    for c in df.columns:
        if all(w in c.lower() for w in words):
            return c
    raise SystemExit(f"No column containing {words}. Columns: {df.columns.tolist()}")


def values_for(pid):
    """One mean value per accession for phenotype `pid`."""
    raw = fetch(f"{BASE}/phenotype/{pid}/values.csv", f"data/raw_pheno_{pid}.csv")
    acc, val = find_col(raw, "accession", "id"), find_col(raw, "value")
    s = raw[[acc, val]].dropna().groupby(acc)[val].mean()
    s.index = s.index.astype(int).astype(str)
    return s


if __name__ == "__main__":
    parts, summary = [], []
    for stress, spec in STRESSES.items():
        print(f"\n{stress}:")
        if isinstance(spec, dict):
            st, ct = values_for(spec["stress"]), values_for(spec["control"])
            ids = st.index.intersection(ct.index)
            ct = ct.loc[ids].replace(0, np.nan)          # avoid dividing by zero
            v = (st.loc[ids] / ct).dropna()
            kind = f"ratio {spec['stress']}/{spec['control']}"
        else:
            v = values_for(spec)
            kind = f"raw value {spec}"

        # drop absurd outliers from near-zero controls (keeps histograms readable)
        lo, hi = v.quantile([0.001, 0.999])
        v = v[(v >= lo) & (v <= hi)]

        print(f"  {kind}: {len(v)} accessions, median {v.median():.3f}")
        summary.append(dict(stress=stress, kind=kind, n_accessions=len(v),
                            median=round(float(v.median()), 4),
                            min=round(float(v.min()), 4), max=round(float(v.max()), 4)))
        parts.append(pd.DataFrame({"accession_id": v.index, "stress": stress,
                                   "value": v.values}))

        plt.figure(figsize=(5, 3.5))
        plt.hist(v.values, bins=30, color="#3b7a57", edgecolor="white")
        plt.title(f"{stress}  (n = {len(v)} accessions)")
        plt.xlabel("tolerance value" if isinstance(spec, dict) else "value")
        plt.ylabel("accessions")
        plt.tight_layout()
        plt.savefig(f"figures/hist_{stress}.png", dpi=200)
        plt.close()

    pd.concat(parts).to_csv("data/tidy.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv("data/phenotype_summary.csv", index=False)
    print("\n" + s.to_string(index=False))
    print("\nSaved data/tidy.csv, data/phenotype_summary.csv, figures/hist_*.png")
