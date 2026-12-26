"""Figure: what doubling the sample size did.

Left panel  - observed score per trait on each panel, with the 97.5th
              percentile of its own shuffled null drawn as the bar a result
              has to clear.
Right panel - measured noise floor against sample size, with the theoretical
              1/sqrt(n-3) curve. The match is the evidence that the floor was
              set by sample size, not by the pipeline.

Reads results/shuffle_test.csv for the 2,029-accession panel, and
results_1135/shuffle_test.csv for the old one if you archived it. If the
archive is missing, the recorded values below are used instead.

Run:  python src/16_sample_size.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Recorded in LOG.md on 2026-12-24, used only if results_1135/ is absent.
OLD_FALLBACK = pd.DataFrame([
    dict(stress="molybdate", n=149, observed=-0.007, null_mean=-0.044,
         null_sd=0.114, null_97_5pct=0.184, p_value=0.386),
    dict(stress="iron_def", n=129, observed=0.198, null_mean=0.074,
         null_sd=0.095, null_97_5pct=0.230, p_value=0.099),
    dict(stress="salt", n=135, observed=-0.097, null_mean=-0.124,
         null_sd=0.087, null_97_5pct=0.070, p_value=0.356),
    dict(stress="zinc_def", n=128, observed=-0.171, null_mean=-0.056,
         null_sd=0.085, null_97_5pct=0.124, p_value=0.960),
])
plt.rcParams.update({"font.size": 11})
os.makedirs("figures", exist_ok=True)

new = pd.read_csv("results/shuffle_test.csv")
if os.path.exists("results_1135/shuffle_test.csv"):
    old = pd.read_csv("results_1135/shuffle_test.csv")
    print("Old panel read from results_1135/shuffle_test.csv")
else:
    old = OLD_FALLBACK
    print("results_1135/ not found - using the values recorded in LOG.md")

order = new.sort_values("observed", ascending=False)["stress"].tolist()
old = old.set_index("stress").reindex(order)
new = new.set_index("stress").reindex(order)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6),
                               gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.28))

# ---- left: observed vs the bar it must clear -----------------------------
x = np.arange(len(order))
w = 0.38
for off, df, colour, label in [(-w/2, old, "#c6a15b", "1,135 accessions"),
                               (+w/2, new, "#3b7a57", "2,029 accessions")]:
    vals = df["observed"].values.astype(float)
    ax1.bar(x + off, vals, w, color=colour, edgecolor="black",
            linewidth=0.6, label=label, zorder=2)
    for xi, (v, thr, p_) in enumerate(zip(vals, df["null_97_5pct"].values,
                                          df["p_value"].values)):
        ax1.plot([xi + off - w/2, xi + off + w/2], [thr, thr],
                 color="#b5473f", linewidth=1.6, zorder=3,
                 solid_capstyle="butt")
        if pd.notna(p_) and p_ < 0.05:
            ax1.annotate("*", (xi + off, max(v, thr)), textcoords="offset points",
                         xytext=(0, 4), ha="center", fontsize=15, color="#b5473f")

ax1.axhline(0, color="black", linewidth=0.8, zorder=1)
ax1.set_xticks(x)
ax1.set_xticklabels([o.replace("_", " ") for o in order])
ax1.set_ylabel("Spearman correlation (pooled, grouped folds)")
ax1.set_title("More accessions, two real signals", loc="left", fontsize=12)
ax1.plot([], [], color="#b5473f", linewidth=1.6,
         label="95th percentile of that trait's noise")
ax1.plot([], [], " ", label="*  beats its null, p < 0.05")
ax1.legend(frameon=False, fontsize=9, loc="upper right")
ax1.spines[["top", "right"]].set_visible(False)

# ---- right: noise floor vs n ---------------------------------------------
for df, colour, label in [(old, "#c6a15b", "1,135 panel"),
                          (new, "#3b7a57", "2,029 panel")]:
    ax2.scatter(df["n"], df["null_sd"], s=60, color=colour, zorder=3,
                edgecolor="black", linewidth=0.6, label=label)
nn = np.linspace(80, max(new["n"].max(), 400) * 1.1, 200)
ax2.plot(nn, 1 / np.sqrt(nn - 3), color="#666666", linestyle="--",
         linewidth=1.3, zorder=2, label=r"theory:  $1/\sqrt{n-3}$")
ax2.set_xlabel("accessions with data for that trait")
ax2.set_ylabel("measured noise floor (SD of null)")
ax2.set_title("The floor is set by sample size", loc="left", fontsize=12)
ax2.legend(frameon=False, fontsize=9)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_ylim(0, max(0.14, float(np.nanmax(
    np.concatenate([old["null_sd"].values, new["null_sd"].values]))) * 1.25))

plt.savefig("figures/sample_size.png", dpi=220, bbox_inches="tight")
print("Saved figures/sample_size.png")

cmp = pd.DataFrame({
    "n_1135": old["n"], "rho_1135": old["observed"], "p_1135": old["p_value"],
    "n_2029": new["n"], "rho_2029": new["observed"], "p_2029": new["p_value"],
})
cmp.to_csv("results/panel_comparison.csv")
print("\n" + cmp.to_string())
