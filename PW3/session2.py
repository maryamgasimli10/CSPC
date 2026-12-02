import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

df_heart = pd.read_csv("heart.csv")

target_col = "target" if "target" in df_heart.columns else "condition"

# TASK 4

print("=== TASK 4: MAX HEART RATE COMPARISON ===")
healthy = df_heart[df_heart[target_col] == 0]["thalach"].dropna()
disease = df_heart[df_heart[target_col] == 1]["thalach"].dropna()

u_stat, p_mwu = stats.mannwhitneyu(healthy, disease, alternative="two-sided")

t_stat, p_welch = stats.ttest_ind(healthy, disease, equal_var=False)

mean_h, sem_h = healthy.mean(), stats.sem(healthy)
mean_d, sem_d = disease.mean(), stats.sem(disease)
ci_h = 1.96 * sem_h
ci_d = 1.96 * sem_d

print(
    f"Healthy ({target_col}=0, n={len(healthy)}): Mean = {mean_h:.2f} ± {sem_h:.2f} (SEM) | 95% CI = ±{ci_h:.2f} | Median = {healthy.median():.1f}"
)
print(
    f"Disease ({target_col}=1, n={len(disease)}): Mean = {mean_d:.2f} ± {sem_d:.2f} (SEM) | 95% CI = ±{ci_d:.2f} | Median = {disease.median():.1f}"
)
print(f"Mann-Whitney U = {u_stat:.1f}, p-value = {p_mwu:.4e}")
print(f"Welch's t-test t = {t_stat:.3f}, p-value = {p_welch:.4e}")

fig, ax = plt.subplots(figsize=(6.5, 5))
groups = [f"Healthy\n({target_col}=0)", f"Heart Disease\n({target_col}=1)"]
means = [mean_h, mean_d]
errors = [ci_h, ci_d]

bars = ax.bar(
    groups,
    means,
    yerr=errors,
    capsize=8,
    color=["#4c72b0", "#dd8452"],
    alpha=0.85,
    width=0.45,
)
ax.set_ylabel("Mean Max Heart Rate (thalach, bpm)")
ax.set_title(
    "Max Heart Rate by Group (Mean ± 95% CI)", fontsize=11, fontweight="bold"
)
ax.set_ylim(0, 185)

for i, (m, err) in enumerate(zip(means, errors)):
    ax.text(
        i,
        m + err + 3,
        f"{m:.1f} ± {err:.1f}",
        ha="center",
        fontweight="bold",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig("session2_thalach_groups.png", dpi=150)
plt.close()

# TASK 5
print("\n=== TASK 5: AGE VS THALACH CORRELATION ===")
r_age, p_age_r = stats.pearsonr(df_heart["age"], df_heart["thalach"])
rho_age, p_age_rho = stats.spearmanr(df_heart["age"], df_heart["thalach"])

print(f"Spearman rho = {rho_age:.4f} (p = {p_age_rho:.4e})")
print(f"Pearson  r   = {r_age:.4f} (p = {p_age_r:.4e})")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(
    df_heart["age"],
    df_heart["thalach"],
    alpha=0.6,
    color="teal",
    edgecolors="k",
    linewidth=0.4,
)

slope, intercept, _, _, _ = stats.linregress(
    df_heart["age"], df_heart["thalach"]
)
x_vals = np.linspace(df_heart["age"].min(), df_heart["age"].max(), 100)
ax.plot(
    x_vals,
    intercept + slope * x_vals,
    "r--",
    lw=2,
    label=f"Linear fit (r = {r_age:.2f}, ρ = {rho_age:.2f})",
)

ax.set_xlabel("Age (years)")
ax.set_ylabel("Max Heart Rate (thalach, bpm)")
ax.set_title("Max Heart Rate vs. Age", fontsize=11, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("session2_age_vs_thalach.png", dpi=150)
plt.close()

# DATASET 2
print("\n=== TASKS 6 & 7: CHEMICALS & CANCER MYSTERY ===")
df_chem = pd.read_csv("chemicals_cancer.csv")

# Task 6
print("--- Task 6: Naive Analysis (Full Dataset, n=1000) ---")
for col in ["benzene", "cadmium", "pollution_index", "age"]:
    r, p_r = stats.pearsonr(df_chem[col], df_chem["malignancy"])
    rho, p_rho = stats.spearmanr(df_chem[col], df_chem["malignancy"])
    print(
        f"{col:16s} vs malignancy | Pearson r = {r:+.4f} (p={p_r:.2e}) | Spearman rho = {rho:+.4f}"
    )

# Task 7
print("\n--- Task 7: Controlling for Confounder (40 < pollution_index < 60) ---")
sub = df_chem[
    (df_chem["pollution_index"] > 40) & (df_chem["pollution_index"] < 60)
]
print(f"Restricted subset size: n = {len(sub)}")

for chem in ["benzene", "cadmium"]:
    r, p_r = stats.pearsonr(sub[chem], sub["malignancy"])
    rho, p_rho = stats.spearmanr(sub[chem], sub["malignancy"])
    print(
        f"{chem:16s} vs malignancy | Pearson r = {r:+.4f} (p={p_r:.2e}) | Spearman rho = {rho:+.4f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))


axes[0].scatter(
    df_chem["cadmium"],
    df_chem["malignancy"],
    alpha=0.35,
    label="Cadmium (r = 0.88)",
    color="#dd8452",
)
axes[0].scatter(
    df_chem["benzene"],
    df_chem["malignancy"],
    alpha=0.35,
    label="Benzene (r = 0.38)",
    color="#4c72b0",
)
axes[0].set_title("Naive View: All Patients (n = 1000)", fontweight="bold")
axes[0].set_xlabel("Blood Concentration")
axes[0].set_ylabel("Tumour Malignancy Score")
axes[0].legend()


axes[1].scatter(
    sub["cadmium"],
    sub["malignancy"],
    alpha=0.6,
    label="Cadmium (r = 0.32)",
    color="#dd8452",
)
axes[1].scatter(
    sub["benzene"],
    sub["malignancy"],
    alpha=0.6,
    label="Benzene (r = 0.70)",
    color="#4c72b0",
)
axes[1].set_title(
    "Controlled View: 40 < pollution_index < 60 (n = 199)", fontweight="bold"
)
axes[1].set_xlabel("Blood Concentration")
axes[1].set_ylabel("Tumour Malignancy Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("session2_chemicals_confounding.png", dpi=150)
plt.close()

# BONUS
print("\n=== BONUS: SHANNON ENTROPY ===")
probs = df_heart[target_col].value_counts(normalize=True)
entropy_bits = stats.entropy(probs, base=2)
print("Class proportions:\n", probs.round(4))
print(
    f"Shannon Entropy H = {entropy_bits:.4f} bits (max possible for 2 classes = 1.0000 bits)"
)