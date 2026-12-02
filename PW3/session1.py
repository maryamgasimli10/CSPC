import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


df = pd.read_csv("heart.csv")

print("--- 1. DATASET OVERVIEW ---")
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())

continuous_cols = ["age", "chol", "trestbps", "thalach"]
df_cont = df[continuous_cols]

print("\nSummary statistics for the 4 continuous variables:")
print(df_cont.describe().round(2))

# TASK 2

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes = axes.flatten()

labels = {
    "age": "Age (years)",
    "chol": "Serum Cholesterol (mg/dl)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "thalach": "Max Heart Rate Achieved (bpm)",
}

for ax, col in zip(axes, continuous_cols):
    data = df_cont[col].dropna()

    
    ax.hist(
        data,
        bins=20,
        density=True,
        alpha=0.65,
        color="#4c72b0",
        edgecolor="black",
        label="Data",
    )

    
    mu, sigma = data.mean(), data.std()
    x = np.linspace(data.min(), data.max(), 200)
    ax.plot(
        x,
        stats.norm.pdf(x, mu, sigma),
        "r--",
        linewidth=2,
        label=f"Normal ($\mu$={mu:.1f}, $\sigma$={sigma:.1f})",
    )

    ax.set_title(labels[col], fontsize=11, fontweight="bold")
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("session1_distributions.png", dpi=150)
plt.close()
print("\nSaved figure: session1_distributions.png")

# TASK 3

print("\n--- 3. NORMALITY ASSESSMENT (Shapiro-Wilk & Skewness) ---")
fig_qq, axes_qq = plt.subplots(2, 2, figsize=(10, 8))
axes_qq = axes_qq.flatten()

for ax, col in zip(axes_qq, continuous_cols):
    data = df_cont[col].dropna()

    
    w_stat, p_value = stats.shapiro(data)
    skewness = stats.skew(data)
    kurt = stats.kurtosis(data)

    verdict = (
        "Approximately Normal"
        if p_value > 0.05
        else "NOT Normal (reject H0)"
    )
    print(
        f"{col:10s} | W = {w_stat:.4f}, p = {p_value:.4e} | Skew = {skewness:+.3f} | Verdict: {verdict}"
    )

    
    stats.probplot(data, dist="norm", plot=ax)
    ax.set_title(f"Q-Q Plot: {col} (p={p_value:.2e})", fontsize=10)

plt.tight_layout()
plt.savefig("session1_qqplots.png", dpi=150)
plt.close()
print("Saved figure: session1_qqplots.png")