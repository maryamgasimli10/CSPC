import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("results", exist_ok=True)

# B1.
print("=== B1. LOAD WINE DATASET ===")
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target  

print(wine.DESCR[:650] + "\n... [truncated] ...\n")
print("Shape:", X.shape)
desc = X.describe().T[["min", "max", "mean", "std"]]
desc["range"] = desc["max"] - desc["min"]
print("\nSummary statistics (sorted by std):")
print(desc.sort_values(by="std", ascending=False).round(3))

# B2.
print("\n=== B2. PCA ON RAW (UNSCALED) DATA ===")
pca_raw = PCA()
pca_raw.fit(X)

print(f"PC1 explained variance ratio (raw): {pca_raw.explained_variance_ratio_[0]:.4f}")
loadings_raw_pc1 = pd.Series(pca_raw.components_[0], index=X.columns)
print("\nPC1 loadings on raw data (sorted by absolute value):")
print(loadings_raw_pc1.reindex(loadings_raw_pc1.abs().sort_values(ascending=False).index).round(4))

# B3.
print("\n=== B3. SCALE AND PCA ===")
scaler = StandardScaler(with_mean=True, with_std=True)
Z = scaler.fit_transform(X)
print("Check scaled mean (max abs):", np.max(np.abs(Z.mean(axis=0))).round(10))
print("Check scaled std  (max diff from 1):", np.max(np.abs(Z.std(axis=0) - 1)).round(10))

pca_scaled = PCA()
Z_pca = pca_scaled.fit_transform(Z)

evr = pca_scaled.explained_variance_ratio_
cum_evr = np.cumsum(evr)
df_pca_var = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(evr))],
    "explained_variance_ratio": evr,
    "cumulative_variance": cum_evr
})
print("\nExplained variance (scaled PCA):")
print(df_pca_var.round(4).to_string(index=False))

n_90 = int(np.argmax(cum_evr >= 0.90) + 1)
print(f"\nComponents needed to keep >=90% variance: {n_90} ({cum_evr[n_90-1]*100:.2f}%)")
print(f"Variance kept by PC1-PC2 plane: {cum_evr[1]*100:.2f}%")

fig, ax = plt.subplots(figsize=(8, 4.5))
pcs = np.arange(1, len(evr) + 1)
ax.bar(pcs, evr, alpha=0.7, color="#4c72b0", label="Individual variance")
ax.plot(pcs, cum_evr, "o-", color="#dd8452", lw=2, label="Cumulative variance")
ax.axhline(0.90, color="red", linestyle="--", lw=1.5, label="90% threshold")
ax.set_xticks(pcs)
ax.set_xlabel("Principal Component")
ax.set_ylabel("Explained Variance Ratio")
ax.set_title("Scree Plot (Scaled Wine Data)")
ax.legend()
plt.tight_layout()
plt.savefig("results/B3_scree_plot.png", dpi=150)
plt.close()

loadings_scaled = pd.DataFrame({
    "PC1": pca_scaled.components_[0],
    "PC2": pca_scaled.components_[1]
}, index=X.columns)
print("\nPC1 and PC2 loadings (sorted by PC1):")
print(loadings_scaled.sort_values(by="PC1", ascending=False).round(4))

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(Z_pca[:, 0], Z_pca[:, 1], alpha=0.75, color="slategray", edgecolors="k", linewidth=0.4)
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
ax.set_title("Wines on PC1–PC2 Plane (Unlabelled)")
plt.tight_layout()
plt.savefig("results/B3_pca_unlabelled.png", dpi=150)
plt.close()

# B4.
print("\n=== B4. K-MEANS CLUSTERING ===")
inertias_init = []
for rs in range(8):
    km_single = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    km_single.fit(Z)
    inertias_init.append(km_single.inertia_)
print("Inertias for k=3, n_init=1, random_state=0..7:", [round(val, 2) for val in inertias_init])

k_range = range(1, 11)
inertias_k = []
for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    km.fit(Z)
    inertias_k.append(km.inertia_)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(list(k_range), inertias_k, "o-", color="#4c72b0", lw=2)
ax.axvline(3, color="red", linestyle="--", alpha=0.7, label="Elbow at k = 3")
ax.set_xticks(list(k_range))
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
ax.set_title("K-Means Elbow Curve (Scaled Wine Data)")
ax.legend()
plt.tight_layout()
plt.savefig("results/B4_elbow_curve.png", dpi=150)
plt.close()

# B5.
print("\n=== B5. CLUSTER INTERPRETATION (k=3) ===")
km_best = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0)
km_best.fit(Z)

sizes = np.bincount(km_best.labels_)
print("Cluster sizes (k=3):", sizes)

centers_real = pd.DataFrame(
    scaler.inverse_transform(km_best.cluster_centers_),
    columns=X.columns
)
centers_real.index = [f"Cluster {i}" for i in range(3)]
print("\nCluster centers in real chemical units:")
print(centers_real.round(2).to_string())

fig, ax = plt.subplots(figsize=(6.5, 5))
scatter = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=km_best.labels_, cmap="viridis", alpha=0.85, edgecolors="k", linewidth=0.4)
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
ax.set_title("Wines on PC1–PC2 Plane Coloured by K-Means Cluster (k=3)")
plt.colorbar(scatter, ax=ax, label="Cluster ID")
plt.tight_layout()
plt.savefig("results/B5_pca_clusters.png", dpi=150)
plt.close()

# B6.
print("\n=== B6. THE REVEAL: AGREEMENT WITH TRUE CULTIVARS ===")
def compute_agreement(true_labels, cluster_labels):
    ct = pd.crosstab(true_labels, cluster_labels)
    agreement = ct.max(axis=0).sum() / len(true_labels)
    return ct, agreement

ct_scaled, agr_scaled = compute_agreement(cultivar, km_best.labels_)
print("\nCrosstab (Scaled K-Means vs True Cultivar):")
print(ct_scaled)

km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(X)
ct_raw, agr_raw = compute_agreement(cultivar, km_raw.labels_)

km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z_pca[:, :2])
ct_pc2, agr_pc2 = compute_agreement(cultivar, km_pc2.labels_)

df_agreement = pd.DataFrame([
    {"representation": "Scaled data (13 features)", "agreement": agr_scaled},
    {"representation": "Raw unscaled data (13 features)", "agreement": agr_raw},
    {"representation": "Scaled PC1–PC2 plane (2 features)", "agreement": agr_pc2},
])
print("\nAgreement Summary:")
print(df_agreement.round(4).to_string(index=False))

df_agreement.to_csv("results/B_agreement.csv", index=False)
print("Saved results/B_agreement.csv")

# BONUS
print("\n=== BONUS: SUPERVISED KNN VS UNSUPERVISED K-MEANS ===")
Xw_train, Xw_test, yw_train, yw_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)

pipe_full = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Xw_train, yw_train)
pipe_pca2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(n_neighbors=5)).fit(Xw_train, yw_train)

print(f"Supervised KNN (13 scaled features) test accuracy : {pipe_full.score(Xw_test, yw_test):.4f}")
print(f"Supervised KNN (PC1–PC2 scaled)     test accuracy : {pipe_pca2.score(Xw_test, yw_test):.4f}")