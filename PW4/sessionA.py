import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

os.makedirs("results", exist_ok=True)

#a2
print("=== A2. CLEAN AND LOOK ===")
df = pd.read_csv("data/concrete.csv")
print("Initial shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Missing values per column:\n", df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

X = df.drop(columns=["strength"])
y = df["strength"]

print("\nSummary statistics (df.describe()):")
print(df.describe().round(2))


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(df["cement"], df["strength"], alpha=0.45, color="#4c72b0", edgecolors="none")
axes[0].set_xlabel("Cement (kg/m³)")
axes[0].set_ylabel("Compressive Strength (MPa)")
axes[0].set_title("Strength vs. Cement")

axes[1].scatter(df["age"], df["strength"], alpha=0.45, color="#dd8452", edgecolors="none")
axes[1].set_xlabel("Age (days)")
axes[1].set_ylabel("Compressive Strength (MPa)")
axes[1].set_title("Strength vs. Age")

plt.tight_layout()
plt.savefig("results/A2_scatter_exploratory.png", dpi=150)
plt.close()

# A3. 
print("\n=== A3. TRAIN / TEST SPLIT ===")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
# A4. 
print("\n=== A4. LINEAR REGRESSION ===")
lin_reg = LinearRegression(fit_intercept=True)
lin_reg.fit(X_train, y_train)

print(f"Intercept (beta_0): {lin_reg.intercept_:.4f} MPa")
for name, coef in zip(X.columns, lin_reg.coef_):
    unit = "MPa/day" if name == "age" else "MPa/(kg/m³)"
    print(f"  {name:14s}: {coef:+.6f} {unit}")

def reg_metrics(model, X_tr, y_tr, X_te, y_te):
    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)
    n, p = X_tr.shape
    r2_tr = r2_score(y_tr, pred_tr)
    r2_adj = 1 - (1 - r2_tr) * (n - 1) / (n - p - 1)
    return {
        "train_RMSE": np.sqrt(mean_squared_error(y_tr, pred_tr)),
        "test_RMSE": np.sqrt(mean_squared_error(y_te, pred_te)),
        "test_MAE": mean_absolute_error(y_te, pred_te),
        "train_R2": r2_tr,
        "train_adj_R2": r2_adj,
        "test_R2": r2_score(y_te, pred_te),
    }

lin_res = reg_metrics(lin_reg, X_train, y_train, X_test, y_test)
print("\nLinear Regression Metrics:")
for k, v in lin_res.items():
    print(f"  {k:14s}: {v:.4f}")

residuals = y_test - lin_reg.predict(X_test)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(X_test["age"], residuals, alpha=0.6, color="teal")
ax.axhline(0, color="red", linestyle="--", lw=1.5)
ax.set_xscale("log")
ax.set_xlabel("Age (days, log scale)")
ax.set_ylabel("Residuals: True - Predicted (MPa)")
ax.set_title("Linear Regression Test Residuals vs. Age (log scale)")
plt.tight_layout()
plt.savefig("results/A4_residuals_vs_age.png", dpi=150)
plt.close()


# A5.
print("\n=== A5. POLYNOMIAL REGRESSION ===")
poly_rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(
        PolynomialFeatures(degree=d, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    poly.fit(X_train, y_train)
    p_feats = poly[0].n_output_features_
    pred_tr = poly.predict(X_train)
    pred_te = poly.predict(X_test)
    n_tr = X_train.shape[0]
    r2_tr = r2_score(y_train, pred_tr)

    r2_adj = (
        1 - (1 - r2_tr) * (n_tr - 1) / (n_tr - p_feats - 1)
        if n_tr - p_feats - 1 > 0
        else np.nan
    )
    poly_rows.append(
        {
            "degree": d,
            "p_features": p_feats,
            "train_RMSE": np.sqrt(mean_squared_error(y_train, pred_tr)),
            "test_RMSE": np.sqrt(mean_squared_error(y_test, pred_te)),
            "train_R2": r2_tr,
            "train_adj_R2": r2_adj,
            "test_R2": r2_score(y_test, pred_te),
        }
    )

df_poly = pd.DataFrame(poly_rows)
print(df_poly.to_string(index=False))


# A6.
print("\n=== A6. CLASSIFICATION: KNN & DECISION TREE ===")
y_class = (df["strength"] >= 40).astype(int)
print("Class proportions (1 = >=40 MPa):\n", y_class.value_counts(normalize=True).round(4))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)


k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_train_acc, knn_test_acc = [], []
for k in k_values:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(Xc_train, c_train)
    knn_train_acc.append(knn.score(Xc_train, c_train))
    knn_test_acc.append(knn.score(Xc_test, c_test))

df_knn_sweep = pd.DataFrame(
    {"K": k_values, "train_acc": knn_train_acc, "test_acc": knn_test_acc}
)
print("\nKNN Sweep:")
print(df_knn_sweep.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(k_values, knn_train_acc, "o-", label="Train Accuracy")
ax.plot(k_values, knn_test_acc, "s-", label="Test Accuracy")
ax.set_xscale("log")
ax.set_xticks(k_values)
ax.set_xticklabels(k_values)
ax.set_xlabel("K (n_neighbors, log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN Accuracy vs. Number of Neighbors K")
ax.legend()
plt.tight_layout()
plt.savefig("results/A6_knn_sweep.png", dpi=150)
plt.close()


chosen_k = 5
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)).fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=chosen_k).fit(Xc_train, c_train)
print(f"\nAt K={chosen_k}: Scaled test acc = {knn_scaled.score(Xc_test, c_test):.4f} vs Unscaled test acc = {knn_unscaled.score(Xc_test, c_test):.4f}")

split_accs = []
for rs in range(5):
    Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class
    )
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k))
    m.fit(Xtr_s, ytr_s)
    split_accs.append(m.score(Xte_s, yte_s))
print(f"KNN (K={chosen_k}) across 5 splits: {[round(a, 4) for a in split_accs]}")
print(f"Mean = {np.mean(split_accs):.4f}, Std = {np.std(split_accs):.4f}, Spread (max-min) = {np.max(split_accs)-np.min(split_accs):.4f}")


depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for d in depths:
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0)
    dt.fit(Xc_train, c_train)
    tree_rows.append(
        {
            "max_depth": str(d),
            "actual_depth": dt.get_depth(),
            "n_leaves": dt.get_n_leaves(),
            "train_acc": dt.score(Xc_train, c_train),
            "test_acc": dt.score(Xc_test, c_test),
        }
    )

df_tree_sweep = pd.DataFrame(tree_rows)
print("\nDecision Tree Sweep:")
print(df_tree_sweep.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
x_pos = np.arange(len(depths))
ax.plot(x_pos, df_tree_sweep["train_acc"], "o-", label="Train Accuracy")
ax.plot(x_pos, df_tree_sweep["test_acc"], "s-", label="Test Accuracy")
ax.set_xticks(x_pos)
ax.set_xticklabels([str(d) for d in depths])
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Accuracy vs. max_depth")
ax.legend()
plt.tight_layout()
plt.savefig("results/A6_tree_sweep.png", dpi=150)
plt.close()


chosen_depth = 5
chosen_tree = DecisionTreeClassifier(criterion="entropy", max_depth=chosen_depth, random_state=0)
chosen_tree.fit(Xc_train, c_train)
print(f"\nTop 2 levels of Decision Tree (max_depth={chosen_depth}):")
print(export_text(chosen_tree, feature_names=list(X.columns), max_depth=2))

# A7.
print("=== A7. CLASSIFICATION METRICS & THRESHOLDS ===")
def eval_classifier(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
    }

metrics_list = [
    eval_classifier(f"KNN (K={chosen_k})", c_test, knn_scaled.predict(Xc_test)),
    eval_classifier(f"DecisionTree (depth={chosen_depth})", c_test, chosen_tree.predict(Xc_test)),
]
df_metrics = pd.DataFrame(metrics_list)
print(df_metrics.to_string(index=False))


probas = knn_scaled.predict_proba(Xc_test)[:, 1]
print("\nThreshold sweep for KNN:")
thresh_rows = []
for t in [0.3, 0.5, 0.7, 0.9]:
    preds_t = (probas >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, preds_t).ravel()
    thresh_rows.append(
        {
            "threshold": t,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": precision_score(c_test, preds_t, zero_division=0),
            "recall": recall_score(c_test, preds_t, zero_division=0),
        }
    )
df_thresh = pd.DataFrame(thresh_rows)
print(df_thresh.to_string(index=False))

df_metrics.to_csv("results/A_metrics.csv", index=False)
print("\nSaved results/A_metrics.csv")

# A8. 

print("\n=== A8. FEATURE IMPORTANCE ===")
std_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
perm_knn = permutation_importance(
    knn_scaled, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
perm_tree = permutation_importance(
    chosen_tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)

df_imp = pd.DataFrame(
    {
        "feature": X.columns,
        "raw_coef": lin_reg.coef_,
        "std_coef": std_lin[-1].coef_,
        "tree_importance": chosen_tree.feature_importances_,
        "perm_imp_KNN": perm_knn.importances_mean,
        "perm_imp_Tree": perm_tree.importances_mean,
    }
)
print(df_imp.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].barh(df_imp["feature"], np.abs(df_imp["std_coef"]), color="#4c72b0")
axes[0].set_title("|Standardised Linear Coef|")
axes[0].set_xlabel("MPa per 1 SD")

axes[1].barh(df_imp["feature"], df_imp["tree_importance"], color="#dd8452")
axes[1].set_title("Decision Tree Importance")
axes[1].set_xlabel("Normalized Entropy Gain")

axes[2].barh(df_imp["feature"], df_imp["perm_imp_KNN"], color="#55a868")
axes[2].set_title("Permutation Importance (KNN, F1)")
axes[2].set_xlabel("Mean F1 Drop")

plt.tight_layout()
plt.savefig("results/A8_feature_importance.png", dpi=150)
plt.close()

# BONUS
print("\n=== BONUS: PHYSICS-INFORMED FEATURES ===")

X_phys1 = X.copy()
X_phys1["log_age"] = np.log(X_phys1["age"])
X_phys1 = X_phys1.drop(columns=["age"])

X1_tr, X1_te, y1_tr, y1_te = train_test_split(X_phys1, y, test_size=0.2, random_state=42)
m_phys1 = LinearRegression().fit(X1_tr, y1_tr)
print(f"1) With log(age) (p={X_phys1.shape[1]}): Test R2 = {r2_score(y1_te, m_phys1.predict(X1_te)):.4f}, Test RMSE = {np.sqrt(mean_squared_error(y1_te, m_phys1.predict(X1_te))):.4f}")

X_phys2 = X_phys1.copy()
X_phys2["w_b_ratio"] = X_phys2["water"] / (X_phys2["cement"] + X_phys2["slag"] + X_phys2["ash"])
X_phys2 = X_phys2.drop(columns=["water"])

X2_tr, X2_te, y2_tr, y2_te = train_test_split(X_phys2, y, test_size=0.2, random_state=42)
m_phys2 = LinearRegression().fit(X2_tr, y2_tr)
print(f"2) With log(age) & w/b ratio (p={X_phys2.shape[1]}): Test R2 = {r2_score(y2_te, m_phys2.predict(X2_te)):.4f}, Test RMSE = {np.sqrt(mean_squared_error(y2_te, m_phys2.predict(X2_te))):.4f}")