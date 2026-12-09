import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)

print("=== METADATA ===")
print(concrete.metadata)
print("\n=== VARIABLES ===")
print(concrete.variables)

X = concrete.data.features.copy()
X.columns = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]

y = concrete.data.targets.iloc[:, 0].rename("strength")

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
print("\nSaved dataset to data/concrete.csv with shape:", X.assign(strength=y).shape)