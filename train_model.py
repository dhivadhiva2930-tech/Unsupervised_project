import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("city_lifestyle_dataset.csv")

# Drop unwanted text columns
x = df.drop(["city_name", "country"], axis=1)

# If cluster already exists remove it
if "cluster" in x.columns:
    x = x.drop("cluster", axis=1)

# Scaling
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# KMeans model
model = KMeans(n_clusters=3, random_state=42, n_init=10)

# Create cluster
df["cluster"] = model.fit_predict(x_scaled)

# Create folders
os.makedirs("model", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Save model
data = {
    "model": model,
    "scaler": scaler,
    "columns": x.columns.tolist()
}

with open("model/kmeans_model.pkl", "wb") as file:
    pickle.dump(data, file)

# Save output CSV
df.to_csv("city_lifestyle_cluster_output.csv", index=False)

# -----------------------------
# VISUAL 1: Cluster Count Plot
# -----------------------------
plt.figure(figsize=(6, 4))
df["cluster"].value_counts().sort_index().plot(kind="bar")

plt.title("KMeans Cluster Count")
plt.xlabel("Cluster")
plt.ylabel("Number of Cities")
plt.tight_layout()

plt.savefig("static/cluster_count.png")
plt.close()


# ---------------------------------
# VISUAL 2: Scatter Plot by Cluster
# ---------------------------------
plt.figure(figsize=(7, 5))

plt.scatter(
    df["avg_income"],
    df["avg_rent"],
    c=df["cluster"],
    s=80
)

plt.title("KMeans Cluster Visual")
plt.xlabel("Average Income")
plt.ylabel("Average Rent")
plt.tight_layout()

plt.savefig("static/cluster_scatter.png")
plt.close()


print("KMeans model saved successfully!")
print("Cluster visuals saved successfully!")