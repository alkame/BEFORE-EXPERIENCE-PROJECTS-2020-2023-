import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

X, _ = make_blobs(n_samples=600, centers=3, cluster_std=[1.0, 1.6, 0.9], random_state=42)
X = StandardScaler().fit_transform(X)

def pick_k(data, kmin=2, kmax=8):
    ks, sils = [], []
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(data)
        s = silhouette_score(data, km.labels_)
        ks.append(k); sils.append(s)
    best = ks[int(np.argmax(sils))]
    return best, ks, sils

best_k, ks, sils = pick_k(X)
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
y = km.labels_

print(f"Seçilen k: {best_k}")
unique, counts = np.unique(y, return_counts=True)
print("Küme dağılımı:", dict(zip(unique.tolist(), counts.tolist())))
print("Inertia:", round(km.inertia_, 2))
print("Silhouette:", round(silhouette_score(X, y), 4))

plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, s=24)
cent = km.cluster_centers_
plt.scatter(cent[:, 0], cent[:, 1], marker="X", s=160, edgecolor="black")
plt.title(f"K-Means (k={best_k})")
plt.xlabel("x1"); plt.ylabel("x2")
plt.tight_layout()
plt.show()

