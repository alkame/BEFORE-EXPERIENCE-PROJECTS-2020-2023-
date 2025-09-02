import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = make_pipeline(
    StandardScaler(),
    PCA(n_components=2, random_state=42),
    KNeighborsClassifier(n_neighbors=5)
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print("\nReport:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

pca = pipe.named_steps["pca"]
print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Cumulative explained variance:", pca.explained_variance_ratio_.sum())

best_k, best_acc = None, -1.0
for k in range(1, 16):
    p = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=42), KNeighborsClassifier(n_neighbors=k))
    p.fit(X_train, y_train)
    pred = p.predict(X_test)
    score = accuracy_score(y_test, pred)
    print(f"k={k}: {score:.3f}")
    if score > best_acc:
        best_k, best_acc = k, score

print(f"\nBest k on PCA(2): {best_k} → {best_acc:.3f}")

new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
print("New sample prediction:", iris.target_names[pipe.predict(new_sample)[0]])

