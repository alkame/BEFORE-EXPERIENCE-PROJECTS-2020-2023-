import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Dataset:", "Breast Cancer Wisconsin (Diagnostic)")
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("Accuracy:", f"{acc:.4f}")
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names))

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

sample = X_train.mean(axis=0).reshape(1, -1)
proba = model.predict_proba(sample)[0]
pred = model.predict(sample)[0]
print("\nSingle-sample prediction:", data.target_names[pred])
print("Class probabilities:", {data.target_names[i]: float(f"{p:.4f}") for i, p in enumerate(proba)})

