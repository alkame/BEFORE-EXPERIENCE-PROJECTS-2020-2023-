import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
print("Test accuracy:", round(acc, 4))

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:")
print(cm)

print("\nQuick CV check on train:")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C in [0.5, 1.0, 2.0, 4.0]:
    pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=C, gamma="scale"))])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"C={C}: mean={scores.mean():.4f} std={scores.std():.4f}")

sample = X_test.iloc[[0]].copy()
pred_label = clf.predict(sample)[0]
pred_name = data.target_names[pred_label]
pred_prob = clf.predict_proba(sample)[0, pred_label]
print("\nSingle sample prediction:")
print("Label:", pred_label, "| Name:", pred_name, "| Confidence:", round(pred_prob, 4))
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
print("Test accuracy:", round(acc, 4))

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:")
print(cm)

print("\nQuick CV check on train:")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C in [0.5, 1.0, 2.0, 4.0]:
    pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=C, gamma="scale"))])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"C={C}: mean={scores.mean():.4f} std={scores.std():.4f}")

sample = X_test.iloc[[0]].copy()
pred_label = clf.predict(sample)[0]
pred_name = data.target_names[pred_label]
pred_prob = clf.predict_proba(sample)[0, pred_label]
print("\nSingle sample prediction:")
print("Label:", pred_label, "| Name:", pred_name, "| Confidence:", round(pred_prob, 4))

