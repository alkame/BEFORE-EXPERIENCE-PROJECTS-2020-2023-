import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from joblib import dump

rng = 42
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=rng, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=rng,
    n_jobs=-1
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=rng)
cv_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1")

rf.fit(X_train, y_train)
pred = rf.predict(X_test)
proba = rf.predict_proba(X_test)[:, 1]

print("CV F1 (mean ± std):", f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print("Test Accuracy:", f"{accuracy_score(y_test, pred):.3f}")
print("Test F1:", f"{f1_score(y_test, pred):.3f}")
print("\nClassification Report:\n", classification_report(y_test, pred, target_names=data.target_names))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
topk = 10
print(f"\nTop {topk} Features:")
print(imp.head(topk).to_string())

dump(rf, "random_forest_bc.joblib")
print("\nModel saved to random_forest_bc.joblib")

