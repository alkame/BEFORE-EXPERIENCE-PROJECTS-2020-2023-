import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

veri = load_breast_cancer()
X = pd.DataFrame(veri.data, columns=veri.feature_names)
y = pd.Series(veri.target, name="hedef")

ix = np.random.RandomState(42).permutation(len(X))
X = X.iloc[ix].reset_index(drop=True)
y = y.iloc[ix].reset_index(drop=True)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)

derinlikler = [2,3,4,5,6,8,10,None]
sonuclar = []

for d in derinlikler:
    m = DecisionTreeClassifier(max_depth=d, random_state=7)
    m.fit(X_tr, y_tr)
    yp = m.predict(X_te)
    sonuclar.append((d, accuracy_score(y_te, yp)))

en_iyi = sorted(sonuclar, key=lambda x: x[1], reverse=True)[0][0]

model = DecisionTreeClassifier(max_depth=en_iyi, random_state=7)
model.fit(X_tr, y_tr)
y_tahmin = model.predict(X_te)

print("Seçilen derinlik:", en_iyi if en_iyi is not None else "None")
print("Doğruluk:", accuracy_score(y_te, y_tahmin))
print("\nSınıflandırma Raporu:\n")
print(classification_report(y_te, y_tahmin, target_names=["kötü", "iyi"]))

onem = pd.Series(model.feature_importances_, index=X_tr.columns)
onem = onem.sort_values(ascending=False).head(8)
tablo = onem.reset_index()
tablo.columns = ["özellik", "önem"]
print("\nEn etkili 8 özellik:\n")
print(tablo.to_string(index=False))

