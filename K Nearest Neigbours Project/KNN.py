import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
X, y = iris.data, iris.target
df = pd.DataFrame(X, columns=iris.feature_names)
df["class"] = y

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)

sc = MinMaxScaler()
Xtr = sc.fit_transform(Xtr)
Xte = sc.transform(Xte)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(Xtr, ytr)

ypred = model.predict(Xte)

print("Accuracy:", accuracy_score(yte, ypred))

sample = np.array([[6.0, 3.0, 4.8, 1.8]])
sample = sc.transform(sample)
print("Tahmin:", iris.target_names[model.predict(sample)][0])

