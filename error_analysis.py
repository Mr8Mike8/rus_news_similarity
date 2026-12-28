"""
Анализ ошибок лучшей модели (kNN, k=7) на test-выборке.
Результат: report_assets/errors.txt
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

FEAT_DIR = "features"
ASSETS_DIR = "report_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

X_train = normalize(np.load(os.path.join(FEAT_DIR, "train_embeddings.npy")))
y_train = np.load(os.path.join(FEAT_DIR, "train_labels.npy"))
X_test = normalize(np.load(os.path.join(FEAT_DIR, "test_embeddings.npy")))
y_test = np.load(os.path.join(FEAT_DIR, "test_labels.npy"))

# Загружаем тексты test (те же, что кодировались)
df = pd.read_csv("data/rus_news_clean.csv")
test_df = df[df["split"] == "test"].copy()

# ВАЖНО: train_size=300 (а не test_size=300!), как в build_embeddings.py
test_df, _ = train_test_split(
    test_df, train_size=300, stratify=test_df["labels"], random_state=42
)
test_df = test_df.reset_index(drop=True)

assert len(test_df) == len(X_test), f"{len(test_df)} != {len(X_test)}"
assert np.array_equal(test_df["labels"].values, y_test), "Метки test_df и y_test не совпадают!"

knn = KNeighborsClassifier(n_neighbors=7, metric="cosine", n_jobs=-1)
knn.fit(X_train, y_train)
preds = knn.predict(X_test)

wrong_idx = np.where(preds != y_test)[0]
print(f"Ошибок: {len(wrong_idx)} из {len(y_test)} ({len(wrong_idx)/len(y_test)*100:.1f}%)")

lines = []
lines.append("Модель: kNN (k=7, cosine)\n")
lines.append(f"Ошибок: {len(wrong_idx)} / {len(y_test)} ({len(wrong_idx)/len(y_test)*100:.1f}%)\n\n")

for i in wrong_idx[:25]:
    text = str(test_df.loc[i, "news"]).replace("\n", " ")
    snippet = text[:300] + ("..." if len(text) > 300 else "")
    lines.append(f"--- Пример {i} ---\n")
    lines.append(f"Истинный класс:  {y_test[i]}\n")
    lines.append(f"Предсказанный:   {preds[i]}\n")
    lines.append(f"Текст: {snippet}\n\n")

with open(os.path.join(ASSETS_DIR, "errors.txt"), "w", encoding="utf-8") as f:
    f.writelines(lines)

print(f"Сохранено в {os.path.join(ASSETS_DIR, 'errors.txt')}")