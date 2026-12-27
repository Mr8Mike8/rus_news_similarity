"""
Классификация Rus News Classifier на основе семантической близости:
  - центроиды классов
  - kNN (влияние k)
  - влияние размерности эмбеддингов (MRL-усечение)
  - логистическая регрессия (baseline)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

FEAT_DIR = "features"
ASSETS_DIR = "report_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

# ---------- Загрузка эмбеддингов ----------
X_train = np.load(os.path.join(FEAT_DIR, "train_embeddings.npy"))
y_train = np.load(os.path.join(FEAT_DIR, "train_labels.npy"))
X_test = np.load(os.path.join(FEAT_DIR, "test_embeddings.npy"))
y_test = np.load(os.path.join(FEAT_DIR, "test_labels.npy"))

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")

# L2-нормализация
X_train = normalize(X_train)
X_test = normalize(X_test)


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# ---------- 1. Центроиды классов ----------
def centroid_predict(X_tr, y_tr, X_te):
    classes = np.unique(y_tr)
    centroids = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
    centroids = normalize(centroids)
    scores = X_te @ centroids.T
    return classes[np.argmax(scores, axis=1)]

pred_centroid = centroid_predict(X_train, y_train, X_test)
res_centroid = evaluate(y_test, pred_centroid)
print("\n=== Центроиды ===")
print(res_centroid)

# ---------- 2. kNN: влияние k ----------
k_values = [1, 3, 5, 7, 11, 15, 21, 31]
knn_results = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    r = evaluate(y_test, pred)
    r["k"] = k
    knn_results.append(r)
    print(f"kNN k={k:2d}: acc={r['accuracy']:.4f}, f1={r['f1_macro']:.4f}")

# ---------- 3. Влияние размерности ----------
dims = [32, 64, 128, 256, 512, 1024]
dim_results = []

for d in dims:
    X_tr_d = normalize(X_train[:, :d])
    X_te_d = normalize(X_test[:, :d])

    # Центроиды
    pred_c = centroid_predict(X_tr_d, y_train, X_te_d)
    r_c = evaluate(y_test, pred_c)

    # kNN (оптимальное k из предыдущего шага)
    best_k = max(knn_results, key=lambda x: x["f1_macro"])["k"]
    knn = KNeighborsClassifier(n_neighbors=best_k, metric="cosine", n_jobs=-1)
    knn.fit(X_tr_d, y_train)
    pred_k = knn.predict(X_te_d)
    r_k = evaluate(y_test, pred_k)

    dim_results.append({
        "dim": d,
        "centroid_acc": r_c["accuracy"],
        "centroid_f1": r_c["f1_macro"],
        "knn_acc": r_k["accuracy"],
        "knn_f1": r_k["f1_macro"],
    })
    print(f"dim={d:4d}: centroid f1={r_c['f1_macro']:.4f}, kNN(k={best_k}) f1={r_k['f1_macro']:.4f}")

# ---------- 4. Логистическая регрессия ----------
print("\nОбучаем LogisticRegression...")
lr = LogisticRegression(max_iter=2000, C=1.0)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
res_lr = evaluate(y_test, pred_lr)
print("LR:", res_lr)

# ---------- Сохранение результатов ----------
summary = {
    "centroid": res_centroid,
    "knn_by_k": knn_results,
    "dim_experiments": dim_results,
    "logistic_regression": res_lr,
}
with open(os.path.join(ASSETS_DIR, "similarity_results.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ---------- Графики ----------
plt.figure(figsize=(8, 5))
plt.plot([r["k"] for r in knn_results], [r["accuracy"] for r in knn_results], marker="o", label="Accuracy")
plt.plot([r["k"] for r in knn_results], [r["f1_macro"] for r in knn_results], marker="s", label="F1 macro")
plt.xlabel("k (число соседей)")
plt.ylabel("Метрика")
plt.title("Зависимость качества kNN от числа соседей")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, "knn_vs_k.png"))
plt.close()

plt.figure(figsize=(8, 5))
plt.plot([r["dim"] for r in dim_results], [r["centroid_f1"] for r in dim_results], marker="o", label="Centroid F1")
plt.plot([r["dim"] for r in dim_results], [r["knn_f1"] for r in dim_results], marker="s", label="kNN F1")
plt.xscale("log", base=2)
plt.xlabel("Размерность эмбеддинга")
plt.ylabel("F1 (macro)")
plt.title("Влияние размерности эмбеддингов на качество")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, "dim_vs_f1.png"))
plt.close()

cm = confusion_matrix(y_test, pred_lr)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix — Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(ASSETS_DIR, "confusion_matrix_lr.png"))
plt.close()

print("\nВсе результаты и графики сохранены в report_assets/")
print(classification_report(y_test, pred_lr, zero_division=0))