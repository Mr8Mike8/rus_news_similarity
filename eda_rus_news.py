"""
Загрузка датасета Rus News Classifier и разведочный анализ (EDA).
Результат: data/rus_news.csv, report_assets/eda_*.png
"""

import os
import pandas as pd
from datasets import load_dataset
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("data", exist_ok=True)
os.makedirs("report_assets", exist_ok=True)

print("Загружаем датасет data-silence/rus_news_classifier...")
ds = load_dataset("data-silence/rus_news_classifier")

print("\nСтруктура датасета:")
print(ds)

# Объединяем все сплиты в один DataFrame (обычно есть train/test)
frames = []
for split_name, split_data in ds.items():
    tmp = split_data.to_pandas()
    tmp["split"] = split_name
    frames.append(tmp)
df = pd.concat(frames, ignore_index=True)

print(f"\nВсего записей: {len(df)}")
print(f"Колонки: {df.columns.tolist()}")
print(df.head())

# --- Распределение классов ---
print("\nРаспределение классов:")
print(df["labels"].value_counts())

# --- Длины текстов ---
df["char_len"] = df["news"].str.len()
df["word_len"] = df["news"].str.split().str.len()
print("\nДлина текстов (символы):")
print(df["char_len"].describe())
print("\nДлина текстов (слова):")
print(df["word_len"].describe())

# --- Дубликаты ---
n_dup = df["news"].duplicated().sum()
print(f"\nДубликатов по тексту: {n_dup}")

# --- Пропуски ---
print("\nПропуски:")
print(df.isna().sum())

# Сохраняем для следующих шагов
df.to_csv("data/rus_news.csv", index=False)
print("\nСохранено в data/rus_news.csv")

# --- График 1: распределение классов ---
plt.figure(figsize=(10, 5))
sns.countplot(y=df["labels"], order=df["labels"].value_counts().index)
plt.title("Распределение классов в Rus News Classifier")
plt.xlabel("Количество")
plt.ylabel("Класс")
plt.tight_layout()
plt.savefig("report_assets/eda_class_distribution.png")
plt.close()

# --- График 2: распределение длин ---
plt.figure(figsize=(10, 5))
sns.histplot(df["char_len"], bins=60, kde=True)
plt.title("Распределение длины текстов (символы)")
plt.xlabel("Длина (символы)")
plt.tight_layout()
plt.savefig("report_assets/eda_length_distribution.png")
plt.close()

# --- График 3: длина по классам ---
plt.figure(figsize=(12, 5))
sns.boxplot(x="labels", y="char_len", data=df)
plt.xticks(rotation=45, ha="right")
plt.title("Длина текстов по классам")
plt.tight_layout()
plt.savefig("report_assets/eda_length_by_class.png")
plt.close()

print("EDA-графики сохранены в report_assets/")