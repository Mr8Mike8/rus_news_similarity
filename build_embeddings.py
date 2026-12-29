"""
Подготовка данных и расчёт эмбеддингов Qwen3-Embedding-0.6B через transformers.
GPU-режим (CUDA), bfloat16, max_length=256.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split

DATA_PATH = "data/rus_news.csv"
FEAT_DIR = "features"
os.makedirs(FEAT_DIR, exist_ok=True)

TRAIN_SUBSET = 8000
TEST_SUBSET = 2000
MAX_LENGTH = 256
BATCH_SIZE = 32

assert torch.cuda.is_available(), "CUDA недоступна! Проверь установку PyTorch с CUDA."
device = torch.device("cuda")
print(f"Устройство: {device} ({torch.cuda.get_device_name(0)})")

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates(subset=["news"]).reset_index(drop=True)
df.to_csv("data/rus_news_clean.csv", index=False)

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

if TRAIN_SUBSET and len(train_df) > TRAIN_SUBSET:
    train_df, _ = train_test_split(
        train_df, train_size=TRAIN_SUBSET, stratify=train_df["labels"], random_state=42
    )
if TEST_SUBSET and len(test_df) > TEST_SUBSET:
    test_df, _ = train_test_split(
        test_df, train_size=TEST_SUBSET, stratify=test_df["labels"], random_state=42
    )

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)
print(f"Train: {len(train_df)}, Test: {len(test_df)}")

print("\nЗагружаем токенизатор и модель...")
model_name = "Qwen/Qwen3-Embedding-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16)
model.to(device)
model.eval()

def mean_pooling(last_hidden_state, attention_mask):
    token_embeddings = last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

@torch.no_grad()
def encode(texts, batch_size=BATCH_SIZE):
    all_embs = []
    n = len(texts)
    t0 = time.time()
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        out = model(**enc)
        emb = mean_pooling(out.last_hidden_state, enc["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        all_embs.append(emb.cpu().float().numpy())

        if (i // batch_size) % 10 == 0:
            done = i + len(batch)
            elapsed = time.time() - t0
            speed = done / elapsed if elapsed > 0 else 0
            print(f"  {done}/{n} ({speed:.1f} текстов/с)")

    return np.vstack(all_embs)

print("\nКодируем train...")
train_emb = encode(train_df["news"].tolist())

print("\nКодируем test...")
test_emb = encode(test_df["news"].tolist())

print(f"\nФорма train_emb: {train_emb.shape}")
print(f"Форма test_emb:  {test_emb.shape}")

np.save(os.path.join(FEAT_DIR, "train_embeddings.npy"), train_emb.astype(np.float32))
np.save(os.path.join(FEAT_DIR, "train_labels.npy"), train_df["labels"].values.astype(np.int64))
np.save(os.path.join(FEAT_DIR, "test_embeddings.npy"), test_emb.astype(np.float32))
np.save(os.path.join(FEAT_DIR, "test_labels.npy"), test_df["labels"].values.astype(np.int64))

print("\nГотово. Эмбеддинги сохранены в features/")