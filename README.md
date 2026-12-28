# Классификация новостей по семантической близости текстов

Лабораторная работа № 3, вариант 2. Русскоязычные новости классифицируются по 11 темам на основе эмбеддингов предобученной модели Qwen3-Embedding-0.6B. Сама модель не дообучается.
Выполнили студенты группы 434 Инякина М. А., Корзинин М. А.

В работе:

- проведён разведочный анализ датасета;
- реализована классификация по центроидам классов и методом k ближайших соседей (kNN);
- исследовано влияние числа соседей k и размерности эмбеддингов;
- выполнено сравнение с логистической регрессией и анализ ошибок.

**Лучший результат:** kNN при k = 7, Accuracy 0.743, F1 macro 0.758.

## Датасет

[Rus News Classifier](https://huggingface.co/datasets/data-silence/rus_news_classifier), загружается автоматически при запуске `eda_rus_news.py`.

| Показатель | Значение |
| --- | --- |
| Всего записей | 71 913 (train 57 530, test 14 383) |
| Медианная длина текста | 1156 символов, около 174 слов |
| Дубликаты | 496, удаляются перед расчётом эмбеддингов |
| Пропуски | нет |

Классы: `0` climate, `1` conflicts, `2` culture, `3` economy, `4` gloss, `5` health, `6` politics, `7` science, `8` society, `9` sports, `10` travel.

![Распределение классов](report_assets/eda_class_distribution.png)

Эмбеддинги рассчитаны на CPU, поэтому для экспериментов взята стратифицированная подвыборка: 1200 текстов для обучения и 300 для теста. Разведочный анализ выполнен на полном датасете.

## Структура проекта

```text
├── eda_rus_news.py            # загрузка датасета и разведочный анализ
├── build_embeddings.py        # удаление дублей, подвыборка, расчёт эмбеддингов
├── similarity_classifiers.py  # центроиды, kNN, размерность, логистическая регрессия
├── error_analysis.py          # примеры ошибок kNN (k = 7)
├── features/                  # готовые эмбеддинги и метки (.npy)
├── report_assets/             # графики, метрики, примеры ошибок
└── data/                      # CSV с датасетом, создаётся при запуске, в git не хранится
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch "transformers>=4.56" datasets scikit-learn pandas numpy matplotlib seaborn
```

## Запуск

Команды выполняются из корня проекта.

**Быстрый вариант.** Эмбеддинги уже лежат в `features/`, поэтому метрики и графики можно получить сразу:

```bash
python similarity_classifiers.py
```

**Полный вариант.** Все этапы с начала, включая загрузку датасета и модели:

```bash
python eda_rus_news.py
python build_embeddings.py
python similarity_classifiers.py
python error_analysis.py
```

Расчёт эмбеддингов на CPU занимает заметное время. Размер подвыборки задаётся константами `TRAIN_SUBSET` и `TEST_SUBSET` в `build_embeddings.py`.

## Методы

| Метод | Как работает |
| --- | --- |
| Центроиды | вектор класса равен среднему его обучающих векторов; текст получает класс ближайшего центроида |
| kNN | голосование k ближайших текстов по косинусному расстоянию, k = 1, 3, 5, 7, 11, 15, 21, 31 |
| Логистическая регрессия | базовый метод для сравнения, C = 1.0, max_iter = 2000 |

Параметры эмбеддингов: до 96 токенов, mean pooling, L2-нормализация, размерность 1024, bfloat16, `random_state = 42`.

Модель поддерживает Matryoshka Representation Learning (MRL), поэтому размерность уменьшается простым отсечением координат с повторной нормализацией.

## Результаты

### Сравнение методов (размерность 1024)

| Метод | Accuracy | Precision macro | Recall macro | F1 macro |
| --- | --- | --- | --- | --- |
| Центроиды | 0.7167 | 0.7361 | 0.7348 | 0.7252 |
| **kNN, k = 7** | **0.7433** | **0.7845** | **0.7607** | **0.7578** |
| Логистическая регрессия | 0.7100 | 0.7603 | 0.7108 | 0.7174 |

### Влияние числа соседей

| k | 1 | 3 | 5 | 7 | 11 | 15 | 21 | 31 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 macro | 0.7097 | 0.7164 | 0.7430 | **0.7578** | 0.7333 | 0.7380 | 0.7277 | 0.7169 |

![Качество kNN в зависимости от k](report_assets/knn_vs_k.png)

### Влияние размерности эмбеддингов (F1 macro)

| Размерность | 32 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| Центроиды | 0.6181 | 0.6484 | 0.6760 | 0.6846 | 0.7218 | **0.7252** |
| kNN, k = 7 | 0.6553 | 0.6921 | 0.7402 | 0.7169 | 0.7361 | **0.7578** |

![Качество в зависимости от размерности](report_assets/dim_vs_f1.png)

### Матрица ошибок логистической регрессии

![Матрица ошибок](report_assets/confusion_matrix_lr.png)

Все метрики сохранены в [`report_assets/similarity_results.json`](report_assets/similarity_results.json).

## Выводы

- Лучшие метрики у kNN при k = 7, но на 300 тестовых текстах его преимущество статистически не значимо (критерий Макнемара, p ≈ 0.3).
- Слишком малое k чувствительно к шуму, слишком большое размывает границы классов.
- При сокращении вектора с 1024 до 32 координат F1 падает примерно на 0.10. Для kNN удачный компромисс – 128 координат: векторы в 8 раз короче, а F1 ниже на 0.018.
- Лучше всего распознаётся класс sports (F1 = 0.96), хуже всего – society и gloss, темы которых пересекаются с другими.

## Ограничения

- Использовано около 2 % датасета, тексты обрезаны до 96 токенов.
- Значение k выбрано по тестовой выборке, отдельной валидационной нет.

## Источники

1. Zhang Y. et al. [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176), 2025.
2. [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), карточка модели.
3. Kusupati A. et al. [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147), NeurIPS 2022.
4. Manning C. D., Raghavan P., Schütze H. [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/vector-space-classification-1.html), 2008.
5. Cover T. M., Hart P. E. [Nearest neighbor pattern classification](https://doi.org/10.1109/TIT.1967.1053964), 1967.
6. scikit-learn: [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html), [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
7. [Rus News Classifier](https://huggingface.co/datasets/data-silence/rus_news_classifier), датасет.
