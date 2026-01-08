# Суммаризация отзывов на товары

Демо‑проект для **суммаризации набора отзывов по объекту** (товар/фильм/услуга) с двумя подходами:
- **Extractive TextRank (TF‑IDF + PageRank)** — выбирает самые релевантные предложения из текста.
- **HF Abstractive** на базе `sshleifer/distilbart-cnn-12-6` — генерирует компактную, связную cуммаризацию.

Дополнительно в пайплайн встроен **sentiment analysis**:
- **fine‑tuning `prajjwal1/bert-mini` на датасете `amazon_polarity`**
- использование полученного чекпоинта для:
  - генерации **pros / cons** (по предложениям с высокой позитивной/негативной вероятностью),
  - оценки **общей тональности** итогового summary.

---

## 1) Эксперимент и итоговый пайплайн

### 1.1 Что делаем
Цель: по пачке отзывов/фраз построить:
- короткое summary
- ключевые темы `topics` и цитаты из текста, которые доказывают корректность приведенных тем
- **pros/cons** и **общую тональность summary** с помощью дообученной BERT‑модели

### 1.2 Архитектура решения (high‑level)

**Вход:** текст (обычно — конкатенация предложений/отзывов)  
**Выход:** JSON со структурированным результатом

**Шаги пайплайна (`review_summarizer/pipeline.py`):**
1. **Sentence split + trim**
   - `split_sentences()` → предложения  
   - ограничения: `max_sentences`, `max_sentence_chars`
2. **Topic bucketing (легкий topic modeling)**
   - `TF‑IDF` векторы по предложениям
   - `KMeans` кластеризация (число кластеров ~ `sqrt(n)` и ограничено `n_topics`)
   - для каждого кластера выбираются top‑термины (`top_topic_terms`)
3. **Evidence**
   - по каждому кластеру выбираются 1–2 “сильных” предложения (сейчас — самые длинные, как простая устойчивая эвристика)
4. **Summarization**
   - `textrank`: граф сходства предложений (TF‑IDF cosine) → PageRank → top‑N предложений
   - `hf`: `transformers.pipeline("summarization")` на `sshleifer/distilbart-cnn-12-6`
     - используется chunking по словам, чтобы не падать на длинных входахы
5. **Sentiment analysis (опционально)**
   - если включён `SentimentConfig.enabled=True`, загружается локальный чекпоинт классификатора тональности
   - каждое предложение получает `P(positive)`
   - **pros** = top‑предложения с высоким `P(positive)`  
     **cons** = top‑предложения с низким `P(positive)`
   - `summary_sentiment` считается по `short_summary`

### 1.3 Fine‑tuning BERT‑mini на тональность
В `notebooks/02_train_sentiment_model.ipynb` реализовано обучение:
- **Base model:** `prajjwal1/bert-mini` (маленький и быстрый BERT)
- **Dataset:** `amazon_polarity` (взято с Hugging Face Datasets)
- **Задача:** binary классификация (positive/negative)
- **Результат:** чекпоинт сохраняется в папку вида:
  - `bert-mini-amazon-polarity/checkpoint-2346/`

> **Ссылка на чекпоинт (обязательно скачать или использовать свой, чтобы пайплайн работал)**: https://disk.360.yandex.ru/d/awbsR4sl57UR_g

---

## 2) Данные

### 2.1 Opinosis (суммаризация)
Используется датасет **Opinosis** (UCI / оригинальная разметка):
- для каждого “topic/item” есть:
  - набор предложений‑фраз из отзывов (`review_sents`)
  - несколько “gold summaries” (`gold_summaries`) — эталонные короткие выжимки

После подготовки строится таблица `data/processed/opinosis_items.csv`:
- `item_id` — идентификатор объекта
- `title` — название топика (например, `camera`, `hotel`, ...)
- `text` — все предложения, склеенные в один вход (ограничение `max_sents_per_item`)
- `gold_summaries` — эталонные summary (склеены разделителем ` ||| `)
- `n_sents` — сколько предложений вошло

### 2.2 Amazon Polarity (тональность)
Для обучения сентимент‑модели используется `amazon_polarity` (Hugging Face):
- поля:
  - `content` — текст (контент отзыва)
  - `label` — бинарная метка (pos/neg)

---

## 3) Установка и запуск

### 3.1 Установка
```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

> Требуется Python **>= 3.10**.

### 3.2 Скачивание и подготовка Opinosis
1) Скачать исходные данные:
```bash
python -m scripts.download_datasets --dataset opinosis
```

2) Построить “item corpus” (CSV):
```bash
python -m scripts.build_corpus --dataset opinosis --max_sents_per_item 500
```

### 3.3 Запуск пайплайна как CLI
Суммаризировать конкретный item (без sentiment):
```bash
python -m scripts.run_summarize --dataset opinosis --item_id 0 --method hf
python -m scripts.run_summarize --dataset opinosis --item_id 0 --method textrank
```

Включить sentiment (указать путь к чекпоинту):
```bash
python -m scripts.run_summarize --dataset opinosis --item_id 0 --method hf \
  --path_to_sentiment_model bert-mini-amazon-polarity/checkpoint-2346 --sentiment_device cpu
```

Результат сохраняется в `outputs/` (или в `--out`).

### 3.4 Оценка качества (ROUGE + BERTScore)
```bash
python -m scripts.evaluate --method textrank --metrics both --max_items 51
python -m scripts.evaluate --method hf       --metrics both --max_items 51
```

### 3.5 Запуск API (FastAPI + Uvicorn)
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Проверка:
- `GET /health`
- `GET /datasets/opinosis/items?limit=20&offset=0`
- `GET /datasets/opinosis/items/{item_id}/summary?method=hf`
- `POST /summarize`

**Sentiment через API:**
- GET:
  - `sentiment_enabled=true`
  - `path_to_sentiment_model=...`
  - `sentiment_device=cpu|cuda`
- POST `/summarize`:
```json
{
  "text": "...",
  "title": "",
  "method": "hf",
  "sentiment_enabled": true,
  "path_to_sentiment_model": "bert-mini-amazon-polarity/checkpoint-2346",
  "sentiment_device": "cpu"
}
```

### 3.6 Запуск UI (Streamlit)
В отдельном терминале (при запущенном API):
```bash
streamlit run ui/app.py
```

В UI можно:
- выбрать item из Opinosis и получить структурированный JSON
- вставить произвольный текст и получить summary + sentiment

---

## 4) Интерпретация результатов и метрик

Ниже — агрегированные метрики на Opinosis (mean по 51 item), которые вы получили:

### TextRank metrics
**ROUGE (F1):**
- ROUGE‑1: **0.3381**
- ROUGE‑2: **0.1303**
- ROUGE‑L: **0.2753**

**BERTScore:**
- Precision: **0.2806**
- Recall: **0.4818**
- F1: **0.3787**

### HF metrics
**ROUGE (F1):**
- ROUGE‑1: **0.2694**
- ROUGE‑2: **0.0779**
- ROUGE‑L: **0.2022**

**BERTScore:**
- Precision: **0.1468**
- Recall: **0.4666**
- F1: **0.3018**

При этом визуально **BART summary выглядит лучше**, чем TextRank.

### Почему так?

**(A) ROUGE сильно любит копирование н‑грамм.**  
TextRank — extractive: он **берёт предложения из исходного текста**.  
Gold summary в Opinosis часто построен из **слов и фраз, встречающихся в исходных review‑предложениях**.  
→ совпадений по n‑граммам больше → ROUGE выше.

HF‑модель — abstractive: она **перефразирует**, сглаживает, сокращает, меняет формулировки.  
→ смысл может быть лучше для человека, но n‑граммы не совпадают → ROUGE падает.

**(B) BERTScore тоже может штрафовать за обобщения.**  
BERTScore измеряет семантическое соответствие на уровне токенов/контекстов, но:
- если HF summary становится **слишком общим** и теряет **аспектные слова**,
  то семантическое выравнивание с эталоном ухудшается;
- TextRank же вытаскивает предложения с “аспектными” терминами → BERTScore может быть выше.

**(C) Доменный сдвиг для HF‑модели.**  
`sshleifer/distilbart-cnn-12-6` обучалась на **новостях** (CNN/DailyMail).
Отзывы отличаются: больше эмоций, аспектов, повторов, разговорных конструкций.

**(D) Малый размер теста.**  
Opinosis маленький (всего 51 item)

---

## Структура проекта

```
.
├── api/                 # FastAPI
│   └── app.py
├── ui/                  # Streamlit UI
│   └── app.py
├── scripts/             # CLI-скрипты
│   ├── download_datasets.py
│   ├── build_corpus.py
│   ├── run_summarize.py
│   └── evaluate.py
├── notebooks/
│   ├── 01_eda_opinosis.ipynb
│   └── 02_train_sentiment_model.ipynb
├── src/review_summarizer/
│   ├── data.py
│   ├── pipeline.py
│   ├── evaluation.py
│   └── summarizers/
│       ├── extractive_textrank.py
│       └── hf_abstractive.py
├── data/
│   ├── raw/
│   └── processed/
└── outputs/
```

---

## Примечания и дальнейшие улучшения
- Улучшить extractive метод: заменить TF‑IDF similarity на **BERT‑эмбеддинги** предложений.
- Для HF‑summarizer сделать **domain fine‑tuning на review‑summary парах** (например, Amazon Fine Food Reviews).
- Сделать **кэширование моделей в API**, чтобы не грузить модель на каждый запрос.