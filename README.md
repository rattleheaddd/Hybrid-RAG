# rag_cv

[English](#english) · [Русский](#русский)

## English

A local retrieval-augmented generation (RAG) system that answers questions about PDFs and cites the source pages. Built in Python without LangChain or LlamaIndex. All models run locally.

### Results

BGE reranking improved Evidence Hit Rate@1 from **60.7% to 82.1%** and Page MRR@5 from **0.792 to 0.955**.

| Metric | Hybrid @1 | Hybrid + BGE @1 | Hybrid @5 | Hybrid + BGE @5 |
|---|---:|---:|---:|---:|
| Evidence Recall | 0.370 | **0.459** | 0.661 | **0.773** |
| Evidence MRR | 0.607 | **0.821** | 0.751 | **0.887** |
| Evidence Hit Rate | 0.607 | **0.821** | 0.964 | 0.964 |
| Page Recall | 0.402 | **0.525** | 0.799 | **0.886** |
| Page MRR | 0.679 | **0.929** | 0.792 | **0.955** |
| Page Hit Rate | 0.679 | **0.929** | 0.964 | **1.000** |

The evaluation used a research paper on Document AI and included the 28 of 30 questions that the paper answered in full. **Evidence** metrics check whether the retrieved chunks contain the annotated text passages. **Page** metrics check whether the system retrieved the relevant pages. The evaluation covered retrieval only. Answer quality was not measured.

### Architecture

```mermaid
flowchart TD
    A[PDF] --> B[Text cleaning and chunking]
    B --> C[E5 embeddings]
    C --> D[(PostgreSQL + pgvector)]

    Q[Question] --> S[Semantic search, top-20]
    Q --> L[BM25, top-20]
    D --> S
    D --> L

    S --> R[Reciprocal Rank Fusion]
    L --> R
    R --> K[Cross-Encoder, top-5]
    K --> M[Qwen3 via Ollama]
    Q --> M
    M --> N[Answer with citations]
```

| Component | Implementation |
|---|---|
| Text extraction | PyMuPDF, Lingua, pySBD |
| Chunking | 256 tokens per chunk with up to 50 tokens of overlap, respecting headings and sentence boundaries |
| Embeddings | `intfloat/multilingual-e5-small`, 384 dimensions |
| Vector search | PostgreSQL + pgvector, cosine distance |
| Lexical search | BM25Okapi |
| Rank fusion | Reciprocal Rank Fusion, k = 60 |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| LLM | `qwen3:4b-instruct` via Ollama |

### Getting started

You need Python, a CUDA-capable NVIDIA GPU, Docker and Ollama.

```bash
git clone https://github.com/rattleheaddd/rag_cv.git
cd rag_cv
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Start the database

```bash
docker run -d --name rag-pg -p 127.0.0.1:5433:5432 -e POSTGRES_DB=rag -e POSTGRES_PASSWORD=postgres -v rag-data:/var/lib/postgresql/data pgvector/pgvector:pg16
```

Download the models

```bash
python -c "from transformers import AutoModel, AutoTokenizer; n='intfloat/multilingual-e5-small'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3')"
ollama pull qwen3:4b-instruct
```

Save your PDF as `docs/document.pdf`, then run the following commands.

```bash
python index.py   # Index the document once
python ask.py     # Ask questions. Press Enter on an empty line to exit.
```

### Evaluation

```bash
python main.py         # Rerun retrieval for the evaluation questions
python evaluation.py   # Compute metrics
```

`main.py` overwrites the results in `evaluation_jsons/`. To evaluate a different document, provide your own questions and annotations in `ground_truth.json`.

### Project structure

| File | Purpose |
|---|---|
| `textpreparer.py` | Text extraction and chunking |
| `e5_embedder.py` | Embedding generation |
| `pg_retriever.py` | Vector search with pgvector |
| `semantic_retriever.py` | In-memory vector search |
| `bm25_retriever.py` | Lexical search |
| `hybrid_retriever.py`, `fusion.py` | Hybrid retrieval and rank fusion (RRF) |
| `cross_encoder.py` | Reranking |
| `context.py`, `llm.py` | Context assembly and answer generation |
| `evaluation.py` | Metrics and error analysis |

### Limitations

- The system indexes one document at a time.
- OCR for scanned PDFs is not supported.
- The BM25 index is rebuilt in memory on each run.
- Evidence metrics rely on text matching, so paraphrases do not count as matches.

### Author

Vladimir Ushakov · [GitHub](https://github.com/rattleheaddd)

---

## Русский

[English ↑](#english)

Локальная RAG-система для ответов на вопросы по PDF с цитированием страниц. Написана на Python без LangChain и LlamaIndex, все модели запускаются локально.

### Результаты

Реранкер поднял Evidence Hit Rate@1 с **60.7% до 82.1%**, а Page MRR@5 с **0.792 до 0.955**.

| Метрика | Hybrid @1 | Hybrid + BGE @1 | Hybrid @5 | Hybrid + BGE @5 |
|---|---:|---:|---:|---:|
| Evidence Recall | 0.370 | **0.459** | 0.661 | **0.773** |
| Evidence MRR | 0.607 | **0.821** | 0.751 | **0.887** |
| Evidence Hit Rate | 0.607 | **0.821** | 0.964 | 0.964 |
| Page Recall | 0.402 | **0.525** | 0.799 | **0.886** |
| Page MRR | 0.679 | **0.929** | 0.792 | **0.955** |
| Page Hit Rate | 0.679 | **0.929** | 0.964 | **1.000** |

Оценка на научной статье о Document AI: 28 вопросов с полным ответом в документе (из 30). **Evidence** проверяет, что размеченный фрагмент текста попал в найденные чанки, **Page** — что найдена нужная страница. Оценивается только retrieval, качество генерации не измерялось.

### Архитектура

```mermaid
flowchart TD
    A[PDF] --> B[Очистка и чанкинг]
    B --> C[E5 embeddings]
    C --> D[(PostgreSQL + pgvector)]

    Q[Вопрос] --> S[Семантический поиск, top-20]
    Q --> L[BM25, top-20]
    D --> S
    D --> L

    S --> R[Reciprocal Rank Fusion]
    L --> R
    R --> K[Cross-Encoder, top-5]
    K --> M[Qwen3 через Ollama]
    Q --> M
    M --> N[Ответ с источниками]
```

| Компонент | Решение |
|---|---|
| Извлечение текста | PyMuPDF, Lingua, pySBD |
| Чанкинг | 256 токенов, overlap до 50, с учётом заголовков и границ предложений |
| Эмбеддинги | `intfloat/multilingual-e5-small`, 384 измерения |
| Векторный поиск | PostgreSQL + pgvector, косинусное расстояние |
| Лексический поиск | BM25Okapi |
| Объединение | Reciprocal Rank Fusion, константа 60 |
| Реранкер | `BAAI/bge-reranker-v2-m3` |
| LLM | `qwen3:4b-instruct` через Ollama |

### Запуск

Нужны Python, NVIDIA GPU с CUDA, Docker и Ollama.

```bash
git clone https://github.com/rattleheaddd/rag_cv.git
cd rag_cv
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Linux: source .venv/bin/activate
pip install -r requirements.txt
```

База данных:

```bash
docker run -d --name rag-pg -p 127.0.0.1:5433:5432 -e POSTGRES_DB=rag -e POSTGRES_PASSWORD=postgres -v rag-data:/var/lib/postgresql/data pgvector/pgvector:pg16
```

Модели:

```bash
python -c "from transformers import AutoModel, AutoTokenizer; n='intfloat/multilingual-e5-small'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)"
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3')"
ollama pull qwen3:4b-instruct
```

Положите документ в `docs/document.pdf`, затем:

```bash
python index.py   # индексация, один раз на документ
python ask.py     # вопросы; выход — Enter на пустой строке
```

### Оценка качества

```bash
python main.py         # заново прогнать retrieval по набору вопросов
python evaluation.py   # посчитать метрики
```

`main.py` перезаписывает результаты в `evaluation_jsons/`. Для другого документа нужны свои вопросы и разметка в `ground_truth.json`.

### Структура

| Файл | Назначение |
|---|---|
| `textpreparer.py` | извлечение текста и чанкинг |
| `e5_embedder.py` | эмбеддинги |
| `pg_retriever.py` | векторный поиск через pgvector |
| `semantic_retriever.py` | векторный поиск в памяти |
| `bm25_retriever.py` | лексический поиск |
| `hybrid_retriever.py`, `fusion.py` | гибридный поиск и RRF |
| `cross_encoder.py` | переранжирование |
| `context.py`, `llm.py` | контекст и генерация |
| `evaluation.py` | метрики и анализ ошибок |

### Ограничения

- Одновременно индексируется один документ.
- Нет OCR для сканированных PDF.
- BM25-индекс строится в памяти при каждом запуске.
- Evidence-метрики основаны на текстовом совпадении: перефразированный фрагмент не засчитывается.

### Автор

Владимир Ушаков · [GitHub](https://github.com/rattleheaddd)
