---
title: Semantic Retrieval Engine
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: gradio_app.py
pinned: false
---

# Semantic Retrieval Engine (V2 Basic)


A modern, transparent Information Retrieval (IR) and semantic search system designed to index, chunk, and retrieve documents using classical lexical matching and modern transformer vector embeddings.

The project demonstrates the core engineering mechanics of search engines—from linguistic preprocessing to dense vector representations and cosine similarity ranking—without hiding the retrieval logic behind high-level RAG frameworks.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Evolution from Original Project](#3-evolution-from-original-project)
4. [Current Features](#4-current-features)
5. [Architecture](#5-architecture)
6. [Retrieval Pipeline](#6-retrieval-pipeline)
7. [Embedding Model](#7-embedding-model)
8. [Document Ingestion](#8-document-ingestion)
9. [Chunking Strategy](#9-chunking-strategy)
10. [Semantic Retrieval & Similarity Calculation](#10-semantic-retrieval--similarity-calculation)
11. [Project Structure](#11-project-structure)
12. [Installation & Setup](#12-installation--setup)
13. [Running Locally](#13-running-locally)
14. [Example Queries & Walkthrough](#14-example-queries--walkthrough)
15. [Product Roadmap](#15-product-roadmap)
16. [Future RAG Direction](#16-future-rag-direction)

---

## 1. Project Overview

The **Semantic Retrieval Engine** is a portfolio-grade, document-level search platform built in Python and Flask. It allows users to ingest documents (`.txt` and `.pdf`), automatically split them into coherent chunks with preserved origin metadata, generate dense vector embeddings, and search across the document collection using three distinct retrieval paradigms:

1. **Semantic Retrieval:** Dense vector retrieval comparing query embeddings against document chunk embeddings using cosine similarity.
2. **Exact Keyword Retrieval:** Token-based lexical search matching exact term occurrences.
3. **Linguistic Lemmatized Retrieval:** Part-of-Speech (POS) aware WordNet lemmatization matching root words (e.g., *“managing”* and *“manages”* map to *“manage”*).

---

## 2. Problem Statement

Traditional keyword search fails when users search with concepts, synonyms, or paraphrases rather than exact words (e.g., searching for *"canine digestion"* will miss a document that only mentions *"puppy gastrointestinal health"*).

Conversely, modern AI hype often rushes straight to large language models (LLMs) and complex agent frameworks without understanding the foundational retrieval layer. If retrieval fails, downstream generation fails.

This project solves this by focusing strictly on **transparent, high-precision retrieval**:
- Ingesting multi-page unstructured documents.
- Producing structured, traceable text chunks.
- Computing vector similarities explicitly with linear algebra (dot products and Euclidean norms).
- Returning ranked Top-K candidate chunks with confidence scores and source provenance.

---

## 3. Evolution from Original Project

| Aspect | Original College Demo (V1) | Modernized Engine (V2 Basic) |
| :--- | :--- | :--- |
| **Search Scope** | Single pasted text box / sentence splitting | Multi-document collection ingestion (`.txt`, `.pdf`) |
| **Embedding Model** | Deprecated `bert-base-nli-mean-tokens` | Modern `all-MiniLM-L6-v2` (384-dimensional dense vectors) |
| **Model Lifecycle** | Loaded repeatedly or ad-hoc in script | Thread-safe Singleton loaded once on application startup |
| **Retrieval Mechanics** | Inline sentence loop with fixed threshold | Modular `InMemoryVectorStore` with explicit Top-K cosine ranking |
| **Document Processing** | None (manual copy-paste only) | Automated document loading, normalization, and sliding-window chunking |
| **Architecture** | Monolithic `app.py` script | Modular layered architecture (`nlp/`, `ingestion/`, `retrieval/`, `search/`) |
| **User Interface** | Basic HTML table with high-contrast blue blocks | Minimalist, developer-grade UI with responsive cards, score badges, and metadata inspection |
| **Testing** | Manual text file checks | Comprehensive automated test suite (`tests/test_engine.py`) covering 16 criteria |

---

## 4. Current Features

- **Document Ingestion (`.txt`, `.pdf`):** Fast extraction and text normalization using `pypdf`.
- **Configurable Sliding-Window Chunking:** Character-based chunking with boundary protection to avoid truncating words mid-token.
- **Modern Dense Embeddings:** Integrated `all-MiniLM-L6-v2` producing normalized 384-dimensional vectors.
- **In-Memory Vector Store:** Fast, dependency-free vector index with explicit cosine similarity computation.
- **Top-K Retrieval:** Returns ranked candidate chunks sorted by similarity score.
- **Source & Metadata Provenance:** Each retrieved chunk displays the document name, chunk index, character boundaries, and similarity score.
- **Preserved Lexical Retrieval Modes:** Retains exact token keyword matching and WordNet POS-aware lemmatization.
- **Direct Sentence Mode:** Preserves the ability to test single paragraphs and keyword lists for backward compatibility.
- **Polished Developer UI:** Clean typography, generous whitespace, drag-and-drop file upload, and empty/loading states.
- **Interactive Roadmap Page (`/roadmap`):** Visual timeline detailing completed, planned, and future milestones.
- **Health Check Endpoint (`/api/health`):** JSON endpoint for container and deployment liveness probes.

---

## 5. Architecture

```text
                             User Browser / Client
                                       │
                      ┌────────────────┴────────────────┐
                      │                                 │
           Document Upload (TXT/PDF)            Search Query (Top-K)
                      │                                 │
                      ▼                                 ▼
             [ Ingestion Layer ]                 [ Search Layer ]
             ingestion/loader.py                 search/semantic.py
                      │                          search/keyword.py
                      ▼                          search/lemmatized.py
             [ Chunking Layer ]                         │
             retrieval/chunker.py                       │
                      │                                 │
                      ▼                                 ▼
             [ Embedding Layer ] ──────────────► [ NLP Layer ]
             nlp/embeddings.py                   nlp/embeddings.py
                      │                          nlp/preprocessing.py
                      ▼                                 │
           [ Vector Store Layer ] ◄─────────────────────┘
           retrieval/vector_store.py
           (In-Memory Matrix + Cosine Sim)
                      │
                      ▼
               Top-K Ranked Results
             (Score, Chunk Text, Source)
```

---

## 6. Retrieval Pipeline

1. **Query Input:** User provides a natural language query (e.g., *"digestive health in puppies"*).
2. **Embedding:** The query is encoded into a 384-dimensional vector using `all-MiniLM-L6-v2`.
3. **Matrix Comparison:** The query vector is compared against all indexed chunk vectors via explicit dot product and L2 norm scaling:
   $$\text{Cosine Similarity}(q, d) = \frac{q \cdot d}{\|q\|_2 \|d\|_2}$$
4. **Ranking:** Scores are sorted descending with `np.argsort`.
5. **Top-K Slicing:** The highest-scoring $K$ chunks are formatted with source attribution and rendered to the user.

---

## 7. Embedding Model

We use **`all-MiniLM-L6-v2`** from the Sentence-Transformers ecosystem:

- **Dimensions:** 384
- **Parameters:** ~22.7M (extremely fast CPU inference and low memory footprint ~80MB)
- **Max Sequence Length:** 256 tokens
- **Lifecycle:** Loaded once via a thread-safe Singleton pattern (`EmbeddingEngine`), avoiding redundant model reloads on every web request.
- **Separation of Concerns:** Vector generation is strictly isolated from distance computation.

---

## 8. Document Ingestion

Located in `ingestion/loader.py`:

- **Plain Text (`.txt`):** Reads UTF-8 (with fallback to Latin-1), strips control characters, and standardizes whitespace.
- **PDF Documents (`.pdf`):** Uses `pypdf` to extract text page-by-page, accumulating full content with page count metadata.
- **Safety & Validation:** Validates file extensions, enforces a 16MB file size limit (`MAX_CONTENT_LENGTH`), sanitizes filenames using `secure_filename`, and handles empty documents gracefully.

---

## 9. Chunking Strategy

Located in `retrieval/chunker.py`:

- **Strategy:** Sliding-window character chunking with configurable overlap.
- **Defaults:**
  - `chunk_size = 500` characters
  - `overlap = 50` characters
- **Word Boundary Protection:** If a chunk boundary cuts through a word, the chunker scans backwards for the nearest whitespace to avoid truncating tokens.
- **Preserved Metadata:**
  - `document_id`: Unique identifier for the parent document.
  - `source`: Original filename.
  - `chunk_index`: Zero-based sequential chunk index.
  - `start_char` / `end_char`: Absolute character span within the source document.

---

## 10. Semantic Retrieval & Similarity Calculation

Located in `nlp/embeddings.py` and `retrieval/vector_store.py`:

```python
def compute_cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    norm_query = np.linalg.norm(query)
    norm_docs = np.linalg.norm(docs, axis=1)
    norm_docs = np.where(norm_docs == 0.0, 1e-10, norm_docs)
    dot_products = np.dot(docs, query)
    return dot_products / (norm_docs * norm_query)
```

No vector database daemon or proprietary API is required for V2 Basic. The engine maintains an in-memory NumPy matrix for immediate, transparent nearest-neighbor search.

---

## 11. Project Structure

```text
semantic-search-retrieval-engine/
├── app.py                      # Flask web application & HTTP routes
├── config.py                   # Environment configuration & defaults
├── wsgi.py                     # Production WSGI server entrypoint
├── requirements.txt            # Project dependencies
├── Readme.md                   # System documentation
│
├── ingestion/                  # Document ingestion layer
│   ├── __init__.py
│   └── loader.py               # TXT and PDF loaders & text normalization
│
├── retrieval/                  # Chunking and vector indexing
│   ├── __init__.py
│   ├── chunker.py              # Sliding-window chunker with boundary protection
│   └── vector_store.py         # In-memory vector store & cosine ranking
│
├── nlp/                        # Natural Language Processing & embeddings
│   ├── __init__.py
│   ├── embeddings.py           # all-MiniLM-L6-v2 singleton & cosine similarity
│   └── preprocessing.py        # Text normalization, POS tagging, lemmatizer
│
├── search/                     # Search retrieval strategies
│   ├── __init__.py
│   ├── keyword.py              # Exact token matching (sentence & chunk level)
│   ├── lemmatized.py           # POS-aware root-word matching
│   └── semantic.py             # Vector similarity retrieval pipeline
│
├── static/                     # Frontend assets
│   ├── style.css               # Clean, minimalist, responsive CSS
│   └── script.js               # Drag-and-drop upload & interactive controls
│
├── templates/                  # Jinja2 HTML templates
│   ├── base.html               # Base layout, navigation & flash toasts
│   ├── index.html              # Search interface & document collection manager
│   └── roadmap.html            # Dedicated product roadmap page
│
├── tests/                      # Automated test suite
│   ├── __init__.py
│   └── test_engine.py          # 16 unit and integration test cases
│
└── TestCases/                  # Sample test text & PDF documents
    ├── TestCase1.txt
    ├── TestCase2.txt
    └── sample_puppy_health.pdf
```

---

## 12. Installation & Setup

### Prerequisites

- Python 3.10+ (tested on Python 3.10 to 3.13)
- `pip` package manager

### 1. Clone the repository

```bash
git clone https://github.com/bintibhatt/semantic-search-retrieval-engine.git
cd semantic-search-retrieval-engine
```

### 2. Create a virtual environment

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download required NLTK data

The engine downloads required tokenizers and taggers automatically on first import, or you can run:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('wordnet')"
```

---

## 13. Running Locally

### Development Server

```bash
python app.py
```

The application will start at `http://127.0.0.1:5000`.

### Production WSGI Server (Gunicorn on Linux / macOS)

```bash
gunicorn -w 2 -b 0.0.0.0:5000 wsgi:app
```

### Production WSGI Server (Waitress on Windows)

```bash
pip install waitress
waitress-serve --port=5000 wsgi:app
```

### Health Check

Verify service health and model initialization:

```bash
curl http://127.0.0.1:5000/api/health
```

Expected response:

```json
{
  "engine": "Semantic Retrieval Engine",
  "indexed_documents": 1,
  "model": "all-MiniLM-L6-v2",
  "status": "healthy",
  "total_chunks": 2,
  "version": "2.0-basic"
}
```

---

## 14. Example Queries & Walkthrough

1. Navigate to `http://127.0.0.1:5000`.
2. Click **+ Load Sample Docs** or drag and drop a `.pdf` / `.txt` file into the upload zone.
3. Select **Semantic Search** and choose `Top 3`.
4. Enter the query:
   ```text
   How can probiotics benefit animal digestion?
   ```
5. Click **Search**.
6. The engine encodes your query, scans chunk vectors, and returns ranked results:
   - **Source:** `sample_puppy_health.pdf`
   - **Score:** `0.7842`
   - **Text:** *"Probiotics can support canine digestive health and strengthen puppy immunity."*
   - **Metadata:** Chunk #0, character span 0–77.

---

## 15. Product Roadmap

A dedicated roadmap is accessible directly within the application at `/roadmap`.

### Current — V2 Basic (Live & Complete)
- [x] Modern sentence embeddings (`all-MiniLM-L6-v2`)
- [x] Ingestion for `.txt` and `.pdf` documents
- [x] Sliding-window document chunking with metadata
- [x] In-memory vector store with cosine similarity ranking
- [x] Top-K ranked chunk retrieval
- [x] Preserved keyword and lemmatized search
- [x] Minimalist, developer-grade responsive interface
- [x] Automated test suite covering 16 verification criteria

### Next — V2.1 (Planned)
- [ ] **BM25 Lexical Retrieval:** Probabilistic lexical scoring for precise technical tokens and serial numbers.
- [ ] **Hybrid Search with Reciprocal Rank Fusion (RRF):** Merging BM25 and dense vector rankings.
- [ ] **IR Evaluation Framework:** Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and NDCG scoring.
- [ ] **Sentence-Aware Chunking:** Boundary splitting aligned with semantic sentence terminations.

### Future — V2.2 (Planned RAG Exploration)
- [ ] **Context Window Builder:** Dynamic token-budget assembly of highest-ranked chunks.
- [ ] **LLM Grounding:** Generating syntheses with Google Gemini / OpenAI APIs.
- [ ] **Source Attribution & Citation:** Precise chunk citations linked to generated claims.

### Future — V3 (Enterprise Vision)
- [ ] **Cross-Encoder Re-Rankers:** Two-stage retrieval pipeline.
- [ ] **Persistent Vector Storage:** Pluggable integration with Qdrant, Chroma, or PostgreSQL `pgvector`.
- [ ] **Query Expansion:** Hypothetical Document Embeddings (HyDE).

---

## 16. Future RAG Direction

> **Note on Scope:** Retrieval-Augmented Generation (RAG) is **planned future work (V2.2)** and is **not implemented in V2 Basic**.

In production AI systems, generating text without solid retrieval produces hallucinations. The goal of this repository is to first build a rock-solid, transparent retrieval layer. Once the retrieval engine reliably serves top-ranked, high-relevance chunks with verified provenance, V2.2 will introduce a lightweight context builder and LLM prompt layer to generate grounded, fact-checked answers strictly cited from ingested source material.

---

## Running the Automated Test Suite

To run all 16 automated verification tests:

```bash
python -m unittest tests/test_engine.py -v
```

All tests execute in ~2 seconds against the local model and memory index.

---

## License

This project is licensed under the MIT License.
