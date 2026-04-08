# 🔍 Retrieval System with Embeddings & Reranking

## 📌 Overview

This project implements a semantic retrieval system using:

* Sentence embeddings (`all-MiniLM-L6-v2`)
* Reranking model (`BAAI/bge-reranker-base`)
* FastAPI inference server
* Integration with Weaviate

It provides endpoints for:

* Vectorization for Weaviate
* Document reranking

---

## 🧱 Project Structure

```
retrieval-system/
├── app/
│   └── main.py                 # FastAPI inference server
├── notebooks/
│   └── weaviate_connection.ipynb
├── data/
│   └── data.joblib
├── models/                     # (not included in repo)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone repository

```bash
git clone https://github.com/yourusername/retrieval-system.git
cd retrieval-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🤖 Models

Download models manually or via HuggingFace:

* `sentence-transformers/all-MiniLM-L6-v2`
* `BAAI/bge-reranker-base`

Place them in:

```
models/
├── allMiniLM/all-MiniLM-L6-v2
└── reranker/models--BAAI--bge-reranker-base
```

---

## 🚀 Running the API

```bash
uvicorn app.main:app --reload
```

Server will be available at:

```
http://localhost:8000
```

---

## 📡 Endpoints

### Weaviate vectorization

```
POST /vectors
```

### Reranking

```
POST /rerank
```

---

## 🧪 Notebook

`notebooks/weaviate_connection.ipynb` demonstrates:

* connection with Weaviate
* retrieval workflow

---

## 🧠 Tech Stack

* Python
* FastAPI
* Sentence Transformers
* Weaviate
* HuggingFace models

---

## 📄 Note

* Models and data are excluded from the repository due to size

