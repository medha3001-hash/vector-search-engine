# 🚀 medh.ai — Vector Search Engine

A **full-stack vector database and semantic search engine** built from scratch using Python.  
Implements advanced similarity search algorithms and provides an interactive UI for visualization.

🌐Live Demo Link: https://unpaired-status-semifinal.ngrok-free.dev

---

## 🧠 Overview

This project demonstrates how modern AI search systems work internally by building:

- A **Vector Database** from scratch  
- Multiple **Nearest Neighbor Search Algorithms**  
- A **FastAPI backend** with REST APIs  
- A **visual frontend** for exploring high-dimensional data  
- An optional **RAG (Retrieval-Augmented Generation)** pipeline  

---

## ✨ Features

- 🔍 **Semantic Search Engine**
  - Find similar items using vector embeddings

- ⚡ **Multiple Algorithms**
  - HNSW (Hierarchical Navigable Small World)
  - KD-Tree
  - Brute Force

- 📏 **Distance Metrics**
  - Cosine Similarity
  - Euclidean Distance
  - Manhattan Distance

- 🌐 **REST API (FastAPI)**
  - Insert, search, and query vectors

- 📊 **Visualization**
  - PCA-based 2D projection of vectors
  - Interactive search graph

- 🤖 **RAG Pipeline (Optional)**
  - Uses local LLM (Ollama) for context-aware answers

---

## 🏗️ Architecture

Frontend (HTML/CSS/JS)  
⬇  
FastAPI Backend  
⬇  
Vector Database (HNSW / KD-Tree / Brute)  
⬇  
Distance Metrics + Embeddings  
⬇  
(Optional) LLM via Ollama  

---

## ⚙️ Tech Stack

- **Backend:** Python, FastAPI, Uvicorn  
- **Frontend:** HTML, CSS, JavaScript  
- **Algorithms:** HNSW, KD-Tree  
- **Libraries:** NumPy, Requests  
- **AI (Optional):** Ollama (LLM + embeddings)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/vectordb-engine.git
cd vectordb-engine
```

---

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3. Install dependencies

```bash
python -m pip install fastapi uvicorn numpy requests
```

---

### 4. Run backend

```bash
python -m uvicorn main:app --reload --port 8080
```

---

### 5. Run frontend

```bash
python3 -m http.server 5500
```

Open in browser:

👉 http://localhost:5500/index.html

---

## 🤖 Optional: Enable RAG (AI)

Install Ollama:

👉 https://ollama.com

Run:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

---

## 📸 Demo

_Add screenshots or screen recording here_

---

## 📌 Key Learnings

- Implemented **vector similarity search from scratch**
- Understood **approximate nearest neighbor algorithms (HNSW)**
- Built **end-to-end system (frontend + backend + algorithms)**
- Learned how **RAG pipelines integrate with vector databases**

---

## ⚠️ Notes

- Demo data uses **synthetic embeddings**, so results may not always be semantically accurate  
- RAG requires a local LLM (Ollama) to be running  

---

## 💡 Future Improvements

- Use real embedding models (OpenAI / HuggingFace)  
- Deploy as a web application  
- Add authentication & persistence  
- Improve UI interactions  

---

## 👩‍💻 Author

**Medha Bhardwaj**

---

## ⭐ If you like this project

Give it a star ⭐
