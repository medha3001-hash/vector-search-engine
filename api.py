# api.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from models import DIMS
from vector_db import VectorDB
from document_db import DocumentDB
from ollama_client import OllamaClient

# ── APP SETUP ────────────────────────────────────────────────────────

app = FastAPI(title="VectorDB Python", version="1.0.0")

# Allow browser requests from any origin (same as C++ CORS headers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── SHARED STATE ─────────────────────────────────────────────────────
# These are created once when the server starts and shared
# across all requests (same as C++ globals in main())

db     = VectorDB(dims=DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()

# ── REQUEST/RESPONSE MODELS ──────────────────────────────────────────
# Pydantic models define the shape of JSON bodies
# FastAPI auto-validates incoming requests against these

class InsertRequest(BaseModel):
    metadata: str
    category: str
    embedding: list[float]

class DocInsertRequest(BaseModel):
    title: str
    text: str

class AskRequest(BaseModel):
    question: str
    k: int = 3


# ════════════════════════════════════════════════════════════════════
#  DEMO VECTOR ENDPOINTS
# ════════════════════════════════════════════════════════════════════

@app.get("/search")
def search(v: str, k: int = 5,
           metric: str = "cosine",
           algo: str = "hnsw"):
    """
    K-nearest neighbor search on demo vectors.

    Query params:
      v      = comma-separated float vector e.g. "0.9,0.8,0.1,..."
      k      = number of results (default 5)
      metric = cosine | euclidean | manhattan
      algo   = hnsw | kdtree | brute
    """
    # Parse the vector string "0.9,0.8,..." → [0.9, 0.8, ...]
    try:
        query = [float(x) for x in v.split(",")]
    except ValueError:
        raise HTTPException(400, "Invalid vector format")

    if len(query) != DIMS:
        raise HTTPException(400, f"Vector must be {DIMS}-dimensional")

    result = db.search(query, k, metric, algo)

    return {
        "results": [
            {
                "id":        hit.id,
                "metadata":  hit.metadata,
                "category":  hit.category,
                "distance":  round(hit.distance, 6),
                "embedding": hit.emb
            }
            for hit in result.hits
        ],
        "latencyUs": result.latency_us,
        "algo":      result.algo,
        "metric":    result.metric
    }


@app.post("/insert")
def insert(req: InsertRequest):
    """Insert a new demo vector."""
    if len(req.embedding) != DIMS:
        raise HTTPException(400, f"Embedding must be {DIMS}-dimensional")

    item_id = db.insert(req.metadata, req.category, req.embedding)
    return {"id": item_id}


@app.delete("/delete/{item_id}")
def delete(item_id: int):
    """Delete a demo vector by ID."""
    ok = db.remove(item_id)
    return {"ok": ok}


@app.get("/items")
def list_items():
    """List all demo vectors."""
    return [
        {
            "id":        v.id,
            "metadata":  v.metadata,
            "category":  v.category,
            "embedding": v.emb
        }
        for v in db.all_items()
    ]


@app.get("/benchmark")
def benchmark(v: str, k: int = 5, metric: str = "cosine"):
    """Run all 3 algorithms and return their timing comparison."""
    try:
        query = [float(x) for x in v.split(",")]
    except ValueError:
        raise HTTPException(400, "Invalid vector format")

    if len(query) != DIMS:
        raise HTTPException(400, f"Vector must be {DIMS}-dimensional")

    result = db.benchmark(query, k, metric)
    return {
        "bruteforceUs": result.brute_us,
        "kdtreeUs":     result.kd_us,
        "hnswUs":       result.hnsw_us,
        "itemCount":    result.n
    }


@app.get("/hnsw-info")
def hnsw_info():
    """Return HNSW graph structure and layer statistics."""
    return db.hnsw_info()


@app.get("/stats")
def stats():
    """Return database statistics."""
    return {
        "demo_vectors": db.size(),
        "documents":    doc_db.size(),
        "dims":         DIMS,
        "ollama_online": ollama.is_available()
    }


# ════════════════════════════════════════════════════════════════════
#  DOCUMENT & RAG ENDPOINTS
# ════════════════════════════════════════════════════════════════════

@app.post("/doc/insert")
def doc_insert(req: DocInsertRequest):
    """
    Embed a document with Ollama and store it.

    Long documents are automatically split into overlapping chunks
    of ~250 words so each chunk fits in the embedding context window.
    """
    if not ollama.is_available():
        raise HTTPException(503, "Ollama is offline. Run: ollama serve")

    # Split long documents into overlapping 250-word chunks
    chunks = _chunk_text(req.text, chunk_size=250, overlap=50)

    inserted_ids = []
    for chunk in chunks:
        emb = ollama.embed(chunk)
        if not emb:
            raise HTTPException(500, "Embedding failed — is nomic-embed-text installed?")

        chunk_id = doc_db.insert(req.title, chunk, emb)
        inserted_ids.append(chunk_id)

    return {
        "ids":         inserted_ids,
        "chunks":      len(chunks),
        "embed_dims":  len(emb) if inserted_ids else 0
    }


@app.get("/doc/list")
def doc_list():
    """List all stored document chunks."""
    return [
        {
            "id":    item.id,
            "title": item.title,
            "text":  item.text[:200] + "..." if len(item.text) > 200 else item.text
        }
        for item in doc_db.all_items()
    ]


@app.delete("/doc/delete/{item_id}")
def doc_delete(item_id: int):
    """Delete a document chunk by ID."""
    ok = doc_db.remove(item_id)
    return {"ok": ok}


@app.post("/doc/ask")
def doc_ask(req: AskRequest):
    """
    RAG Pipeline — the full retrieval-augmented generation flow:

    1. Embed the question (768D vector)
    2. Search DocumentDB for top-k similar chunks
    3. Build a context-grounded prompt
    4. Send to llama3.2 → get answer
    5. Return answer + which chunks were used
    """
    if not ollama.is_available():
        raise HTTPException(503, "Ollama is offline. Run: ollama serve")

    if doc_db.size() == 0:
        raise HTTPException(400, "No documents stored. Add documents first.")

    # Step 1: embed the question
    q_emb = ollama.embed(req.question)
    if not q_emb:
        raise HTTPException(500, "Failed to embed question")

    # Step 2: find most similar document chunks
    hits = doc_db.search(q_emb, req.k)

    if not hits:
        return {
            "answer":  "I couldn't find relevant information in your documents.",
            "context": []
        }

    # Step 3: build the RAG prompt
    context_text = "\n\n".join(
        f"[{i+1}] {item.text}"
        for i, (_, item) in enumerate(hits)
    )

    prompt = f"""You are a helpful assistant. Answer the question using ONLY 
the context provided below. If the answer is not in the context, say so.

Context:
{context_text}

Question: {req.question}

Answer:"""

    # Step 4: generate answer with LLM
    answer = ollama.generate(prompt)

    # Step 5: return answer + context chunks used
    return {
        "answer": answer,
        "context": [
            {
                "id":       item.id,
                "title":    item.title,
                "text":     item.text[:300],
                "distance": round(dist, 4)
            }
            for dist, item in hits
        ]
    }


@app.get("/status")
def status():
    """Check Ollama status and model availability."""
    online = ollama.is_available()
    return {
        "ollama_online":  online,
        "embed_model":    ollama.embed_model,
        "gen_model":      ollama.gen_model,
        "document_count": doc_db.size()
    }


# ════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════

def _chunk_text(text: str, chunk_size: int = 250,
                overlap: int = 50) -> list[str]:
    """
    Split long text into overlapping word chunks.

    Why overlapping? So that sentences at chunk boundaries
    aren't cut off — each chunk shares 50 words with the next.

    Example with chunk_size=5, overlap=2:
      "a b c d e f g h" → ["a b c d e", "d e f g h"]
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]   # short enough — no splitting needed

    chunks = []
    start  = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap   # advance with overlap

    return chunks