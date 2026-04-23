import uvicorn
from api import app, db, ollama
from demo_data import load_demo


@app.on_event("startup")
def startup():
    load_demo(db)

def main():
    # Load the 20 pre-crafted demo vectors
    load_demo(db)

    # Check Ollama availability at startup
    ollama_up = ollama.is_available()

    print("=== VectorDB Python Engine ===")
    print("http://localhost:8080")
    print(f"{db.size()} demo vectors | {db.dims} dims | HNSW+KD-Tree+BruteForce")
    print(f"Ollama: {'ONLINE' if ollama_up else 'OFFLINE (run: ollama serve)'}")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}")
        print(f"  gen model:   {ollama.gen_model}")
    print()

    # Start the FastAPI server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080,
        log_level="info"
    )


if __name__ == "__main__":
    main()