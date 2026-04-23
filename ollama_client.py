# ollama_client.py
import requests


class OllamaClient:
    """
    HTTP client that talks to a locally running Ollama server.

    Ollama runs AI models on your machine and exposes a REST API.
    We use two of its endpoints:
      - /api/embeddings → convert text to a vector (768 numbers)
      - /api/generate   → ask the LLM a question, get a text answer
    """

    def __init__(self,
                 host: str = "127.0.0.1",
                 port: int = 11434):
        self.base_url    = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model   = "llama3.2"

    # ── AVAILABILITY CHECK ───────────────────────────────────────────

    def is_available(self) -> bool:
        """
        Check if Ollama is running and reachable.
        Returns True if online, False if offline.
        """
        try:
            res = requests.get(
                f"{self.base_url}/api/tags",
                timeout=2
            )
            return res.status_code == 200
        except Exception:
            return False

    # ── EMBED ────────────────────────────────────────────────────────

    def embed(self, text: str) -> list[float]:
        """
        Convert text into a 768-dimensional embedding vector.

        Example:
          "binary search tree" → [0.123, -0.456, 0.789, ...]
                                   (768 numbers representing meaning)

        Returns empty list if Ollama is unavailable.
        """
        try:
            res = requests.post(
                f"{self.base_url}/api/embeddings",
                json={
                    "model":  self.embed_model,
                    "prompt": text
                },
                timeout=30
            )
            if res.status_code != 200:
                return []

            data = res.json()
            return data.get("embedding", [])

        except Exception:
            return []

    # ── GENERATE ─────────────────────────────────────────────────────

    def generate(self, prompt: str) -> str:
        """
        Send a prompt to the LLM and get a text response.

        Used in the RAG pipeline:
          prompt = "Context: [chunks]\nQuestion: [user question]"
          returns the LLM's answer as a string.

        Returns an error message string if Ollama is unavailable.
        """
        try:
            res = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model":  self.gen_model,
                    "prompt": prompt,
                    "stream": False        # wait for full response
                },
                timeout=180    # LLMs can be slow — allow 3 minutes
            )
            if res.status_code != 200:
                return "ERROR: Ollama unavailable. Run: ollama serve"

            data = res.json()
            return data.get("response", "No response from model.")

        except requests.exceptions.ConnectionError:
            return "ERROR: Cannot connect to Ollama. Run: ollama serve"
        except requests.exceptions.Timeout:
            return "ERROR: Ollama timed out. The model may be loading."
        except Exception as e:
            return f"ERROR: {str(e)}"