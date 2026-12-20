"""Settings, read from environment variables (or a .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE_DIR = Path(os.getenv("KNOWLEDGE_BASE_DIR", ROOT / "knowledge_base"))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", ROOT / "vectorstore"))

# "huggingface" = sentence-transformers/all-MiniLM-L6-v2 (best quality, downloads ~90 MB once)
# "tfidf"       = scikit-learn TF-IDF fitted on the knowledge base (no download, fully offline)
# "auto"        = huggingface if sentence-transformers is installed, otherwise tfidf
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto")
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
TOP_K = 5
# "hybrid" = BM25 keywords + vector search merged with reciprocal rank fusion (default)
# "vector" = FAISS only, "bm25" = keywords only (used by the evaluation to compare)
RETRIEVAL = os.getenv("RETRIEVAL", "hybrid")
# How many earlier turns of the chat are used for follow-up questions
MAX_HISTORY_TURNS = 3
MAX_QUESTION_CHARS = 500

NO_ANSWER = "I don't have enough information in my knowledge base."
