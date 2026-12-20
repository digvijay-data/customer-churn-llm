import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Tests run fully offline: TF-IDF embeddings, no LLM key, index built in a temp folder.
os.environ["EMBEDDING_BACKEND"] = "tfidf"
os.environ["GROQ_API_KEY"] = ""


import pytest  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _isolated_index(tmp_path_factory):
    from src import config
    from src.rag_chain import get_vector_store

    config.VECTORSTORE_DIR = tmp_path_factory.mktemp("vectorstore")
    config.GROQ_API_KEY = ""
    config.EMBEDDING_BACKEND = "tfidf"
    get_vector_store.cache_clear()
    yield
