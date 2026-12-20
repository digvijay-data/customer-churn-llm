"""Embedding models: Hugging Face sentence-transformers, or an offline TF-IDF fallback."""

import pickle
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.text import tokens


class TfidfEmbeddings(Embeddings):
    """TF-IDF vectors (word unigrams + bigrams) fitted on the knowledge base itself.

    No model download, deterministic, and good at the exact-keyword questions people ask
    about a project ("What is the ROC-AUC?"). The fitted vocabulary is saved next to the
    FAISS index so queries are embedded the same way.
    """

    FILE = "tfidf.pkl"

    def __init__(self, vectorizer: TfidfVectorizer | None = None):
        self.vectorizer = vectorizer or TfidfVectorizer(
            tokenizer=tokens, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), sublinear_tf=True, norm="l2",
        )

    def fit(self, texts: list[str]) -> "TfidfEmbeddings":
        self.vectorizer.fit(texts)
        return self

    def idf(self, term: str) -> float:
        idx = self.vectorizer.vocabulary_.get(term)
        return float(self.vectorizer.idf_[idx]) if idx is not None else 0.0

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().astype(np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / self.FILE, "wb") as f:
            pickle.dump(self.vectorizer, f)

    @classmethod
    def load(cls, folder: Path) -> "TfidfEmbeddings":
        # Written by src.ingest on this machine, never downloaded.
        with open(folder / cls.FILE, "rb") as f:
            return cls(pickle.load(f))


def resolve_backend(backend: str | None = None) -> str:
    backend = (backend or config.EMBEDDING_BACKEND).lower()
    if backend == "auto":
        return "huggingface" if find_spec("sentence_transformers") else "tfidf"
    if backend not in {"huggingface", "tfidf"}:
        raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend!r} (use huggingface, tfidf or auto)")
    return backend


def get_huggingface_embeddings() -> Embeddings:
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=config.HF_MODEL_NAME, encode_kwargs={"normalize_embeddings": True})
