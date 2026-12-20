from src import config
from src.embedding import TfidfEmbeddings, resolve_backend
from src.ingest import build_index, load_documents, split_documents
from src.text import stem, tokens


def test_documents_are_split_by_section_with_metadata():
    docs = load_documents()
    assert len(docs) >= 25
    sections = {d.metadata["section"] for d in docs}
    assert {"Best model", "Contract type", "JSON API"} <= sections
    assert all(d.metadata["source"].endswith(".md") for d in docs)
    # every chunk starts with its section title so retrieval sees the topic
    assert all(d.page_content.split("\n")[0] == d.metadata["section"] for d in docs)


def test_chunks_respect_size_limit():
    chunks = split_documents(load_documents())
    assert max(len(c.page_content) for c in chunks) <= config.CHUNK_SIZE


def test_build_index_creates_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTORSTORE_DIR", tmp_path)
    store = build_index("tfidf")
    assert store.index.ntotal > 20
    assert (tmp_path / "tfidf" / "index.faiss").exists()
    assert (tmp_path / "tfidf" / TfidfEmbeddings.FILE).exists()


def test_tokens_and_stemming():
    assert stem("churns") == "churn" and stem("payments") == "payment" and stem("class") == "class"
    assert tokens("Which payment method churns most?") == ["payment", "method", "churn", "most"]
    assert "roc-auc" in tokens("Why ROC-AUC?")


def test_backend_resolution():
    assert resolve_backend("tfidf") == "tfidf"
    assert resolve_backend("auto") in {"tfidf", "huggingface"}
    try:
        resolve_backend("word2vec")
    except ValueError as e:
        assert "Unknown" in str(e)
    else:
        raise AssertionError("expected ValueError")
