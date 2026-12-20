"""Build the FAISS index from the Markdown files in knowledge_base/.

Usage:  python -m src.ingest [--backend huggingface|tfidf]
"""

import argparse
import re
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.embedding import TfidfEmbeddings, get_huggingface_embeddings, resolve_backend


def load_documents(folder: Path | None = None) -> list[Document]:
    """Load every .md/.txt file, one Document per '## ' section (keeps topics together)."""
    folder = Path(folder or config.KNOWLEDGE_BASE_DIR)
    docs = []
    for path in sorted([*folder.glob("*.md"), *folder.glob("*.txt")]):
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", text, flags=re.M)
        doc_title = title_match.group(1).strip() if title_match else path.stem
        for section in re.split(r"\n(?=## )", text):
            heading = re.match(r"## (.+)", section)
            body = re.sub(r"^#+ .+\n", "", section, flags=re.M).strip()
            if not body:
                continue
            section_title = heading.group(1).strip() if heading else doc_title
            docs.append(Document(
                page_content=f"{section_title}\n{body}",
                metadata={"source": path.name, "title": doc_title, "section": section_title},
            ))
    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


def index_dir(backend: str) -> Path:
    return config.VECTORSTORE_DIR / backend


def build_index(backend: str | None = None, folder: Path | None = None) -> FAISS:
    backend = resolve_backend(backend)
    chunks = split_documents(load_documents(folder))
    # Each chunk is embedded with its section title in front once more, so a chunk from the
    # middle of a long section still "knows" its topic and the title words weigh more.
    texts = [f"{c.metadata['section']}\n{c.page_content}" for c in chunks]
    if backend == "tfidf":
        embeddings = TfidfEmbeddings().fit(texts)
        embeddings.save(index_dir(backend))
    else:
        embeddings = get_huggingface_embeddings()
    vectors = embeddings.embed_documents(texts)
    store = FAISS.from_embeddings(
        [(c.page_content, v) for c, v in zip(chunks, vectors, strict=True)],
        embeddings, metadatas=[c.metadata for c in chunks],
    )
    store.save_local(str(index_dir(backend)))
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=None, help="huggingface, tfidf or auto")
    args = parser.parse_args()
    backend = resolve_backend(args.backend)
    store = build_index(backend)
    print(f"Indexed {store.index.ntotal} chunks with the '{backend}' embeddings -> {index_dir(backend)}")


if __name__ == "__main__":
    main()
