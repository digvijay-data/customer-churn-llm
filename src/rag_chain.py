"""Retrieval-augmented question answering over the project knowledge base."""

import re
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.embedding import TfidfEmbeddings, get_huggingface_embeddings, resolve_backend
from src.ingest import build_index, index_dir
from src.llm import get_llm
from src.text import tokens

PROMPT = ChatPromptTemplate.from_template(
    """You are the Customer Churn project assistant. Answer interview-style questions
about the Customer Churn Prediction project.

Rules:
- Use ONLY the context below. Do not invent numbers.
- Be concise: 2-5 sentences or a short bullet list.
- If the answer is not in the context, reply exactly: {no_answer}

Context:
{context}

Question: {question}

Answer:"""
)

# A retrieved chunk this far from the query (squared L2 between unit vectors) is "not relevant".
MAX_DISTANCE = {"tfidf": 1.9, "huggingface": 1.3}
# Offline mode only answers when at least this share of the question is covered.
MIN_COVERAGE = 0.4


@dataclass
class Answer:
    answer: str
    sources: list[dict] = field(default_factory=list)
    mode: str = "llm"  # "llm" or "offline"

    def to_dict(self) -> dict:
        return {"answer": self.answer, "sources": self.sources, "mode": self.mode}


@lru_cache(maxsize=2)
def get_vector_store(backend: str | None = None) -> FAISS:
    backend = resolve_backend(backend)
    path = index_dir(backend)
    if not (path / "index.faiss").exists():
        return build_index(backend)
    embeddings = TfidfEmbeddings.load(path) if backend == "tfidf" else get_huggingface_embeddings()
    # The index is built locally by src.ingest, never downloaded, so loading it is safe.
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


def retrieve(question: str, k: int = config.TOP_K, backend: str | None = None):
    backend = resolve_backend(backend)
    store = get_vector_store(backend)
    if isinstance(store.embeddings, TfidfEmbeddings) and not any(store.embeddings.embed_query(question)):
        return []  # no word of the question appears anywhere in the knowledge base
    hits = store.similarity_search_with_score(question, k=k)
    return [(doc, float(score)) for doc, score in hits if score <= MAX_DISTANCE[backend]]


def _weights(backend: str | None):
    """IDF weight per term when available, so rare words ("electronic") beat common ones ("churn")."""
    store = get_vector_store(backend)
    emb = store.embeddings
    if isinstance(emb, TfidfEmbeddings):
        return emb.idf
    return lambda term: 1.0


def coverage(question: str, docs, weight) -> float:
    """Share of the question's (IDF-weighted) words that appear in the retrieved sections.

    Words the knowledge base has never seen count with the highest weight, so an off-topic
    question like "Who is the best football player?" scores low even if "best" matches.
    """
    q = set(tokens(question))
    if not q:
        return 0.0
    known = [weight(t) for t in q]
    unseen = max(known) if any(known) else 1.0
    weights = {t: (w or unseen) for t, w in zip(q, known, strict=True)}
    found = set().union(*(set(tokens(d.page_content)) for d in docs))
    return sum(w for t, w in weights.items() if t in found) / sum(weights.values())


def extractive_answer(question: str, docs, weight=lambda t: 1.0) -> str:
    """Offline answer: the sentences from the retrieved sections that best match the question."""
    q = set(tokens(question))
    candidates = []
    for rank, doc in enumerate(docs[:3]):
        title, *body = doc.page_content.split("\n")
        title_terms = q & set(tokens(title))
        lines = [ln.strip() for ln in body if ln.strip()]
        for pos, line in enumerate(lines):
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
                sent_terms = q & set(tokens(sent))
                # words in the section title count half: "Tenure" makes its sentences relevant
                score = sum(weight(t) for t in sent_terms) + 0.5 * sum(
                    weight(t) for t in title_terms - sent_terms)
                if score:
                    # prefer the best-ranked section, then earlier sentences in it
                    candidates.append((score * (1.0 - 0.25 * rank) - 0.01 * pos, sent))
    if not candidates:
        return config.NO_ANSWER
    candidates.sort(key=lambda c: c[0], reverse=True)
    top = candidates[0][0]
    best = []
    for score, sent in candidates:
        if score >= 0.5 * top and sent not in best:
            best.append(sent)
        if len(best) == 3:
            break
    return "\n".join(f"- {s.lstrip('- ')}" for s in best)


def ask_question(question: str, llm=None, backend: str | None = None) -> Answer:
    question = (question or "").strip()
    if not question:
        raise ValueError("Please enter a question.")
    if len(question) > config.MAX_QUESTION_CHARS:
        raise ValueError(f"Questions are limited to {config.MAX_QUESTION_CHARS} characters.")

    llm = llm if llm is not None else get_llm()
    mode = "offline" if llm is None else "llm"

    hits = retrieve(question, backend=backend)
    if not hits:
        return Answer(config.NO_ANSWER, [], mode)
    docs = [d for d, _ in hits]
    sources = []
    for doc, score in hits:
        item = {"source": doc.metadata.get("source"), "section": doc.metadata.get("section"),
                "score": round(score, 3)}
        if item["section"] not in {s["section"] for s in sources}:
            sources.append(item)

    if llm is None:
        weight = _weights(backend)
        if coverage(question, docs, weight) < MIN_COVERAGE:
            return Answer(config.NO_ANSWER, [], mode)
        return Answer(extractive_answer(question, docs, weight), sources[:3], mode)

    context = "\n\n".join(f"[{d.metadata.get('section')}]\n{d.page_content}" for d in docs)
    response = (PROMPT | llm).invoke({"context": context, "question": question, "no_answer": config.NO_ANSWER})
    text = getattr(response, "content", str(response)).strip()
    return Answer(text, [] if text == config.NO_ANSWER else sources, mode)
