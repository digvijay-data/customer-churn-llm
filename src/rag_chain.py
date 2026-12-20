"""Retrieval-augmented question answering over the project knowledge base."""

import re
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.bm25 import BM25
from src.embedding import TfidfEmbeddings, get_huggingface_embeddings, resolve_backend
from src.ingest import build_index, index_dir
from src.llm import get_llm
from src.text import expand_query, tokens

PROMPT = ChatPromptTemplate.from_template(
    """You are the Customer Churn project assistant. Answer interview-style questions
about the Customer Churn Prediction project.

Rules:
- Use ONLY the context below. Do not invent numbers.
- Be concise: 2-5 sentences or a short bullet list.
- If the answer is not in the context, reply exactly: {no_answer}

Conversation so far (use it only to understand follow-up questions):
{history}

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


def _chunks(store: FAISS) -> list:
    ids = [store.index_to_docstore_id[i] for i in range(store.index.ntotal)]
    return [(doc_id, store.docstore.search(doc_id)) for doc_id in ids]


def get_bm25(store: FAISS) -> BM25:
    """Keyword index over the same chunks as the vector index (built once per store)."""
    if getattr(store, "_bm25", None) is None:
        chunks = [doc for _, doc in _chunks(store)]
        store._bm25 = BM25([d.page_content for d in chunks], [d.metadata.get("section", "") for d in chunks])
    return store._bm25


def _vector_scores(store: FAISS, query: str, backend: str, k: int) -> dict:
    """{chunk id: cosine similarity} for the k nearest chunks that pass the distance cut-off."""
    vector = store.embeddings.embed_query(query)
    if not any(vector):
        return {}  # no word of the question appears anywhere in the knowledge base
    by_content = {doc.page_content: doc_id for doc_id, doc in _chunks(store)}
    hits = store.similarity_search_with_score_by_vector(vector, k=k)
    # squared L2 distance between unit vectors = 2 - 2 * cosine
    return {by_content[d.page_content]: 1 - float(s) / 2 for d, s in hits if s <= MAX_DISTANCE[backend]}


def _bm25_scores(store: FAISS, query: str, k: int) -> dict:
    ids = [doc_id for doc_id, _ in _chunks(store)]
    return {ids[i]: s for i, s in get_bm25(store).top(query, k)}


def _normalise(scores: dict) -> dict:
    top = max(scores.values(), default=0)
    return {key: v / top for key, v in scores.items()} if top > 0 else {}


# Share of the hybrid score that comes from BM25 (the rest from vector similarity)
HYBRID_ALPHA = 0.5


def retrieve(question: str, k: int = config.TOP_K, backend: str | None = None,
             method: str | None = None, extra_queries: tuple[str, ...] = ()):
    """Return up to k (Document, score) pairs, best first.

    method: "vector" (FAISS cosine similarity), "bm25" (keyword score) or "hybrid":
    both scores scaled to 0-1 and blended (HYBRID_ALPHA). extra_queries (e.g. the
    question joined with the previous turn) add half their scores to the question's, so
    the new question decides the topic and the earlier turn only breaks ties.
    """
    backend = resolve_backend(backend)
    method = (method or config.RETRIEVAL).lower()
    if method not in {"vector", "bm25", "hybrid"}:
        raise ValueError(f"Unknown retrieval method: {method!r}")
    store = get_vector_store(backend)
    docs = dict(_chunks(store))
    pool = max(k * 2, 10)

    total: dict = {}
    for n, query in enumerate((question, *extra_queries)):
        query, share = expand_query(query), (1.0 if n == 0 else 0.5)
        parts = []
        if method in {"vector", "hybrid"}:
            vec = _vector_scores(store, query, backend, pool)
            parts.append((1 - HYBRID_ALPHA if method == "hybrid" else 1.0,
                          _normalise(vec) if method == "hybrid" else vec))
        if method in {"bm25", "hybrid"}:
            kw = _bm25_scores(store, query, pool)
            parts.append((HYBRID_ALPHA if method == "hybrid" else 1.0,
                          _normalise(kw) if method == "hybrid" else kw))
        for weight, scores in parts:
            for doc_id, score in scores.items():
                total[doc_id] = total.get(doc_id, 0.0) + share * weight * score
    ranked = sorted(total, key=total.get, reverse=True)[:k]
    return [(docs[doc_id], round(total[doc_id], 4)) for doc_id in ranked]


# Words that make a question depend on the previous turn ("What about it?", "And for them?")
FOLLOW_UP = re.compile(
    r"^\s*(and|also|what about|how about|so|then)\b|\b(it|its|they|them|their|that|this|those|these|same)\b",
    re.I,
)


def clean_history(history) -> list[dict]:
    """Keep the last few valid {"role": "user"|"assistant", "content": str} turns."""
    turns = []
    for turn in history or []:
        if (isinstance(turn, dict) and turn.get("role") in {"user", "assistant"}
                and isinstance(turn.get("content"), str) and turn["content"].strip()):
            turns.append({"role": turn["role"], "content": turn["content"].strip()[:1000]})
    return turns[-2 * config.MAX_HISTORY_TURNS:]


def contextualize(question: str, history: list[dict]) -> str | None:
    """For a follow-up question, the question joined with the previous user question.

    Returns None when the question stands on its own. Works offline (no LLM rewrite):
    short questions and ones with pronouns ("Why is it so high?") borrow the topic of
    the last question.
    """
    previous = [t["content"] for t in history if t["role"] == "user"]
    if not previous:
        return None
    if FOLLOW_UP.search(question) or len(tokens(question)) <= 2:
        return f"{previous[-1]} {question}"
    return None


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


def extractive_answer(question: str, docs, weight=lambda t: 1.0, context: str = "") -> str:
    """Offline answer: the sentences from the retrieved sections that best match the question.

    context (the previous question in a follow-up) counts at 30% weight, so "And the recall?"
    after "What is the Brier score?" looks for recall, within the same topic.
    """
    own = set(tokens(expand_query(question)))
    q = own | set(tokens(context))
    base = weight
    weight = lambda t: base(t) if t in own else 0.3 * base(t)  # noqa: E731
    candidates = []
    for rank, doc in enumerate(docs[:3]):
        title, *body = doc.page_content.split("\n")
        title_terms = q & set(tokens(title))
        # drop list markers ("1. ", "- ") so they are not mistaken for sentence ends
        lines = [re.sub(r"^(\d+\.|[-*])\s+", "", ln.strip()) for ln in body if ln.strip()]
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


def ask_question(question: str, llm=None, backend: str | None = None,
                 history=None, method: str | None = None) -> Answer:
    question = (question or "").strip()
    if not question:
        raise ValueError("Please enter a question.")
    if len(question) > config.MAX_QUESTION_CHARS:
        raise ValueError(f"Questions are limited to {config.MAX_QUESTION_CHARS} characters.")

    # llm=None: use Groq when a key is set; llm=False: force the offline extractive answer
    llm = get_llm() if llm is None else (llm or None)
    mode = "offline" if llm is None else "llm"
    history = clean_history(history)
    rewritten = contextualize(question, history)

    hits = retrieve(question, backend=backend, method=method,
                    extra_queries=(rewritten,) if rewritten else ())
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
        if coverage(rewritten or question, docs, weight) < MIN_COVERAGE:
            return Answer(config.NO_ANSWER, [], mode)
        context = rewritten[: -len(question)] if rewritten else ""
        return Answer(extractive_answer(question, docs, weight, context), sources[:3], mode)

    context = "\n\n".join(f"[{d.metadata.get('section')}]\n{d.page_content}" for d in docs)
    transcript = "\n".join(f"{t['role'].title()}: {t['content']}" for t in history) or "(none)"
    response = (PROMPT | llm).invoke({"context": context, "question": question,
                                      "history": transcript, "no_answer": config.NO_ANSWER})
    text = getattr(response, "content", str(response)).strip()
    return Answer(text, [] if text == config.NO_ANSWER else sources, mode)
