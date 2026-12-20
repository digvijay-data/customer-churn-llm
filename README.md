# Customer Churn AI Assistant (RAG)

**A retrieval-augmented chatbot that answers questions about the [Customer Churn Prediction](https://github.com/digvijay-data/customer-churn-prediction) project from its own documentation, shows the sections it used, and says "I don't know" instead of guessing.**

Built with LangChain, FAISS, BM25 and Groq-hosted Llama 3.3 70B behind a Flask chat UI. It understands follow-up questions and is measured on a labelled set of 54 questions. It also runs with **no API key and no model download**: an offline mode retrieves with TF-IDF embeddings and answers with the best-matching sentences from the docs, so the demo, the tests and CI work anywhere.

![Tests](https://img.shields.io/badge/tests-39%20passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![LangChain](https://img.shields.io/badge/RAG-LangChain%20%2B%20FAISS-1C3C3C) ![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-F55036) ![Flask](https://img.shields.io/badge/UI-Flask-000000) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[Problem](#the-problem) · [How it works](#how-it-works) · [What's new in v2](#whats-new-in-v2) · [Tech stack](#tech-stack) · [Results](#results) · [Architecture](#architecture) · [Run it](#quick-start) · [API](#api) · [Deploy](#deploy)

![Chat answering questions about the churn model, with source chips](docs/images/chat_retention.png)

<details>
<summary>▶️ <b>Watch a short demo</b> (model results → churn drivers → retention actions → off-topic question refused)</summary>

![Animated demo](docs/images/demo.gif)

</details>

---

## The problem

A machine-learning project is only useful if people can understand it. Recruiters, interviewers and business stakeholders ask the same questions again and again: *Which model did you use? How accurate is it? Why ROC-AUC? What drives churn? What should we do about it?* A general chatbot answers these confidently and wrongly, because it has never seen the project.

## How it works

1. **Knowledge base**: six Markdown documents in [`knowledge_base/`](knowledge_base/) describe the churn project: overview, dataset and features, model results, churn drivers, a retention playbook, and the app/API. All numbers come from the trained model in the churn-prediction repo.
2. **Indexing** (`python -m src.ingest`): each `##` section becomes a chunk (max 600 characters, 80 overlap) tagged with its file and section title, embedded, and stored in a FAISS index.
3. **Retrieval (hybrid)**: the question is expanded with a few everyday synonyms (*leave → churn*, *code → repository*), then scored two ways: **BM25** keywords (section titles count extra) and **vector similarity** in FAISS (each chunk is embedded with its section title). Both scores are scaled to 0-1 and blended 50/50; the top 5 chunks are kept. Chunks beyond a distance cut-off are dropped, so off-topic questions retrieve nothing.
   - **Follow-ups**: the chat sends the last 3 turns. A question like *"And contract type?"* or *"Why?"* is also searched together with the previous question at half weight, so the new question picks the topic and the old one only fills in what *it* refers to. In LLM mode the conversation is passed to the prompt as well.
4. **Generation**:
   - **LLM mode** (when `GROQ_API_KEY` is set): Llama 3.3 70B gets a grounded prompt ("use ONLY the context... if it isn't there reply exactly *I don't have enough information*").
   - **Offline mode** (no key): the answer is the 1-3 sentences from the retrieved sections that best match the question, weighted by IDF so rare words like *electronic* count more than *churn*. Questions whose words are mostly unknown to the knowledge base are refused.
5. **Answer + sources**: the API returns `{answer, sources, mode}` and the chat shows each source section as a chip.

## What's new in v2

| Before (v1) | Now (v2) |
|---|---|
| 8 golden questions inside the tests | **Labelled evaluation set**: 40 questions with the section that holds the answer and the fact it must contain, 6 follow-ups and 8 off-topic questions ([`eval/questions.json`](eval/questions.json)), scored by `python -m src.evaluate` |
| Vector search only | **Hybrid retrieval**: BM25 + vector scores blended, section-title boost, synonym expansion |
| Every question answered on its own | **Follow-up questions** using the last 3 turns (UI, API and LLM prompt) |
| Numbers from the v1 churn model (LightGBM) | Knowledge base updated to the [v2 churn model](https://github.com/digvijay-data/customer-churn-prediction): CatBoost, CV model selection, tuned 0.34 threshold, SHAP, revenue at risk, batch scoring |
| 26 tests | **39 tests**, including a quality gate that fails CI if hybrid retrieval drops below hit@3 95%, MRR 0.90, answer accuracy 85% |

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| RAG framework | LangChain (core, community, text-splitters) |
| Retrieval | FAISS (`faiss-cpu`) vectors + BM25 keywords (own implementation), blended |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face), or TF-IDF (scikit-learn) offline |
| LLM | Groq · `llama-3.3-70b-versatile` (optional) |
| Web | Flask, gunicorn, vanilla JS chat UI (XSS-safe, no CDN) |
| Quality | labelled 54-question evaluation, pytest (39 tests incl. a quality gate), ruff, GitHub Actions CI |

## Results

Measured with `python -m src.evaluate` on [`eval/questions.json`](eval/questions.json) in offline mode (TF-IDF vectors, extractive answers), so anyone can reproduce it without a key. Output: [`reports/eval_results.md`](reports/eval_results.md).

| Retriever | hit@1 | hit@3 | MRR | Answer has the right fact | Follow-ups answered | Off-topic refused |
|---|---|---|---|---|---|---|
| v1 (vector only, before this update) | 75% | 90% | 0.832 | 78% | 33% | 100% |
| v2 vector | 85% | 100% | 0.921 | 92% | 83% | 100% |
| v2 BM25 | 92% | 100% | 0.958 | 90% | 83% | 100% |
| **v2 hybrid (default)** | **92%** | **100%** | **0.963** | **92%** | **83%** | **100%** |

- **hit@1 / hit@3**: the section that holds the answer is ranked first / in the top 3. **MRR**: mean reciprocal rank of that section.
- **Answer has the right fact**: the offline answer contains the expected fact (e.g. *"How many churners does the model catch?"* → *269*).
- Off-topic set: capital of France, football, weather, a poem, a cake recipe, Apple's stock price, cricket, translation.
- With the offline TF-IDF vectors, vector and BM25 search are both keyword-based, so hybrid mainly adds BM25's title boost. With MiniLM embeddings (`EMBEDDING_BACKEND=huggingface`) the vector side also matches paraphrases.
- Known misses (honest list printed by the script): *"Why use ROC-AUC instead of accuracy?"* picks a sentence about accuracy instead of the *73% accurate* one, and *"How can we fix that?"* after the payment question picks the wrong playbook line. The LLM mode handles both, because it reads the whole section.

| Follow-up question (*"And contract type?"*) | Refusing an off-topic question |
|---|---|
| ![Follow-up](docs/images/chat_followup.png) | ![Refusal](docs/images/chat_refusal.png) |

> The screenshots and GIF show **offline mode** (TF-IDF retrieval, extractive answers), because they were captured without an API key. With `GROQ_API_KEY` set, the same retrieved sections are passed to Llama 3.3 and the answer is written as fluent prose; the chip changes from *Offline answer* to *LLM answer*.

## Architecture

![RAG architecture](docs/images/architecture.png)

## Project structure

```text
customer-churn-llm/
├── app.py                 # Flask: chat page, POST /ask, GET /health
├── chat.py                # terminal chat
├── knowledge_base/        # the documents the assistant answers from (edit these!)
├── src/
│   ├── config.py          # settings from env vars / .env
│   ├── ingest.py          # load → split by section → embed → FAISS
│   ├── embedding.py       # Hugging Face or TF-IDF embeddings
│   ├── rag_chain.py       # hybrid retrieve, follow-ups, prompt, LLM or offline answer
│   ├── bm25.py            # BM25 keyword search with section-title boost
│   ├── evaluate.py        # hit@k, MRR, answer / follow-up / refusal accuracy
│   ├── llm.py             # Groq client (None when no key)
│   └── text.py            # tokeniser, light stemmer, synonym expansion
├── eval/questions.json    # labelled evaluation set (40 + 6 follow-ups + 8 off-topic)
├── reports/               # evaluation output
├── templates/index.html · static/style.css
├── tests/                 # pytest: ingest, golden Q&A, refusals, Flask routes
├── Dockerfile · render.yaml
└── .github/workflows/ci.yml
```

## Quick start

```bash
git clone https://github.com/digvijay-data/customer-churn-llm.git
cd customer-churn-llm
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt                     # lighter, no PyTorch: requirements-dev.txt

cp .env.example .env        # optional: add GROQ_API_KEY (free at console.groq.com)
python -m src.ingest        # builds the FAISS index (also built automatically on first question)
python app.py               # http://127.0.0.1:5000
```

| Setting (`.env`) | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | empty | Set it for LLM answers; empty = offline mode |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Any Groq chat model |
| `RETRIEVAL` | `hybrid` | `hybrid`, `vector` or `bm25` |
| `EMBEDDING_BACKEND` | `auto` | `huggingface`, `tfidf`, or `auto` (Hugging Face if `sentence-transformers` is installed) |

Edit or add files in `knowledge_base/` and run `python -m src.ingest` again to teach it something new.

Tests (offline, no key needed): `pip install -r requirements-dev.txt && pytest -q`

Evaluation: `python -m src.evaluate` (prints the table above and the questions it missed).

## API

```bash
curl -X POST http://127.0.0.1:5000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which payment method churns most?"}'

# follow-up: send the earlier turns as history
curl -X POST http://127.0.0.1:5000/ask -H "Content-Type: application/json" \
     -d '{"question": "And contract type?", "history": [{"role": "user", "content": "How does tenure affect churn?"}]}'
```

```json
{
  "answer": "- Automatic payments are linked to much lower churn.\n- Customers paying by electronic check churn 46% of the time, compared with about 15 to 19% for mailed check, bank transfer and credit card.\n- ...",
  "mode": "offline",
  "sources": [
    {"source": "04_churn_drivers.md", "section": "Payment method", "score": 1.0}
  ]
}
```

`score` is the blended hybrid relevance (1.0 = best match). Errors: `400` for a missing/empty/too-long question or a `history` that is not a list, `502` if the LLM call fails. `GET /health` reports the answer mode, model and embedding backend.

## Deploy

- **Render** (free tier): `render.yaml` installs the light requirements, builds a TF-IDF index and starts gunicorn. Add `GROQ_API_KEY` as an environment variable in the Render dashboard for LLM answers.
- **Docker**: `docker build -t churn-assistant . && docker run -p 8000:8000 -e GROQ_API_KEY=... churn-assistant` (full image with MiniLM embeddings).

## Future improvements

- A cross-encoder re-ranker on top of the hybrid retriever.
- Answer "what if" questions from live model outputs (call the churn-prediction API).
- LLM-as-judge scoring of the LLM-mode answers on the same evaluation set.

## Author

**Digvijay Chauhan** · [GitHub @digvijay-data](https://github.com/digvijay-data) · [LinkedIn](https://www.linkedin.com/in/digvijaychauhan219)

Licensed under the [MIT License](LICENSE).
