# Customer Churn AI Assistant (RAG)

**A retrieval-augmented chatbot that answers questions about the [Customer Churn Prediction](https://github.com/digvijay-data/customer-churn-prediction) project from its own documentation, shows the sections it used, and says "I don't know" instead of guessing.**

Built with LangChain, FAISS and Groq-hosted Llama 3.3 70B behind a Flask chat UI. It also runs with **no API key and no model download**: an offline mode retrieves with TF-IDF embeddings and answers with the best-matching sentences from the docs, so the demo, the tests and CI work anywhere.

![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![LangChain](https://img.shields.io/badge/RAG-LangChain%20%2B%20FAISS-1C3C3C) ![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-F55036) ![Flask](https://img.shields.io/badge/UI-Flask-000000) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[Problem](#the-problem) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Results](#results) · [Architecture](#architecture) · [Run it](#quick-start) · [API](#api) · [Deploy](#deploy)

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
3. **Retrieval**: the question is embedded and the top 5 chunks are fetched; chunks beyond a distance cut-off are dropped, so off-topic questions retrieve nothing.
4. **Generation**:
   - **LLM mode** (when `GROQ_API_KEY` is set): Llama 3.3 70B gets a grounded prompt ("use ONLY the context... if it isn't there reply exactly *I don't have enough information*").
   - **Offline mode** (no key): the answer is the 1-3 sentences from the retrieved sections that best match the question, weighted by IDF so rare words like *electronic* count more than *churn*. Questions whose words are mostly unknown to the knowledge base are refused.
5. **Answer + sources**: the API returns `{answer, sources, mode}` and the chat shows each source section as a chip.

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| RAG framework | LangChain (core, community, text-splitters) |
| Vector store | FAISS (`faiss-cpu`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face), or TF-IDF (scikit-learn) offline |
| LLM | Groq · `llama-3.3-70b-versatile` (optional) |
| Web | Flask, gunicorn, vanilla JS chat UI (XSS-safe, no CDN) |
| Quality | pytest (26 tests incl. golden Q&A and refusals), ruff, GitHub Actions CI |

## Results

The test suite doubles as a small evaluation, run on every push in offline mode:

| Check | Result |
|---|---|
| Golden questions answered with the right fact (e.g. *"Which payment method churns most?"* → electronic check, 46%) | **8 / 8** |
| Right section retrieved first for the golden questions that name one | **6 / 6** |
| Off-topic questions refused (*capital of France, football, weather*) | **3 / 3** |
| Invalid input rejected (empty, whitespace, > 500 chars) | **3 / 3** |
| LLM mode tested with a fake chat model (context passed, sources kept, "no answer" drops sources) | ✅ |

| Results question | Refusing an off-topic question |
|---|---|
| ![Model results](docs/images/chat_results.png) | ![Refusal](docs/images/chat_refusal.png) |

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
│   ├── rag_chain.py       # retrieve, prompt, LLM or offline answer, sources
│   ├── llm.py             # Groq client (None when no key)
│   └── text.py            # tokeniser + light stemmer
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
| `EMBEDDING_BACKEND` | `auto` | `huggingface`, `tfidf`, or `auto` (Hugging Face if `sentence-transformers` is installed) |

Edit or add files in `knowledge_base/` and run `python -m src.ingest` again to teach it something new.

Tests (offline, no key needed): `pip install -r requirements-dev.txt && pytest -q`

## API

```bash
curl -X POST http://127.0.0.1:5000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which payment method churns most?"}'
```

```json
{
  "answer": "- Automatic payments are linked to much lower churn.\n- Customers paying by electronic check churn 46% of the time, compared with about 15 to 19% for mailed check, bank transfer and credit card.\n- ...",
  "mode": "offline",
  "sources": [
    {"source": "04_churn_drivers.md", "section": "Payment method", "score": 1.497}
  ]
}
```

Errors: `400` for a missing/empty/too-long question, `502` if the LLM call fails. `GET /health` reports the answer mode, model and embedding backend.

## Deploy

- **Render** (free tier): `render.yaml` installs the light requirements, builds a TF-IDF index and starts gunicorn. Add `GROQ_API_KEY` as an environment variable in the Render dashboard for LLM answers.
- **Docker**: `docker build -t churn-assistant . && docker run -p 8000:8000 -e GROQ_API_KEY=... churn-assistant` (full image with MiniLM embeddings).

## Future improvements

- Chat history and follow-up questions.
- Hybrid retrieval (BM25 + embeddings) and a re-ranker.
- Answer the questions from live model outputs (call the churn-prediction API for "what if" questions).
- A larger evaluation set with LLM-as-judge scoring.

## Author

**Digvijay Chauhan** · [GitHub @digvijay-data](https://github.com/digvijay-data) · [LinkedIn](https://www.linkedin.com/in/digvijaychauhan219)

Licensed under the [MIT License](LICENSE).
