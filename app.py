"""Flask chat UI and JSON API for the Customer Churn RAG assistant.

Run:  python app.py   (or: gunicorn app:app)
"""

import os

from flask import Flask, jsonify, render_template, request

from src import config
from src.embedding import resolve_backend
from src.llm import get_llm
from src.rag_chain import ask_question

app = Flask(__name__)

SUGGESTED_QUESTIONS = [
    "Which model was selected and how accurate is it?",
    "Why use ROC-AUC instead of accuracy?",
    "Which payment method churns most?",
    "How can we reduce churn for month-to-month customers?",
    "How is TotalCharges cleaned?",
    "What does the JSON API return?",
    "How do I deploy it?",
]


def status() -> dict:
    return {
        "mode": "llm" if config.GROQ_API_KEY else "offline",
        "llm": config.GROQ_MODEL if config.GROQ_API_KEY else None,
        "embeddings": resolve_backend(),
        "retrieval": config.RETRIEVAL,
    }


@app.route("/")
def home():
    return render_template("index.html", suggestions=SUGGESTED_QUESTIONS, status=status())


@app.route("/ask", methods=["POST"])
def ask():
    payload = request.get_json(silent=True) or {}
    question = payload.get("question") if isinstance(payload, dict) else None
    if not isinstance(question, str):
        return jsonify({"error": "Send JSON like {\"question\": \"...\"}"}), 400
    history = payload.get("history") or []
    if not isinstance(history, list):
        return jsonify({"error": "history must be a list of {role, content} turns"}), 400
    try:
        answer = ask_question(question, llm=get_llm(), history=history)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:  # LLM/network failure: tell the user, keep the app alive
        app.logger.exception("Answering failed")
        return jsonify({"error": "The assistant could not answer right now. Please try again."}), 502
    return jsonify(answer.to_dict())


@app.route("/health")
def health():
    return jsonify({"status": "ok", **status()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
