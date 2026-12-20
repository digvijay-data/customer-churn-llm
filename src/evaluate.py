"""Measure retrieval and answer quality on a labelled question set.

Usage:  python -m src.evaluate [--backend tfidf|huggingface] [--out reports/]

For every answerable question eval/questions.json names the section that holds the
answer and a fact the answer must contain. The script compares three retrievers
(vector, BM25, hybrid) and reports:
  hit@1 / hit@3  share of questions whose answer section is ranked 1st / in the top 3
  MRR            mean reciprocal rank of the answer section
  answer acc.    share of offline answers that contain the expected fact
  refusal acc.   share of off-topic questions answered with "I don't know"
  follow-ups     answer accuracy on follow-up questions that need the previous turn
"""

import argparse
import json
from pathlib import Path

from src import config
from src.rag_chain import ask_question, retrieve

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "questions.json"
METHODS = ("vector", "bm25", "hybrid")


def load_questions(path: Path = QUESTIONS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rank(question: str, section, method: str, backend: str | None) -> int | None:
    """Rank (1 = first) of the first retrieved section that holds the answer."""
    targets = {section} if isinstance(section, str) else set(section)
    sections = []
    for doc, _ in retrieve(question, k=config.TOP_K, backend=backend, method=method):
        if doc.metadata["section"] not in sections:
            sections.append(doc.metadata["section"])
    ranks = [i + 1 for i, s in enumerate(sections) if s in targets]
    return ranks[0] if ranks else None


def evaluate(method: str, data: dict, backend: str | None = None) -> dict:
    ranks, correct, rows = [], 0, []
    for item in data["answerable"]:
        rank = _rank(item["q"], item["section"], method, backend)
        answer = ask_question(item["q"], llm=False, backend=backend, method=method).answer
        ok = item["expect"].lower() in answer.lower()
        ranks.append(rank)
        correct += ok
        rows.append({"question": item["q"], "rank": rank, "correct": ok})
    follow_ok = 0
    for item in data["follow_ups"]:
        history = [{"role": "user", "content": h} for h in item["history"]]
        answer = ask_question(item["q"], llm=False, backend=backend, method=method, history=history).answer
        follow_ok += item["expect"].lower() in answer.lower()
    refused = sum(ask_question(q, llm=False, backend=backend, method=method).answer == config.NO_ANSWER
                  for q in data["off_topic"])
    n = len(ranks)
    return {
        "method": method,
        "questions": n,
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        "hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        "answer_accuracy": round(correct / n, 3),
        "follow_up_accuracy": round(follow_ok / max(len(data["follow_ups"]), 1), 3),
        "refusal_accuracy": round(refused / max(len(data["off_topic"]), 1), 3),
        "misses": [r for r in rows if r["rank"] != 1 or not r["correct"]],
    }


def to_markdown(results: list[dict]) -> str:
    lines = ["| Retriever | hit@1 | hit@3 | MRR | Answer accuracy | Follow-ups | Off-topic refused |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['method']} | {r['hit@1']:.0%} | {r['hit@3']:.0%} | {r['mrr']:.3f} | "
                     f"{r['answer_accuracy']:.0%} | {r['follow_up_accuracy']:.0%} | {r['refusal_accuracy']:.0%} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the churn RAG assistant")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--out", default=str(ROOT / "reports"))
    args = parser.parse_args()
    data = load_questions()
    results = [evaluate(m, data, args.backend) for m in METHODS]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    table = to_markdown(results)
    (out / "eval_results.md").write_text(table + "\n", encoding="utf-8")
    print(f"{len(data['answerable'])} questions, {len(data['follow_ups'])} follow-ups, "
          f"{len(data['off_topic'])} off-topic\n")
    print(table)
    for r in results:
        for miss in r["misses"]:
            print(f"  [{r['method']}] rank={miss['rank']} correct={miss['correct']}  {miss['question']}")


if __name__ == "__main__":
    main()
