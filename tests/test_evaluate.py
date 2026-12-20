from src.bm25 import BM25
from src.evaluate import evaluate, load_questions, to_markdown


def test_bm25_prefers_rare_terms_and_titles():
    bm = BM25(["churn churn churn", "electronic check churn", "tenure churn"],
              titles=["Overall", "Payment method", "Tenure"])
    assert bm.top("electronic check", 3)[0][0] == 1
    assert bm.top("payment", 3)[0][0] == 1          # title match only
    assert bm.top("football", 3) == []


def test_hybrid_meets_quality_bar():
    """Guards against regressions: the labelled set must stay answered this well."""
    result = evaluate("hybrid", load_questions())
    assert result["questions"] >= 40
    assert result["hit@3"] >= 0.95
    assert result["mrr"] >= 0.9
    assert result["answer_accuracy"] >= 0.85
    assert result["follow_up_accuracy"] >= 0.8
    assert result["refusal_accuracy"] == 1.0
    assert "| hybrid |" in to_markdown([result])
