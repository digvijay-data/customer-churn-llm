import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import config
from src.rag_chain import ask_question, retrieve

# (question, section that must be retrieved first, text the offline answer must contain)
GOLDEN = [
    ("Which model was selected and how accurate is it?", "Best model", "LightGBM"),
    ("Which payment method churns most?", "Payment method", "electronic check"),
    ("How can we reduce churn for month-to-month customers?", None, "contract upgrade"),
    ("How is TotalCharges cleaned?", "Data cleaning", "blank"),
    ("How do I deploy it?", "Deployment", "Dockerfile"),
    ("What does the JSON API return?", "JSON API", "risk_band"),
    ("How does tenure affect churn?", "Tenure", "52%"),
    ("Which algorithms were compared?", None, "LightGBM"),
]


@pytest.mark.parametrize("question,section,expected", GOLDEN)
def test_offline_answers_golden_questions(question, section, expected):
    answer = ask_question(question)
    assert answer.mode == "offline"
    assert expected.lower() in answer.answer.lower()
    if section:
        assert retrieve(question)[0][0].metadata["section"] == section
    assert answer.sources


@pytest.mark.parametrize("question", [
    "What is the capital of France?",
    "Who is the best football player?",
    "What is the weather in Delhi today?",
])
def test_off_topic_questions_are_refused(question):
    answer = ask_question(question)
    assert answer.answer == config.NO_ANSWER
    assert answer.sources == []


def test_llm_mode_passes_context_and_returns_sources():
    llm = FakeListChatModel(responses=["LightGBM was selected (ROC-AUC 0.844)."])
    answer = ask_question("Which model was selected?", llm=llm)
    assert answer.mode == "llm"
    assert answer.answer.startswith("LightGBM")
    assert any(s["section"] == "Best model" for s in answer.sources)


def test_llm_no_answer_drops_sources():
    llm = FakeListChatModel(responses=[config.NO_ANSWER])
    answer = ask_question("Which model was selected?", llm=llm)
    assert answer.sources == []


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501])
def test_invalid_questions_raise(bad):
    with pytest.raises(ValueError):
        ask_question(bad)
