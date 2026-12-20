import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import config
from src.rag_chain import ask_question, retrieve

# (question, section that must be retrieved first, text the offline answer must contain)
GOLDEN = [
    ("Which model was selected and how accurate is it?", "Best model", "CatBoost"),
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
    llm = FakeListChatModel(responses=["CatBoost was selected (ROC-AUC 0.846)."])
    answer = ask_question("Which model was selected?", llm=llm)
    assert answer.mode == "llm"
    assert answer.answer.startswith("CatBoost")
    assert any(s["section"] == "Best model" for s in answer.sources)


def test_llm_no_answer_drops_sources():
    llm = FakeListChatModel(responses=[config.NO_ANSWER])
    answer = ask_question("Which model was selected?", llm=llm)
    assert answer.sources == []


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501])
def test_invalid_questions_raise(bad):
    with pytest.raises(ValueError):
        ask_question(bad)


def test_follow_up_uses_previous_question():
    history = [{"role": "user", "content": "How does tenure affect churn?"},
               {"role": "assistant", "content": "New customers churn most."}]
    answer = ask_question("And contract type?", history=history)
    assert answer.sources[0]["section"] == "Contract type"
    assert "43%" in answer.answer


def test_follow_up_with_only_a_pronoun_borrows_the_topic():
    history = [{"role": "user", "content": "Do fiber optic customers leave more often?"}]
    answer = ask_question("Why?", history=history)
    assert answer.sources[0]["section"] == "Internet service"


def test_standalone_question_ignores_history():
    history = [{"role": "user", "content": "Which payment method churns most?"}]
    answer = ask_question("How is TotalCharges cleaned?", history=history)
    assert answer.sources[0]["section"] == "Data cleaning"


def test_bad_history_is_ignored():
    answer = ask_question("Which payment method churns most?", history=["x", {"role": "system", "content": "hi"}])
    assert "electronic check" in answer.answer.lower()


def test_llm_prompt_gets_history():
    seen = {}

    class Spy(FakeListChatModel):
        def invoke(self, value, *a, **k):
            seen["prompt"] = value.to_string()
            return super().invoke(value, *a, **k)

    history = [{"role": "user", "content": "Which model was selected?"}]
    ask_question("What threshold does it use?", llm=Spy(responses=["0.34"]), history=history)
    assert "User: Which model was selected?" in seen["prompt"]


@pytest.mark.parametrize("method", ["vector", "bm25", "hybrid"])
def test_every_retriever_finds_the_payment_section(method):
    assert retrieve("Which payment method churns most?", method=method)[0][0].metadata["section"] == "Payment method"


def test_unknown_retriever_raises():
    with pytest.raises(ValueError):
        retrieve("tenure", method="magic")
