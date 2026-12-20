from app import app


def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_lists_suggestions():
    html = client().get("/").get_data(as_text=True)
    assert "Customer Churn" in html and "Try asking" in html
    assert "Offline (extractive)" in html


def test_ask_returns_answer_and_sources():
    r = client().post("/ask", json={"question": "Which payment method churns most?"})
    assert r.status_code == 200
    body = r.get_json()
    assert "electronic check" in body["answer"].lower()
    assert body["mode"] == "offline"
    assert body["sources"][0]["section"] == "Payment method"


def test_ask_validation():
    c = client()
    assert c.post("/ask", json={}).status_code == 400
    assert c.post("/ask", data="not json").status_code == 400
    r = c.post("/ask", json={"question": "   "})
    assert r.status_code == 400 and "question" in r.get_json()["error"].lower()


def test_ask_handles_llm_failure(monkeypatch):
    import app as app_module

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(app_module, "ask_question", boom)
    r = client().post("/ask", json={"question": "hello"})
    assert r.status_code == 502


def test_health():
    body = client().get("/health").get_json()
    assert body == {"status": "ok", "mode": "offline", "llm": None, "embeddings": "tfidf", "retrieval": "hybrid"}


def test_ask_with_history_answers_follow_up():
    r = client().post("/ask", json={
        "question": "And contract type?",
        "history": [{"role": "user", "content": "How does tenure affect churn?"},
                    {"role": "assistant", "content": "New customers churn most."}],
    })
    assert r.status_code == 200
    assert r.get_json()["sources"][0]["section"] == "Contract type"


def test_ask_rejects_bad_history():
    r = client().post("/ask", json={"question": "hi", "history": "nope"})
    assert r.status_code == 400
