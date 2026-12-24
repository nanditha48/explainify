"""HTTP-level tests: request in, status code + JSON out, with a scripted fake Ollama."""

import random

import httpx
import pytest

from app.schemas.quiz import QuizRequest
from app.services.explanation_service import generate_quiz
from tests.conftest import VALID_EXPLANATION, VALID_QUIZ, FakeOllama, chat_reply


def test_explain_returns_camel_case_explanation(make_client):
    client = make_client(FakeOllama(chat_reply(VALID_EXPLANATION)))
    r = client.post("/api/explain", json={"topic": "  Machine Learning ", "style": "like_im_five"})

    assert r.status_code == 200
    body = r.json()
    assert body["topic"] == "Machine Learning"  # from the request, trimmed
    assert body["style"] == "eli5"
    assert body["source"] == "llm"
    assert body["model"] == "test-model"
    assert body["keyTakeaways"] == VALID_EXPLANATION["key_takeaways"]
    assert body["followUpQuestions"] == VALID_EXPLANATION["follow_up_questions"]


def test_style_reaches_the_prompt(make_client):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    make_client(fake).post("/api/explain", json={"topic": "Gravity", "style": "technical"})
    assert "Style: Technical" in fake.chat_requests[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "body, message",
    [
        ({"topic": "   ", "style": "simple"}, "Enter a topic you'd like explained."),
        ({"topic": "Gravity", "style": "pirate"}, "Unsupported style 'pirate'"),
        ({"style": "simple"}, "topic: Field required"),
        ({"topic": 42}, "topic: Input should be a valid string"),
    ],
)
def test_invalid_requests_get_422_with_readable_message(make_client, body, message):
    fake = FakeOllama(chat_reply(VALID_EXPLANATION))
    r = make_client(fake).post("/api/explain", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"
    assert message in r.json()["error"]["message"]
    assert fake.chat_requests == []  # invalid input never reaches the model


def test_malformed_json_body_is_422(make_client):
    r = make_client(FakeOllama(chat_reply(VALID_EXPLANATION))).post(
        "/api/explain", content="{oops", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422


@pytest.mark.parametrize(
    "reply, status, code",
    [
        (httpx.ConnectError, 503, "llm_unavailable"),
        (httpx.ReadTimeout, 504, "llm_timeout"),
        ((404, {"error": "model not found"}), 503, "model_not_found"),
        (chat_reply("not json at all"), 502, "llm_bad_response"),
    ],
)
def test_llm_failures_map_to_status_codes(make_client, reply, status, code):
    r = make_client(FakeOllama(reply)).post("/api/explain", json={"topic": "Gravity"})
    assert r.status_code == status
    assert r.json()["error"]["code"] == code
    assert r.json()["error"]["message"]


def test_quiz_endpoint(make_client):
    fake = FakeOllama(chat_reply(VALID_QUIZ))
    r = make_client(fake).post(
        "/api/quiz", json={"topic": "ML", "explanation": "Machine learning finds patterns in data."}
    )
    assert r.status_code == 200
    questions = r.json()["questions"]
    assert len(questions) == 5
    for n, q in enumerate(questions):
        assert len(q["options"]) == 4
        assert q["options"][q["correctIndex"]] == f"right {n}"  # still right after shuffling
    assert "Machine learning finds patterns" in fake.chat_requests[0]["messages"][1]["content"]


def test_quiz_default_request_is_unchanged_by_the_new_options(make_client):
    """Stage 3 added optional difficulty and questionCount. Without them (the web app), the
    prompt, the schema Ollama is constrained by and the response are what they were."""
    from app.schemas.quiz import QuizDraft

    fake = FakeOllama(chat_reply(VALID_QUIZ))
    r = make_client(fake).post(
        "/api/quiz", json={"topic": "ML", "explanation": "Machine learning finds patterns in data."}
    )
    sent = fake.chat_requests[0]
    assert sent["messages"][1]["content"].endswith(
        "Write 5 multiple-choice questions about this explanation as JSON:\n"
        '{"questions": [{"question": "...", "options": ["...", "...", "...", "..."], '
        '"correct_index": 0, "rationale": "..."}]}\n\n'
        '- "correct_index" is the 0-based position of the correct option.\n'
        '- "rationale" is one sentence explaining why the correct option is right.'
    )
    assert sent["format"] == QuizDraft.model_json_schema()
    assert set(r.json()) == {"topic", "questions", "model"}


def test_quiz_question_count_and_difficulty_over_rest(make_client):
    three = {"questions": VALID_QUIZ["questions"][:3]}
    fake = FakeOllama(chat_reply(three))
    r = make_client(fake).post("/api/quiz", json={
        "topic": "ML", "explanation": "Machine learning finds patterns in data.",
        "questionCount": 3, "difficulty": "easy",
    })
    assert r.status_code == 200 and len(r.json()["questions"]) == 3
    prompt = fake.chat_requests[0]["messages"][1]["content"]
    assert "Write 3 multiple-choice questions" in prompt and prompt.endswith("Difficulty: easy. Ask about "
                                                                           "the main ideas, stated directly in the explanation.")


@pytest.mark.parametrize("extra", [{"questionCount": 2}, {"questionCount": 8}, {"difficulty": "extreme"}])
def test_quiz_rejects_invalid_options(make_client, extra):
    fake = FakeOllama(chat_reply(VALID_QUIZ))
    r = make_client(fake).post(
        "/api/quiz", json={"topic": "ML", "explanation": "Machine learning finds patterns in data.", **extra}
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert fake.chat_requests == []


def test_quiz_rejects_missing_explanation(make_client):
    r = make_client(FakeOllama(chat_reply(VALID_QUIZ))).post("/api/quiz", json={"topic": "ML"})
    assert r.status_code == 422


@pytest.mark.anyio
async def test_quiz_shuffle_spreads_correct_answers_across_positions():
    request = QuizRequest(topic="ML", explanation="Machine learning finds patterns in data.")
    quiz = await generate_quiz(FakeOllama(chat_reply(VALID_QUIZ)).client(), request, random.Random(3))
    positions = {q.correct_index for q in quiz.questions}
    assert len(positions) > 1  # the model always said 0; the server moved them


def test_health_ok_and_degraded(make_client):
    ok = make_client(FakeOllama(chat_reply({}))).get("/api/health").json()
    assert ok == {"status": "ok", "ollama_reachable": True, "model": "test-model",
                  "model_available": True, "detail": None}

    missing = make_client(FakeOllama(chat_reply({}), models=["other:latest"])).get("/api/health").json()
    assert missing["status"] == "degraded" and missing["model_available"] is False
    assert "ollama pull test-model" in missing["detail"]


def test_cors_allows_the_angular_dev_origin(make_client):
    r = make_client(FakeOllama(chat_reply({}))).options(
        "/api/explain",
        headers={"Origin": "http://localhost:4200", "Access-Control-Request-Method": "POST"},
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:4200"


def test_unexpected_errors_use_the_same_error_shape(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api.deps import get_llm
    from app.main import create_app

    class Broken:
        model = "x"

        async def generate_structured(self, *args):
            raise RuntimeError("bug")

    app = create_app()
    app.dependency_overrides[get_llm] = lambda: Broken()
    r = TestClient(app, raise_server_exceptions=False).post("/api/explain", json={"topic": "Gravity"})
    assert r.status_code == 500
    assert r.json() == {"error": {"code": "internal_error",
                                  "message": "Something went wrong on the server. Please try again."}}
