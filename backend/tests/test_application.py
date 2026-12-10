import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.errors import Problem
from app.main import app
from app.rag import pipeline
from app.services import chat, documents, vectors
from app.services.vectors import embed as production_embed
from conftest import pdf_bytes, settled, upload


def test_ingest_retrieve_duplicate_and_delete(client):
    data = pdf_bytes("maple leaf", "maple seeds")
    response = upload(client, "../notes.pdf", data)
    assert response.status_code == 202
    identity = response.json()["id"]
    doc = settled(client, identity)
    assert (doc["name"], doc["pages"], doc["chunks"], doc["status"]) == (
        "notes.pdf",
        2,
        2,
        "Ready",
    )
    assert upload(client, "renamed.pdf", data).status_code == 409
    other = upload(client, "marine.pdf", pdf_bytes("ocean currents")).json()["id"]
    assert settled(client, other)["status"] == "Ready"
    assert (
        vectors.retrieve("ocean", [identity, other])[0].metadata["document_id"] == other
    )
    assert all(
        c.metadata["document_id"] == identity
        for c in vectors.retrieve("ocean", [identity])
    )
    documents.process(identity)
    assert vectors.collection().count() == 3
    preview = client.get(f"/api/documents/{identity}/preview")
    assert (
        preview.content == data and "inline" in preview.headers["content-disposition"]
    )
    assert client.get("/api/dashboard").json()["chunks"] == 3
    assert client.delete(f"/api/documents/{identity}").status_code == 204
    assert not documents.path_for(identity).exists()
    assert vectors.collection().count() == 1
    assert client.get(f"/api/documents/{identity}").status_code == 404


@pytest.mark.parametrize("data", [b"%PDF-broken", pdf_bytes(""), pdf_bytes()])
def test_unreadable_files_have_actionable_failure(client, data):
    doc = settled(client, upload(client, "bad.pdf", data).json()["id"])
    assert doc["status"] == "Failed" and doc["chunks"] == 0 and doc["error"]


def test_input_errors_and_origin(client):
    assert upload(client, "x.txt", b"hello").status_code == 415
    assert upload(client, "x.pdf", b"hello").status_code == 415
    assert upload(client, "x.pdf", b"").status_code == 422
    assert upload(client, "long.pdf", b"%PDF-" + b"x" * 1048576).status_code == 413
    assert client.get("/api/documents").json() == []
    assert client.post("/api/conversations", json={"title": " "}).status_code == 422
    assert (
        client.post(
            "/api/conversations",
            json={},
            headers={"Origin": "https://untrusted.example"},
        ).status_code
        == 403
    )
    assert client.get("/api/conversations/missing/messages").status_code == 404


def test_chat_stream_persistence_history_and_citation_snapshot(client, monkeypatch):
    identity = upload(client, "forest.pdf", pdf_bytes("maple seeds")).json()["id"]
    assert settled(client, identity)["status"] == "Ready"
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"
    prompts = []

    async def generate(prompt, values):
        prompts.append((prompt, values))
        return (
            "Which maple seeds were found?"
            if prompt is pipeline.REWRITE
            else "Maple seeds were found [1]."
        )

    monkeypatch.setattr(pipeline, "generate", generate)
    payload = {"question": "What maple material was found?", "document_ids": [identity]}
    assert (
        client.post(
            url + "/messages", json={"question": "?", "document_ids": ["missing"]}
        ).status_code
        == 422
    )
    events = [
        json.loads(line)
        for line in client.post(url + "/stream", json=payload).iter_lines()
    ]
    assert events[0]["type"] == "status" and events[-1]["type"] == "answer"
    assert events[-1]["message"]["citations"][0]["excerpt"] == "maple seeds"
    assert (
        client.post(url + "/messages", json={"question": "Which seeds?"}).status_code
        == 200
    )
    assert [p for p, _ in prompts] == [
        pipeline.ANSWER,
        pipeline.REWRITE,
        pipeline.ANSWER,
    ]
    assert payload["question"] in prompts[1][1]["history"]
    assert (
        client.patch(url, json={"title": "Forest notes"}).json()["title"]
        == "Forest notes"
    )
    assert client.delete("/api/documents/" + identity).status_code == 204
    with TestClient(app) as restarted:
        messages = restarted.get(url + "/messages").json()
        assert len(messages) == 4 and messages[1]["citations"][0]["document_id"] is None
        assert messages[1]["citations"][0]["excerpt"] == "maple seeds"
        stats = restarted.get("/api/dashboard").json()
        assert (
            stats["questions"] == 2
            and stats["conversations"] == 1
            and stats["documents"] == 0
        )
        assert restarted.delete(url).status_code == 204
        assert restarted.get("/api/dashboard").json()["questions"] == 0


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Uses real embeddings and Groq")
def test_live_study_a_corrects_participant_count_after_abstentions(client, monkeypatch):
    monkeypatch.setattr(vectors, "embed", production_embed)
    # Load the encoder before starting the timed background ingestion check.
    vectors._model()
    fixture = os.getenv("STUDY_A_TEST_PDF")
    data = Path(fixture).read_bytes() if fixture else pdf_bytes(
        "AI Tutors in Education: Study A. A fictional study of 120 university students over 8 weeks.",
        "Study A results. The AI tutor group improved by 18 percentage points.",
        "Study A limitations include a short study duration and a single university.",
    )
    identity = upload(client, "study_a.pdf", data).json()["id"]
    assert settled(client, identity)["status"] == "Ready"

    def ask(cid, question):
        response = client.post(
            f"/api/conversations/{cid}/stream",
            json={"question": question, "document_ids": [identity]},
        )
        response.raise_for_status()
        event = json.loads(response.text.splitlines()[-1])
        assert event["type"] == "answer", event
        return event["message"]

    saved_questions = (
        "Who is the current CEO of Google?",
        "What was the total financial budget of both studies?",
    )
    for prior_questions in ((), saved_questions):
        cid = client.post("/api/conversations", json={}).json()["id"]
        for question in prior_questions:
            missing = ask(cid, question)
            assert missing["content"] == pipeline.INSUFFICIENT and not missing["citations"]
        answer = ask(cid, "Why did Study A involve 500 students?")
        assert re.search(r"\b120\b", answer["content"])
        assert any(
            s["document_id"] == identity
            and s["page"] == 1
            and "120 university students" in s["excerpt"]
            and f"[{s['ref']}]" in answer["content"]
            for s in answer["citations"]
        )
        persisted = client.get(f"/api/conversations/{cid}/messages").json()[-1]
        assert persisted == answer


def test_provider_errors_are_reported_without_partial_turn(client, monkeypatch):
    async def fail(*args):
        raise Problem(429, "Provider rate limit reached.")

    monkeypatch.setattr(chat, "answer", fail)
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"
    response = client.post(url + "/messages", json={"question": "Hello?"})
    assert response.status_code == 429 and "error" in response.json()
    stream = client.post(url + "/stream", json={"question": "Hello?"})
    assert json.loads(stream.text.splitlines()[-1])["status"] == 429
    assert client.get(url + "/messages").json() == [] and cid not in chat.active
