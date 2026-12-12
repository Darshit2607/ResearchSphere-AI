import asyncio
from uuid import uuid4

import pytest
from starlette.requests import Request

from app.api.routes import stream
from app.core.errors import Problem
from app.rag import pipeline
from app.schemas import Question
from app.services import chat
from conftest import pdf_bytes, settled, upload


def test_repeated_disconnect_during_response_write_releases_chat(client, monkeypatch, qa_classifier):
    doc = upload(client, "maple.pdf", pdf_bytes("maple seeds")).json()["id"]
    assert settled(client, doc)["status"] == "Ready"
    cid = client.post("/api/conversations", json={}).json()["id"]
    question = Question(question="Which maple seeds?", document_ids=[doc])
    scope = {"type": "http", "method": "POST", "asgi": {"version": "3.0", "spec_version": "2.3"}}

    async def disconnect():
        generating = asyncio.Event()
        writing = asyncio.Event()
        cancelled = asyncio.Event()

        async def provider(*_):
            generating.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def receive():
            await generating.wait()
            await writing.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b"Reading sources" in message.get("body", b""):
                writing.set()
                await asyncio.Future()

        monkeypatch.setattr(pipeline, "generate", provider)
        response = await stream(cid, question, Request(scope, receive))
        await asyncio.wait_for(response(scope, receive, send), timeout=5)
        assert cancelled.is_set()
        assert cid not in chat.active

    for _ in range(2):
        asyncio.run(disconnect())
    url = f"/api/conversations/{cid}/messages"
    assert client.get(url).json() == []

    async def complete(*_):
        return "Maple seeds [1]."

    monkeypatch.setattr(pipeline, "generate", complete)
    reply = client.post(url, json=question.model_dump())
    assert reply.status_code == 200
    assert reply.json()["citations"][0]["excerpt"] == "maple seeds"
    assert [m["content"] for m in client.get(url).json()] == [question.question, "Maple seeds [1]."]


def test_immediate_retry_replaces_only_its_own_stopped_turn(client, monkeypatch):
    cid = client.post("/api/conversations", json={}).json()["id"]
    question = Question(question="Question?")
    request = Request({"type": "http"})

    async def retry():
        started = asyncio.Event()

        async def generate(*_):
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(chat, "answer", generate)
        token = uuid4()
        first = await stream(cid, question, request, turn_id=token)
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(Problem) as busy:
            await stream(cid, question, request, replaces=uuid4())
        assert busy.value.status == 409
        second = await stream(cid, question, request, turn_id=uuid4(), replaces=token)
        assert first.turn.task.cancelled()
        # A delayed disconnect from the first stream must leave its successor alone.
        await first.turn.stop(cid)
        assert chat.active[cid] is second.turn
        await second.turn.stop(cid)
        assert cid not in chat.active

    asyncio.run(retry())
