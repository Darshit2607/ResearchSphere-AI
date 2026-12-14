import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import SecretStr

from app.agents import routing, web_research
from app.agents.workflow import ResearchContext, research_workflow
from app.core.config import settings
from app.core.errors import Problem
from app.rag import intelligence, pipeline
from app.rag.ingestion import Chunk
from app.services import documents
from conftest import pdf_bytes, settled, upload

WEB_QUESTION = "Search the web for the difference between LangChain and LangGraph."


def run_graph(query, ids, history=None):
    return asyncio.run(research_workflow.ainvoke(
        {"query": query, "document_ids": ids, "history": history or []},
        context=ResearchContext(AsyncMock()),
    ))


@pytest.mark.parametrize("output", ['{"intent":"comparison"}', '{"intent":"unknown"}', 'invalid JSON', None])
def test_classifier_schema_and_safe_fallback(monkeypatch, output):
    question = "Compare them."
    history = [{"role": "user", "content": "I uploaded two studies."}]

    async def provider(self, messages, **kwargs):
        assert question in messages[-1].content and history[0]["content"] in messages[-1].content
        if output is None:
            raise TimeoutError()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=output))])

    monkeypatch.setattr(settings(), "groq_api_key", SecretStr("test-only"))
    monkeypatch.setattr(pipeline.ChatGroq, "_agenerate", provider)
    state = run_graph(question, [], history)
    expected = "comparison" if output == '{"intent":"comparison"}' else "document_qa"
    assert state["intent"] == expected
    if expected == "document_qa":
        assert "Select at least one ready document" in state["generated_answer"]
    assert state["citations"] == [] and state["errors"] == []


@pytest.mark.parametrize("ids", [[], ["a", "b"]])
@pytest.mark.parametrize("failure", [Problem(429, "Rate limited"), TimeoutError()])
def test_explicit_web_request_bypasses_unavailable_classifier_twice(monkeypatch, ids, failure):
    classifier = Mock(side_effect=failure)
    resolve = Mock(side_effect=AssertionError("Unexpected document access"))
    web = AsyncMock(return_value=("Web answer", []))
    monkeypatch.setattr(pipeline, "chat_model", classifier)
    monkeypatch.setattr(documents, "ready_selection", resolve)
    monkeypatch.setattr(web_research, "answer", web)
    history = [{"role": "user", "content": WEB_QUESTION},
               {"role": "assistant", "content": "Select at least one ready document to answer this question."}]
    for previous in ([], history):
        state = run_graph(WEB_QUESTION, ids, previous)
        assert state["intent"] == "web_research" and state["generated_answer"] == "Web answer"
    assert web.await_count == 2
    classifier.assert_not_called()
    resolve.assert_not_called()


@pytest.mark.parametrize("query", [
    "  Could you please SEARCH   THE WEB for Python releases?",
    "Please search online for recent papers.",
    "Look on the web for recent papers.",
    "Use the internet to find the current release.",
    "Search the internet for LangGraph.",
    "Web search: recent RAG research",
    "Look up the latest Python release online.",
])
def test_explicit_web_commands_skip_classification(monkeypatch, query):
    model = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(pipeline, "chat_model", model)
    assert asyncio.run(routing.classify_intent(query, [])).intent == "web_research"
    model.assert_not_called()


@pytest.mark.parametrize("query", [
    "What does the PDF say about web search?",
    "Do not search the web. Summarize what the document says.",
    "Search the selected documents for LangGraph.",
    "Search the web section of the uploaded PDF.",
    "Find where the PDF says to search online.",
])
def test_web_mentions_do_not_bypass_document_routing(monkeypatch, query):
    model = Mock(side_effect=Problem(429, "Rate limited"))
    monkeypatch.setattr(pipeline, "chat_model", model)
    history = [{"role": "user", "content": WEB_QUESTION}]
    assert asyncio.run(routing.classify_intent(query, history)).intent == "document_qa"
    model.assert_called_once()


def test_groq_rate_limit_during_web_planning_reaches_user(monkeypatch):
    monkeypatch.setattr(settings(), "groq_api_key", SecretStr("test-only"))
    monkeypatch.setattr(settings(), "tavily_api_key", SecretStr("test-only"))
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.org"))
    provider = AsyncMock(side_effect=pipeline.RateLimitError("private detail", response=response, body=None))
    monkeypatch.setattr(pipeline.ChatGroq, "_agenerate", provider)
    search = AsyncMock()
    monkeypatch.setattr(web_research, "search", search)
    state = run_graph(WEB_QUESTION, [])
    assert state["intent"] == "web_research" and not state.get("generated_answer")
    assert state["errors"] == [{"status": 429, "message": "Groq rate limit reached. Wait a moment and try again."}]
    provider.assert_awaited_once()
    search.assert_not_awaited()


def test_classifier_outage_still_allows_grounded_document_answer(monkeypatch):
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ids)
    monkeypatch.setattr(pipeline, "chat_model", Mock(side_effect=TimeoutError()))
    chunk = Chunk("a:0", "Maple seeds.", dict(document_id="a", name="a.pdf", page=1))
    retrieve = Mock(return_value=[chunk])
    monkeypatch.setattr(pipeline.vectors, "retrieve", retrieve)
    monkeypatch.setattr(pipeline, "generate", AsyncMock(return_value="Maple seeds [1]."))
    state = run_graph("Which seeds?", ["a"])
    retrieve.assert_called_once_with("Which seeds?", ["a"])
    assert state["intent"] == "document_qa" and state["generated_answer"] == "Maple seeds [1]."
    assert state["citations"] == [pipeline.source_for(1, chunk)]


@pytest.mark.parametrize(("intent", "ids", "fragment"), [
    ("summarization", [], "Select one"), ("summarization", ["a", "b"], "Select one"),
    ("comparison", ["a"], "Select 2 to 8"), ("comparison", ["a", "a"], "distinct"),
    ("comparison", list("abcdefghi"), "Select 2 to 8"),
    ("web_research", [], "TAVILY_API_KEY"),
    ("research_report", [], "Research report generation is not yet implemented"),
    ("general_chat", [], "I can answer questions"),
])
def test_routes_without_document_processing(monkeypatch, intent, ids, fragment):
    monkeypatch.setattr(settings(), "tavily_api_key", SecretStr(""))
    resolve = Mock(side_effect=lambda ids: ids)
    monkeypatch.setattr(documents, "ready_selection", resolve)
    monkeypatch.setattr(routing, "classify_intent", AsyncMock(return_value=routing.Classification(intent=intent)))
    for module, method in [(intelligence, "summarize"), (intelligence, "compare"), (pipeline, "retrieve_evidence")]:
        monkeypatch.setattr(module, method, AsyncMock(side_effect=AssertionError("Unexpected document access")))
    state = run_graph("request", ids)
    assert state["intent"] == intent and fragment in state["generated_answer"]
    assert state["citations"] == [] and state["errors"] == []
    if intent in {"general_chat", "web_research", "research_report"}:
        resolve.assert_not_called()


def test_chat_routes_reports_and_factual_followup_with_citations(client, monkeypatch):
    ids = []
    for name in ("A", "B"):
        doc = upload(client, name + ".pdf", pdf_bytes("maple design", "maple results " + name)).json()["id"]
        assert settled(client, doc)["status"] == "Ready"
        ids.append(doc)
    classifier = AsyncMock(side_effect=[
        routing.Classification(intent="summarization", summary_mode="detailed"),
        routing.Classification(intent="comparison"),
        routing.Classification(intent="document_qa"),
    ])
    monkeypatch.setattr(routing, "classify_intent", classifier)

    async def structured(schema, task, evidence):
        if schema is intelligence.ComparisonSections:
            return schema(common_concepts=[], major_differences=[], contradictory_findings=[],
                          unique_contributions=[], overall_conclusions=[])
        fact = dict(text=evidence[1]["text"], refs=evidence[1]["refs"])
        if schema is intelligence.DocumentParameters:
            fact["parameter"] = "Results"
        else:
            assert task == intelligence.INSTRUCTIONS["detailed"]
        return schema(points=[fact])

    monkeypatch.setattr(intelligence, "structured", structured)
    generate = AsyncMock(side_effect=["What were the maple results?", "Maple was studied [1]."])
    monkeypatch.setattr(pipeline, "generate", generate)
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"

    def ask(question, selection):
        response = client.post(url + "/stream", json={"question": question, "document_ids": selection})
        event = json.loads(response.text.splitlines()[-1])
        assert event["type"] == "answer", event
        return event["message"]

    summary = ask("Give me a detailed summary.", ids[:1])
    assert "maple results A [2]" in summary["content"]
    assert [(s["ref"], s["page"]) for s in summary["citations"]] == [(2, 2)]
    comparison = ask("Now compare both studies.", ids)
    assert {s["ref"] for s in comparison["citations"]} == {2, 4}
    for source in comparison["citations"]:
        assert f"{source['name']}: {source['excerpt']} [{source['ref']}]" in comparison["content"]
    followup = ask("And what did it measure?", ids[:1])
    assert followup["citations"][0]["document_id"] == ids[0]
    assert generate.await_args_list[0].args[0] is pipeline.REWRITE
    assert classifier.await_args.args[1][-1]["content"] == comparison["content"]
    assert client.get(url + "/messages").json()[1::2] == [summary, comparison, followup]


def test_comparison_validates_explicit_ids_before_analysis(client, monkeypatch):
    ids = []
    for name in ("a", "b"):
        doc = upload(client, name + ".pdf", pdf_bytes(name)).json()["id"]
        assert settled(client, doc)["status"] == "Ready"
        ids.append(doc)
    monkeypatch.setattr(routing, "classify_intent", AsyncMock(return_value=routing.Classification(intent="comparison")))
    compare = AsyncMock()
    monkeypatch.setattr(intelligence, "compare", compare)
    cid = client.post("/api/conversations", json={}).json()["id"]
    response = client.post(f"/api/conversations/{cid}/messages", json={
        "question": "Compare these.", "document_ids": [*ids, ids[0]],
    })
    assert response.status_code == 200 and "distinct" in response.json()["content"]
    compare.assert_not_awaited()


@pytest.mark.parametrize("endpoint", ["messages", "stream"])
def test_new_chat_routes_before_requiring_ready_documents(client, monkeypatch, endpoint):
    monkeypatch.setattr(settings(), "tavily_api_key", SecretStr(""))
    ready = upload(client, "ready.pdf", pdf_bytes("maple seeds")).json()["id"]
    assert settled(client, ready)["status"] == "Ready"
    failed = upload(client, "empty.pdf", pdf_bytes("")).json()["id"]
    assert settled(client, failed)["status"] == "Failed"
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"
    classifier = AsyncMock()
    monkeypatch.setattr(routing, "classify_intent", classifier)
    generate = AsyncMock(side_effect=AssertionError("Unexpected generation"))
    monkeypatch.setattr(pipeline, "generate", generate)
    resolve = Mock(wraps=documents.ready_selection)
    monkeypatch.setattr(documents, "ready_selection", resolve)

    cases = [
        ("general_chat", [], "I can answer questions"),
        ("web_research", [failed], "TAVILY_API_KEY"),
        ("research_report", ["deleted"], "Research report generation is not yet implemented"),
        ("document_qa", [], "Select at least one ready document"),
        ("document_qa", [ready, failed], "Select at least one ready document"),
        ("summarization", [], "Select one ready document"),
        ("summarization", [failed], "Select one ready document"),
        ("comparison", [], "Select 2 to 8 distinct ready documents"),
        ("comparison", [ready, failed], "Select 2 to 8 distinct ready documents"),
    ]
    history = []
    for intent, ids, expected in cases:
        resolve.reset_mock()
        classifier.return_value = routing.Classification(intent=intent)
        response = client.post(f"{url}/{endpoint}", json={"question": intent, "document_ids": ids})
        assert response.status_code == 200
        if endpoint == "stream":
            events = [json.loads(line) for line in response.iter_lines()]
            assert any(e.get("text") == "Understanding your question" for e in events)
            assert events[-1]["type"] == "answer"
            answer = events[-1]["message"]
        else:
            answer = response.json()
        assert expected in answer["content"] and answer["citations"] == []
        assert classifier.await_args.args == (intent, history[-12:])
        if intent in {"general_chat", "web_research", "research_report"}:
            resolve.assert_not_called()
        history.extend([{"role": "user", "content": intent}, {"role": "assistant", "content": answer["content"]}])
    assert [m["content"] for m in client.get(url + "/messages").json()] == [m["content"] for m in history]
    generate.assert_not_awaited()


def test_cancelling_classification_does_not_start_fallback(monkeypatch):
    async def cancel():
        started = asyncio.Event()

        async def invoke(*_):
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(settings(), "groq_api_key", SecretStr("test-only"))
        monkeypatch.setattr(pipeline, "invoke", invoke)
        retrieve = AsyncMock()
        monkeypatch.setattr(pipeline, "retrieve_evidence", retrieve)
        task = asyncio.create_task(research_workflow.ainvoke(
            {"query": "Question?", "document_ids": ["a"], "history": []},
            context=ResearchContext(AsyncMock()),
        ))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        retrieve.assert_not_awaited()

    asyncio.run(cancel())


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Opt-in Groq classification checks")
@pytest.mark.parametrize(("question", "expected"), [
    ("How many took part?", "document_qa"),
    ("Give me a short summary of the selected study.", "summarization"),
    ("Compare the two papers side by side.", "comparison"),
    ("Search the web for newer papers.", "web_research"),
    ("Write a full research report about this topic.", "research_report"),
    ("Hi, what can you do?", "general_chat"),
])
def test_live_intent_with_prior_summary(question, expected):
    history = [{"role": "user", "content": "Summarize the study."},
               {"role": "assistant", "content": "It examined mathematics tutoring [1]."}]
    assert asyncio.run(routing.classify_intent(question, history)).intent == expected
