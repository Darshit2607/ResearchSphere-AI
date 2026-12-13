import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock, call

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import SecretStr, ValidationError

from app.agents import document_research as research, routing
from app.agents.workflow import ResearchContext, research_workflow
from app.core.config import settings
from app.core.errors import Problem
from app.rag import pipeline
from app.rag.ingestion import Chunk
from app.services import documents, vectors
from conftest import pdf_bytes, settled, upload
from test_study_followup import ANALYTICAL, check_analysis, study_pdf


QUESTION = "How do the study design and limitations affect confidence in the reported gains?"
SEARCHES = ["How was the study designed?", "Which limitations affect the gains?"]


def chunk(doc, page, text):
    return Chunk(f"{doc}:{page}", text, dict(document_id=doc, name=f"{doc}.pdf", page=page))


def synthesis(*claims, missing=()):
    return json.dumps({"claims": [{"text": text, "refs": refs} for text, refs in claims], "missing": missing})


def run_graph(ids, history=None, question=QUESTION):
    return asyncio.run(research_workflow.ainvoke(
        {"query": question, "document_ids": ids, "history": history or []},
        context=ResearchContext(AsyncMock()),
    ))


def fake_groq(monkeypatch, *responses):
    replies = iter(responses)
    requests = []

    async def provider(self, messages, **kwargs):
        requests.append(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=next(replies)))])

    monkeypatch.setattr(settings(), "groq_api_key", SecretStr("test-only"))
    monkeypatch.setattr(pipeline.ChatGroq, "_agenerate", provider)
    return requests


@pytest.mark.parametrize("questions", [
    [], ["one"], list("abcdef"), ["one", "   "], ["one", "x" * 301],
    ["Study design?", "  STUDY   design "], ["one", "Fake reference [2]"],
])
def test_rejects_invalid_searches(questions):
    with pytest.raises(ValidationError):
        research.ResearchQueries(subqueries=questions)


@pytest.mark.parametrize("invalid", ["invalid JSON", '{"subqueries":["only one"]}'])
def test_invalid_decomposition_falls_back_to_one_scoped_qa_search(monkeypatch, invalid):
    requests = fake_groq(monkeypatch, '{"intent":"document_research"}', invalid, "Random assignment [1].")
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ["a"])
    retrieve = Mock(return_value=[chunk("a", 1, "Random assignment")])
    monkeypatch.setattr(vectors, "retrieve", retrieve)
    result = run_graph(None)
    retrieve.assert_called_once_with(QUESTION, ["a"])
    assert result["subqueries"] == [] and result["generated_answer"] == "Random assignment [1]."
    assert len(requests) == 3


def test_aggregate_interleaves_and_preserves_cross_document_provenance(monkeypatch):
    first = chunk("a", 1, "Random assignment")
    duplicate = chunk("a", 2, "random   assignment")
    other = chunk("b", 3, first.text)
    last = chunk("b", 4, "Short follow-up")
    monkeypatch.setattr(settings(), "retrieval_context_chars", 2 * len(first.text) + 5)
    hits, refs = research.aggregate({
        "design": [first, duplicate, last], "methods": [other, first],
        "limits": [last], "cost": [],
    })
    assert hits == [first, other, chunk("b", 4, "Short")]
    assert refs == {"design": [1, 3], "methods": [2, 1], "limits": [3], "cost": []}


def test_repeated_research_hits_leave_room_for_results_but_keep_cutoff(client, monkeypatch):
    embeddings = {
        "query": [1.0, 0.0], "summary": [1.0, 0.0], "design": [0.99, 0.1],
        "results": [0.93, 0.36], "unrelated": [0.0, 1.0],
    }
    monkeypatch.setattr(vectors, "embed", lambda texts: [embeddings[t] for t in texts])
    monkeypatch.setattr(settings(), "retrieval_top_k", 2)
    monkeypatch.setattr(settings(), "retrieval_mmr_lambda", 0.75)
    monkeypatch.setattr(settings(), "retrieval_max_distance", 0.75)
    vectors.upsert([chunk("a", 1, "summary"), chunk("b", 1, "design"),
                    chunk("b", 2, "results"), chunk("c", 1, "unrelated")])
    ids = ["a", "b", "c"]
    first = vectors.retrieve("query", ids)
    assert [c.text for c in first] == ["summary", "design"]
    next_hits = vectors.retrieve("query", ids, prior_ids=frozenset(c.id for c in first))
    assert [c.text for c in next_hits] == ["summary", "results"]
    assert vectors.retrieve("query", ids) == first
    assert vectors.retrieve("query", ["c"], prior_ids=frozenset({"a:1"})) == []


def test_stream_research_and_simple_followup_with_real_index(client, monkeypatch):
    ids = []
    for doc, text in [("a", "maple study randomized 120 students"), ("b", "ocean study lasted one week")]:
        identity = upload(client, f"{doc}.pdf", pdf_bytes(text)).json()["id"]
        assert settled(client, identity)["status"] == "Ready"
        ids.append(identity)
    questions = ["Was the maple trial randomized?", "How long was the ocean trial?"]
    requests = fake_groq(
        monkeypatch, '{"intent":"document_research"}', json.dumps({"subqueries": questions}),
        synthesis(("a.pdf randomized 120 students", [1]), ("b.pdf only lasted one week", [2])),
        '{"intent":"document_qa"}', "How many students were in the maple trial?", "120 students [1].",
    )
    retrieve = Mock(wraps=vectors.retrieve)
    monkeypatch.setattr(vectors, "retrieve", retrieve)
    cid = client.post("/api/conversations", json={}).json()["id"]
    url = f"/api/conversations/{cid}"
    response = client.post(url + "/stream", json={"question": QUESTION, "document_ids": ids})
    events = [json.loads(line) for line in response.iter_lines()]
    assert [e["text"] for e in events if e.get("text", "").startswith("Searching")] == [
        "Searching your documents (1/2)", "Searching your documents (2/2)",
    ]
    result = events[-1]["message"]
    assert [(s["ref"], s["document_id"], s["page"]) for s in result["citations"]] == [
        (1, ids[0], 1), (2, ids[1], 1),
    ]
    assert "120 students [1]" in result["content"] and "one week [2]" in result["content"]
    assert retrieve.call_args_list == [call(questions[0], ids), call(questions[1], ids, prior_ids={ids[0]+":0"})]
    assert len(requests) == 3 and "document_research" in requests[0][0].content
    assert QUESTION in requests[1][-1].content
    followup = client.post(url + "/messages", json={"question": "How many students?", "document_ids": ids})
    assert "120 students [1]" in requests[3][-1].content
    assert len(requests) == 6 and followup.json()["content"] == "120 students [1]."
    assert client.get(url + "/messages").json()[1::2] == [result, followup.json()]


def test_study_research_with_overlapping_hits_and_missing_topics(client, monkeypatch):
    # Deterministic page-level embeddings. Generic analytical language misses the
    # cutoff, while costs and follow-up searches match topical but uninformative hits.
    def embed(texts):
        def vector(text):
            lower = text.lower()
            if "percentage points" in lower or "test scores" in lower or lower == "study results":
                axis = 0
            elif "recommends" in lower or "limitations" in lower:
                axis = 1
            elif "university students" in lower or lower.startswith("study design"):
                axis = 2
            elif "ai tutor" in lower:
                axis = 0
            else:
                axis = 3
            return [float(i == axis) for i in range(4)] + [0.1 if "study b" in lower else 0.0]

        return [vector(text) for text in texts]

    monkeypatch.setattr(vectors, "embed", embed)
    ids = []
    for name in ("A", "B"):
        doc = upload(client, f"study_{name.lower()}.pdf", study_pdf(name)).json()["id"]
        assert settled(client, doc)["status"] == "Ready"
        ids.append(doc)
    plans = [
        ["study design", "sample size and participant characteristics", "study limitations",
         "confidence in reported results"],
        ["AI tutor effectiveness test scores", "AI tutor implementation costs", "AI tutor long-term outcomes"],
        ["AI tutors test scores", "AI tutors benefits risks limitations"],
    ]
    drafts = [
        synthesis(("Study A included 120 students", [1]), ("Study B included 200 students", [4]),
                  ("Both single-university settings limit confidence in generalization", [2, 5]),
                  ("Results differed between comparison conditions", [3, 6])),
        synthesis(("Study A reported 18 versus 8 percentage points", [1]),
                  ("Study B reported 6 versus 14 percentage points", [2]), missing=[2, 3]),
        synthesis(("AI tutors can supplement practice with immediate feedback", [2]),
                  ("AI alone was insufficient for complex problems", [4]),
                  ("Single-university samples limit the case for replacement", [2, 4]),
                  ("Measured gains differed between the two studies", [1, 3])),
    ]
    history = []
    for i, question in enumerate(ANALYTICAL):
        requests = fake_groq(monkeypatch, '{"intent":"document_research"}',
                             json.dumps({"subqueries": plans[i]}), drafts[i])
        state = run_graph(ids, history, question)
        check_analysis(i, state, ids)
        assert len(requests) == 3
        if i == 0:
            assert state["research_refs"]["study sample size and participant characteristics"] == []
            assert state["research_refs"]["study results"]
        if i == 2:
            assert "implementation costs" not in requests[1][-1].content
        history.extend([dict(role="user", content=question), dict(role="assistant", content=state["generated_answer"])])


@pytest.fixture
def analytical(monkeypatch):
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ids)
    decision = routing.Classification(intent="document_research")
    monkeypatch.setattr(routing, "classify_intent", AsyncMock(return_value=decision))
    decompose = AsyncMock(return_value=SEARCHES)
    monkeypatch.setattr(research, "decompose", decompose)
    return decompose


def test_selection_and_provider_failures_stop_before_search(monkeypatch, analytical):
    retrieve = AsyncMock()
    monkeypatch.setattr(pipeline, "retrieve_evidence", retrieve)
    assert "Select at least one ready document" in run_graph([])["generated_answer"]
    analytical.assert_not_awaited()
    analytical.side_effect = Problem(429, "Rate limited")
    assert run_graph(["a"])["errors"] == [{"status": 429, "message": "Rate limited"}]
    retrieve.assert_not_awaited()


def test_five_standalone_searches_one_history_pass_and_bounded_context(monkeypatch):
    questions = [f"Aspect {i}?" for i in range(5)]
    requests = fake_groq(monkeypatch, '{"intent":"document_research"}',
                         json.dumps({"subqueries": questions}), synthesis(("Results", [1, 2, 3, 4, 5])))
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ids)
    retrieve = Mock(side_effect=[
        [chunk("a", i * 4 + j, f"Result {i}/{j}") for j in range(4)] for i in range(5)
    ])
    monkeypatch.setattr(vectors, "retrieve", retrieve)
    state = run_graph(["a"], [{"role": "user", "content": "Prior topic"}], "How do those limitations affect it?")
    assert len(requests) == 3 and "Prior topic" in requests[1][-1].content
    assert [c.args for c in retrieve.call_args_list] == [(q, ["a"]) for q in questions]
    assert len(retrieve.call_args.kwargs["prior_ids"]) == 16
    assert len(state["retrieved_evidence"]) == research.MAX_CHUNKS
    assert [refs[0] for refs in state["research_refs"].values()] == [1, 2, 3, 4, 5]


def test_partial_support_flags_empty_and_irrelevant_results(monkeypatch, analytical):
    analytical.return_value = [*SEARCHES, "What did it cost?"]
    design = chunk("a", 1, "Random assignment")
    monkeypatch.setattr(vectors, "retrieve", Mock(side_effect=[[design], [], [design]]))
    requests = fake_groq(monkeypatch, synthesis(("Random assignment", [1]), missing=[2, 3]))
    state = run_graph(["a"])
    assert state["citations"] == [pipeline.source_for(1, design)]
    answer = state["generated_answer"]
    assert "Random assignment [1]." in answer and "MISSING" not in answer
    assert SEARCHES[1] in answer and "What did it cost?" in answer and SEARCHES[0] not in answer
    assert len(requests) == 1


@pytest.mark.parametrize("complete", [True, False])
def test_omitted_aspect_gets_one_retry_then_a_gap_instead_of_a_fake_citation(monkeypatch, analytical, complete):
    design = chunk("a", 1, "Random assignment")
    limits = chunk("b", 2, "One week")
    monkeypatch.setattr(vectors, "retrieve", Mock(side_effect=[[design], [limits]]))
    partial = synthesis(("Random assignment", [1]))
    retry = synthesis(("Random assignment", [1]), ("Only one week", [2])) if complete else partial
    requests = fake_groq(monkeypatch, partial, retry)
    state = run_graph(["a", "b"])
    assert len(requests) == 2
    assert (SEARCHES[1] in state["generated_answer"]) is not complete
    assert [s.ref for s in state["citations"]] == ([1, 2] if complete else [1])


@pytest.mark.parametrize(("hits", "draft", "calls"), [
    (False, "", 0), (True, synthesis(("Invalid", [2])), 1),
    (True, synthesis(("Uncited", [])), 2), (True, synthesis(("Cited. Uncited", [1])), 2),
    (True, synthesis(("First; second", [1])), 2), (True, synthesis(("Injected [99]", [1])), 2),
    (True, synthesis(("Cited", [1]), missing=["2 fabricated claim"]), 2),
])
def test_empty_or_unsupported_answer_abstains(monkeypatch, analytical, hits, draft, calls):
    evidence = [chunk("a", 1, "Random assignment")] if hits else []
    monkeypatch.setattr(vectors, "retrieve", Mock(return_value=evidence))
    requests = fake_groq(monkeypatch, draft, draft)
    state = run_graph(["a"])
    assert len(requests) == calls
    assert (state["generated_answer"], state["citations"]) == (pipeline.INSUFFICIENT, [])


@pytest.mark.parametrize("stage", ["decompose", "search", "compose"])
def test_cancellation_stops_remaining_work(monkeypatch, analytical, stage):
    async def cancel():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def block(*args, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        if stage == "decompose":
            analytical.side_effect = block
        retrieve = AsyncMock(return_value=("query", [chunk("a", 1, "Result")]))
        if stage == "search":
            retrieve.side_effect = block
        generate = AsyncMock(side_effect=block)
        monkeypatch.setattr(pipeline, "retrieve_evidence", retrieve)
        monkeypatch.setattr(pipeline, "research_draft", generate)
        task = asyncio.create_task(research_workflow.ainvoke(
            {"query": QUESTION, "document_ids": ["a"], "history": []},
            context=ResearchContext(AsyncMock()),
        ))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
        assert retrieve.await_count == {"decompose": 0, "search": 1, "compose": 2}[stage]
        assert generate.await_count == int(stage == "compose")

    asyncio.run(cancel())


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Opt-in Groq research check")
def test_live_standalone_topic_is_a_simple_lookup():
    assert asyncio.run(routing.classify_intent("ocean?", [])).intent == "document_qa"


@pytest.mark.skipif(os.getenv("RUN_LIVE_RAG_TESTS") != "1", reason="Opt-in Groq research check")
def test_live_document_research(monkeypatch):
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ids)
    hits = [chunk("a", 1, "Students were randomly assigned to tutoring or usual teaching. "
                  "Tutored students improved by 12 percentage points more than controls."),
            chunk("a", 2, "The trial lasted only one week at a single school. "
                  "The authors caution that longer-term gains remain uncertain.")]
    retrieve = Mock(return_value=hits)
    monkeypatch.setattr(vectors, "retrieve", retrieve)
    state = run_graph(["a"])
    assert state["intent"] == "document_research"
    assert 2 <= len(state["subqueries"]) == retrieve.call_count <= 5
    assert {s.page for s in state["citations"]} == {1, 2}, state["generated_answer"]
