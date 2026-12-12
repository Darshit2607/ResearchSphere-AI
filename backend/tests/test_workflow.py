import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from app.agents.workflow import ResearchContext, ResearchInput, answer, research_workflow
from app.core.errors import Problem
from app.rag import pipeline
from app.rag.ingestion import Chunk
from app.services import documents

pytestmark = pytest.mark.usefixtures("qa_classifier")


@pytest.fixture(autouse=True)
def ready_selection(monkeypatch):
    # These graph unit tests supply synthetic ready IDs directly.
    monkeypatch.setattr(documents, "ready_selection", lambda ids: ids)


def passage(page):
    return Chunk(str(page), f"Page {page} excerpt", dict(document_id="a", name="a.pdf", page=page))


def test_graph_retrieves_then_composes_from_ordered_evidence(monkeypatch):
    hits = [passage(3), passage(1)]
    retrieve = Mock(return_value=hits)
    generate = AsyncMock(side_effect=["What did study A report?", "Its finding 【2】."])
    monkeypatch.setattr(pipeline.vectors, "retrieve", retrieve)
    monkeypatch.setattr(pipeline, "generate", generate)
    progress = AsyncMock()
    request = ResearchInput(
        query="What did it report?", document_ids=["a"],
        history=[{"role": "user", "content": "Study A"}],
    )

    async def transitions():
        return [
            update async for update in research_workflow.astream(
                request, context=ResearchContext(progress), stream_mode="updates"
            )
        ]

    classification, retrieval, generation = asyncio.run(transitions())
    assert classification["classify"]["intent"] == "document_qa"
    assert retrieval == {"retrieve": {
        "resolved_query": "What did study A report?", "retrieved_evidence": hits, "errors": [],
    }}
    retrieve.assert_called_once_with("What did study A report?", ["a"])
    rewrite_call, answer_call = generate.await_args_list
    assert rewrite_call.args[0] is pipeline.REWRITE
    assert json.loads(rewrite_call.args[1]["history"]) == request["history"]
    assert answer_call.args[0] is pipeline.ANSWER
    assert [row["text"] for row in json.loads(answer_call.args[1]["sources"])] == [c.text for c in hits]
    assert generation["compose"]["generated_answer"] == "Its finding [2]."
    assert generation["compose"]["citations"] == [pipeline.source_for(2, hits[1])]
    assert [call.args[0] for call in progress.await_args_list] == [
        "Understanding your question", "Searching your documents", "Reading sources and composing an answer",
    ]


@pytest.mark.parametrize("ids,hits", [([], []), (["a"], []), (["a"], [passage(1)])])
def test_graph_abstains_on_missing_evidence_or_invalid_reference(monkeypatch, ids, hits):
    retrieve = Mock(return_value=hits)
    generate = AsyncMock(return_value="Unsupported [2].")
    monkeypatch.setattr(pipeline.vectors, "retrieve", retrieve)
    monkeypatch.setattr(pipeline, "generate", generate)
    state = asyncio.run(research_workflow.ainvoke(
        ResearchInput(query="Question?", history=[], document_ids=ids),
        context=ResearchContext(AsyncMock()),
    ))
    assert retrieve.call_count == int(bool(ids))
    assert generate.await_count == int(bool(hits))
    assert state["retrieved_evidence"] == hits
    if ids:
        assert state["generated_answer"] == pipeline.INSUFFICIENT
    else:
        assert "Select at least one ready document" in state["generated_answer"]
    assert state["citations"] == state["errors"] == []


@pytest.mark.parametrize("stage", ["retrieve", "compose"])
def test_graph_errors_preserve_evidence_and_chat_status(monkeypatch, stage):
    error = Problem(503, "Service unavailable")
    hits = [passage(1)]
    retrieve = Mock(return_value=hits, side_effect=error if stage == "retrieve" else None)
    generate = AsyncMock(side_effect=error)
    monkeypatch.setattr(pipeline.vectors, "retrieve", retrieve)
    monkeypatch.setattr(pipeline, "generate", generate)
    progress = AsyncMock()
    state = asyncio.run(research_workflow.ainvoke(
        ResearchInput(query="Question?", history=[], document_ids=["a"]),
        context=ResearchContext(progress),
    ))
    assert state["errors"] == [{"status": 503, "message": "Service unavailable"}]
    assert state["retrieved_evidence"] == ([] if stage == "retrieve" else hits)
    assert state["generated_answer"] is None and state["citations"] == []
    assert generate.await_count == int(stage == "compose")
    with pytest.raises(Problem, match="Service unavailable") as caught:
        asyncio.run(answer("Question?", [], ["a"], progress))
    assert caught.value.status == 503


def test_cancelling_chat_cancels_graph_generation(monkeypatch):
    monkeypatch.setattr(pipeline.vectors, "retrieve", Mock(return_value=[passage(1)]))

    async def cancel_during_generation():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def generate(prompt, values):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        monkeypatch.setattr(pipeline, "generate", generate)
        task = asyncio.create_task(answer("Question?", [], ["a"], AsyncMock()))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()

    asyncio.run(cancel_during_generation())
