from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.core.errors import Problem
from app.rag import pipeline
from app.rag.ingestion import Chunk
from app.schemas import Source


class ResearchInput(TypedDict):
    query: str
    document_ids: list[str]
    history: list[dict[str, str]]


class ResearchError(TypedDict):
    status: int
    message: str


class ResearchState(ResearchInput, total=False):
    resolved_query: str
    retrieved_evidence: list[Chunk]
    citations: list[Source]
    generated_answer: str | None
    errors: list[ResearchError]


@dataclass(frozen=True)
class ResearchContext:
    progress: Callable[[str], Awaitable[None]]


async def retrieve(
    state: ResearchInput, runtime: Runtime[ResearchContext]
) -> Command[Literal["compose", "__end__"]]:
    try:
        query, evidence = await pipeline.retrieve_evidence(
            state["query"],
            state["history"],
            state["document_ids"],
            runtime.context.progress,
        )
    except Problem as exc:
        return Command(
            goto=END,
            update={
                "retrieved_evidence": [],
                "generated_answer": None,
                "citations": [],
                "errors": [ResearchError(status=exc.status, message=exc.message)],
            },
        )
    return Command(
        goto="compose",
        update={"resolved_query": query, "retrieved_evidence": evidence, "errors": []},
    )


async def compose(state: ResearchState, runtime: Runtime[ResearchContext]):
    try:
        text, citations = await pipeline.answer_from_evidence(
            state["query"],
            state["resolved_query"],
            state["retrieved_evidence"],
            runtime.context.progress,
        )
    except Problem as exc:
        return {
            "generated_answer": None,
            "citations": [],
            "errors": [ResearchError(status=exc.status, message=exc.message)],
        }
    return {"generated_answer": text, "citations": citations}


def _build_workflow():
    graph = StateGraph(ResearchState, input_schema=ResearchInput, context_schema=ResearchContext)
    graph.add_node("retrieve", retrieve)
    graph.add_node("compose", compose)
    graph.add_edge(START, "retrieve")
    graph.add_edge("compose", END)
    return graph.compile()


research_workflow = _build_workflow()


async def answer(
    question: str,
    history: list[dict[str, str]],
    document_ids: list[str],
    progress: Callable[[str], Awaitable[None]],
) -> tuple[str, list[Source]]:
    state = await research_workflow.ainvoke(
        ResearchInput(query=question, document_ids=document_ids, history=history),
        context=ResearchContext(progress),
    )
    if state["errors"]:
        error = state["errors"][0]
        raise Problem(error["status"], error["message"])
    return state["generated_answer"], state["citations"]
