from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from operator import itemgetter
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import ValidationError

from app.agents import document_research, routing, web_research
from app.core.errors import Problem
from app.rag import intelligence, pipeline
from app.rag.ingestion import Chunk
from app.schemas import Source, WebSource
from app.services import documents


class ResearchInput(TypedDict):
    query: str
    document_ids: list[str] | None
    history: list[dict[str, str]]


class ResearchError(TypedDict):
    status: int
    message: str


class ResearchState(ResearchInput, total=False):
    intent: routing.Intent
    summary_mode: intelligence.SummaryMode
    ready_document_ids: list[str]
    subqueries: list[str]
    research_refs: dict[str, list[int]]
    resolved_query: str
    retrieved_evidence: list[Chunk]
    citations: list[Source | WebSource]
    generated_answer: str | None
    errors: list[ResearchError]


@dataclass(frozen=True)
class ResearchContext:
    progress: Callable[[str], Awaitable[None]]


async def classify(state: ResearchInput, runtime: Runtime[ResearchContext]):
    await runtime.context.progress("Understanding your question")
    decision = await routing.classify_intent(state["query"], state["history"])
    return {"intent": decision.intent, "summary_mode": decision.summary_mode, "errors": []}


def no_documents():
    return Command(goto=END, update={
        "retrieved_evidence": [], "citations": [],
        "generated_answer": "Select at least one ready document to answer this question.",
    })


async def decompose(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> Command[Literal["retrieve", "__end__"]]:
    ids = documents.ready_selection(state["document_ids"])
    if not ids:
        return no_documents()
    await runtime.context.progress("Breaking down your research question")
    try:
        questions = await document_research.decompose(state["query"], state["history"])
    except Problem as exc:
        return Command(goto=END, update={"errors": [ResearchError(status=exc.status, message=exc.message)]})
    # Pin the validated selection even if the ready library changes during generation.
    # An invalid decomposition takes the existing single-question path.
    return Command(goto="retrieve", update={"ready_document_ids": ids, "subqueries": questions})


async def retrieve(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> Command[Literal["compose", "__end__"]]:
    ids = state.get("ready_document_ids")
    if ids is None:
        ids = documents.ready_selection(state["document_ids"])
    if not ids:
        return no_documents()
    try:
        if state.get("subqueries"):
            evidence, refs = await document_research.collect(state["subqueries"], ids, runtime.context.progress)
            return Command(goto="compose", update={
                "resolved_query": state["query"], "retrieved_evidence": evidence, "research_refs": refs,
            })
        query, evidence = await pipeline.retrieve_evidence(
            state["query"], state["history"], ids, runtime.context.progress,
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
            research_refs=state.get("research_refs"),
        )
    except Problem as exc:
        return {
            "generated_answer": None,
            "citations": [],
            "errors": [ResearchError(status=exc.status, message=exc.message)],
        }
    return {"generated_answer": text, "citations": citations}


def cited_point(point: intelligence.Finding) -> str:
    return point.text + " " + "".join(f"[{ref}]" for ref in point.refs)


def report_answer(lines: list[str], sources: list[Source]):
    text, citations = pipeline.validate_citations("\n".join(lines), sources)
    return {"generated_answer": text, "citations": citations}


async def summarize(state: ResearchState, runtime: Runtime[ResearchContext]):
    ids = documents.ready_selection(state["document_ids"])
    if len(ids) != 1:
        return {"generated_answer": "Select one ready document to summarize.", "citations": []}
    await runtime.context.progress("Summarizing the selected document")
    try:
        report = await intelligence.summarize(ids[0], intelligence.SummaryRequest(mode=state["summary_mode"]))
    except Problem as exc:
        return {"errors": [ResearchError(status=exc.status, message=exc.message)]}
    return report_answer([f"- {cited_point(p)}" for p in report.points], report.citations)


async def compare(state: ResearchState, runtime: Runtime[ResearchContext]):
    try:
        request = intelligence.ComparisonRequest(document_ids=documents.ready_selection(state["document_ids"]))
    except ValidationError:
        return {"generated_answer": "Select 2 to 8 distinct ready documents to compare.", "citations": []}
    await runtime.context.progress("Comparing the selected documents")
    try:
        report = await intelligence.compare(request)
    except Problem as exc:
        return {"errors": [ResearchError(status=exc.status, message=exc.message)]}
    lines = []
    for row in report.rows:
        lines.append(f"\n**{row.parameter}**")
        for doc in report.overviews:
            points = row.cells[doc.document_id]
            value = " ".join(cited_point(p) for p in points) or "Not reported"
            lines.append(f"- {doc.name}: {value}")
    for section in intelligence.ComparisonSections.model_fields:
        points = getattr(report, section)
        if points:
            lines.append(f"\n**{section.replace('_', ' ').capitalize()}**")
            lines.extend(f"- {cited_point(p)}" for p in points)
    return report_answer(lines, report.citations)


async def research_web(state: ResearchState, runtime: Runtime[ResearchContext]):
    try:
        context = routing.web_context(state["query"], state["history"])
        text, citations = await web_research.answer(state["query"], runtime.context.progress, context)
    except Problem as exc:
        return {"errors": [ResearchError(status=exc.status, message=exc.message)]}
    return {"generated_answer": text, "citations": citations}


def assistant_message(state: ResearchState):
    messages = {
        "general_chat": "Hello! I can answer questions about your PDFs, summarize one document, "
                        "compare two to eight documents, or search the web when you ask. What would you like to explore?",
        "research_report": "Research report generation is not yet implemented. I can summarize or compare uploaded PDFs.",
    }
    return {"generated_answer": messages[state["intent"]], "citations": []}


def _build_workflow():
    graph = StateGraph(ResearchState, input_schema=ResearchInput, context_schema=ResearchContext)
    graph.add_node("classify", classify)
    graph.add_node("decompose", decompose)
    graph.add_node("retrieve", retrieve)
    graph.add_node("compose", compose)
    graph.add_node("summarize", summarize)
    graph.add_node("compare", compare)
    graph.add_node("research_web", research_web)
    graph.add_node("assistant_message", assistant_message)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", itemgetter("intent"), {
        "document_qa": "retrieve",
        "document_research": "decompose",
        "summarization": "summarize",
        "comparison": "compare",
        "web_research": "research_web",
        "research_report": "assistant_message",
        "general_chat": "assistant_message",
    })
    for terminal in ("compose", "summarize", "compare", "research_web", "assistant_message"):
        graph.add_edge(terminal, END)
    return graph.compile()


research_workflow = _build_workflow()


async def answer(
    question: str,
    history: list[dict[str, str]],
    document_ids: list[str] | None,
    progress: Callable[[str], Awaitable[None]],
) -> tuple[str, list[Source | WebSource]]:
    state = await research_workflow.ainvoke(
        ResearchInput(query=question, document_ids=document_ids, history=history),
        context=ResearchContext(progress),
    )
    if state["errors"]:
        error = state["errors"][0]
        raise Problem(error["status"], error["message"])
    return state["generated_answer"], state["citations"]
