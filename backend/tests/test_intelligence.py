import asyncio
import io
from unittest.mock import AsyncMock

import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError
from pypdf import PdfWriter

from app.core.config import settings
from app.core.errors import Problem
from app.rag import intelligence as ai, pipeline
from app.rag.ingestion import Chunk
from app.services import vectors
from conftest import pdf_bytes, settled, upload


def add_doc(client, name, text):
    result = upload(client, name, pdf_bytes(text))
    assert result.status_code == 202
    doc = settled(client, result.json()["id"])
    assert doc["status"] == "Ready"
    return doc["id"]


@pytest.mark.parametrize("mode", list(ai.INSTRUCTIONS))
def test_summary_formats_and_source_provenance(client, monkeypatch, mode):
    identity = add_doc(client, "forest.pdf", "maple growth")

    async def report(schema, task, evidence):
        assert task == ai.INSTRUCTIONS[mode]
        assert evidence[0]["text"] == "maple growth"
        return schema(points=[dict(text="Maple growth was studied.", refs=[1])])

    monkeypatch.setattr(ai, "structured", report)
    res = client.post(f"/api/documents/{identity}/summary", json={"mode": mode})
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == mode and data["points"][0]["refs"] == [1]
    assert data["citations"] == [
        dict(
            ref=1,
            document_id=identity,
            name="forest.pdf",
            page=1,
            excerpt="maple growth",
        )
    ]


def test_concepts_prompt_requests_named_explanations_and_excludes_result_lists():
    task = ai.INSTRUCTIONS["concepts"]
    assert "one point per distinct concept" in task
    assert "concept name" in task and "one concise sentence" in task
    assert "in this document" in task
    assert "Exclude standalone statistics and general findings" in task


def test_full_document_hierarchical_reduction(monkeypatch):
    chunks = [
        Chunk(str(i), f"Page {i} records a result.", {"page": i}) for i in range(1, 116)
    ]
    monkeypatch.setattr(ai, "read_document", lambda *args: chunks)
    visited, sizes = set(), []

    async def compress(schema, task, evidence):
        sizes.append(len(evidence))
        visited.update(
            r for e in evidence if e["text"].startswith("Page") for r in e["refs"]
        )
        return schema(
            points=[
                dict(text="Condensed finding.", refs=e["refs"]) for e in evidence[:4]
            ]
        )

    monkeypatch.setattr(ai, "structured", compress)
    catalog = {}
    result = asyncio.run(
        ai.analyze_document(("id", "file.pdf", 115), catalog, "summarize", ai.Findings)
    )
    assert visited == set(range(1, 116)) and len(catalog) == 115
    assert max(sizes) <= 10 and len(sizes) > 13 and result


@pytest.mark.parametrize("bad_refs", [[], [0], ["1"], [True]])
def test_structured_finding_rejects_invalid_fields(bad_refs):
    with pytest.raises(ValidationError):
        ai.Finding(text="A claim", refs=bad_refs)


def test_malformed_provider_response_is_sanitized(monkeypatch):
    chain = AsyncMock()
    chain.ainvoke.side_effect = OutputParserException("private model output")
    with pytest.raises(Problem) as error:
        asyncio.run(pipeline.invoke(chain, {}))
    assert error.value.status == 502 and "private" not in str(error.value)


def test_summary_rejects_invented_reference_and_wrong_input(client, monkeypatch):
    doc = add_doc(client, "notes.pdf", "maple")
    url = f"/api/documents/{doc}/summary"
    assert client.post(url, json={"mode": "invalid"}).status_code == 422
    assert client.post("/api/documents/gone/summary", json={}).status_code == 404

    async def invalid(*_):
        return ai.Findings(points=[dict(text="Claim", refs=[99])])

    monkeypatch.setattr(ai, "structured", invalid)
    assert client.post(url, json={}).status_code == 502


@pytest.mark.parametrize("refs,status", [([1, 2], 200), ([1], 502), ([1, 88], 502)])
def test_comparison_requires_distinct_sources(client, monkeypatch, refs, status):
    ids = [
        add_doc(client, "forest.pdf", "maple seeds"),
        add_doc(client, "coast.pdf", "ocean seeds"),
    ]

    async def compare(schema, task, evidence):
        if schema is ai.DocumentParameters:
            return schema(
                points=[
                    dict(
                        parameter="Seed type",
                        text=evidence[0]["text"],
                        refs=evidence[0]["refs"],
                    )
                ]
            )
        return schema(
            common_concepts=[dict(text="Both mention seeds.", refs=refs)],
            major_differences=[],
            contradictory_findings=[],
            unique_contributions=[],
            overall_conclusions=[],
        )

    monkeypatch.setattr(ai, "structured", compare)
    response = client.post("/api/comparisons", json={"document_ids": ids})
    assert response.status_code == status
    if status == 200:
        data = response.json()
        assert [o["document_id"] for o in data["overviews"]] == ids
        assert [s["document_id"] for s in data["citations"]] == ids
        assert data["contradictory_findings"] == []


@pytest.mark.parametrize("n_docs", [2, 8])
def test_comparison_table_aligns_dynamic_parameters_and_citations(
    client, monkeypatch, n_docs
):
    docs = [
        add_doc(
            client,
            f"Study {i}.pdf",
            f"{100 + i} participants. " + ("Soil pH was 6." if i == 0 else ""),
        )
        for i in range(n_docs)
    ]
    # Check request order independently of upload and database order.
    ids = list(reversed(docs))

    async def extract(schema, task, evidence):
        if schema is ai.DocumentParameters:
            entry = evidence[0]
            ref = entry["refs"][0]
            points = [
                dict(
                    parameter="Participants" if ref == 1 else "participants",
                    text=entry["text"].split(".")[0],
                    refs=[ref],
                )
            ]
            if "Soil pH" in entry["text"]:
                points.append(dict(parameter="Soil pH", text="6", refs=[ref]))
            return schema(points=points)
        assert len(evidence) == n_docs
        return schema(
            common_concepts=[],
            major_differences=[],
            contradictory_findings=[],
            unique_contributions=[],
            overall_conclusions=[],
        )

    monkeypatch.setattr(ai, "structured", extract)
    res = client.post("/api/comparisons", json={"document_ids": ids})
    assert res.status_code == 200
    data = res.json()
    assert [doc["document_id"] for doc in data["overviews"]] == ids
    counts, ph = data["rows"]
    assert [counts["parameter"], ph["parameter"]] == ["Participants", "Soil pH"]
    sources = {s["ref"]: s for s in data["citations"]}
    for i, doc in enumerate(docs):
        (cell,) = counts["cells"][doc]
        source = sources[cell["refs"][0]]
        assert cell["text"] == f"{100 + i} participants"
        assert source["document_id"] == doc and cell["text"] in source["excerpt"]
    assert set(ph["cells"]) == set(ids)
    assert ph["cells"][docs[0]] == [{"text": "6", "refs": [n_docs]}]
    assert all(ph["cells"][doc] == [] for doc in docs[1:])
    assert data["contradictory_findings"] == data["unique_contributions"] == []


@pytest.mark.parametrize("bad_ref", [1, 999])
def test_comparison_rejects_wrong_document_or_invented_cell_citation(
    client, monkeypatch, bad_ref
):
    ids = [add_doc(client, f"Study {n}.pdf", f"{n} participants") for n in (120, 200)]

    async def extract(schema, task, evidence):
        ref = evidence[0]["refs"][0]
        return schema(
            points=[
                dict(
                    parameter="Participants",
                    text=evidence[0]["text"],
                    refs=[1 if ref == 1 else bad_ref],
                )
            ]
        )

    monkeypatch.setattr(ai, "structured", extract)
    res = client.post("/api/comparisons", json={"document_ids": ids})
    assert res.status_code == 502 and "outside its input" in res.json()["error"]


def test_rejects_invalid_comparison_and_encrypted_pdf(client):
    for ids in ([], ["one"], ["one", "one"]):
        assert (
            client.post("/api/comparisons", json={"document_ids": ids}).status_code
            == 422
        )
    assert (
        client.post("/api/comparisons", json={"document_ids": ["a", "b"]}).status_code
        == 404
    )
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.encrypt("demo")
    stream = io.BytesIO()
    writer.write(stream)
    identity = upload(client, "protected.pdf", stream.getvalue()).json()["id"]
    assert "password" in settled(client, identity)["error"]
    assert client.post(f"/api/documents/{identity}/summary", json={}).status_code == 409


def test_cosine_filter_scope_deduplication_and_context_budget(client, monkeypatch):
    first = upload(
        client,
        "forest.pdf",
        pdf_bytes("maple " * 35, "maple " * 35, "maple seeds " * 20),
    ).json()["id"]
    assert settled(client, first)["status"] == "Ready"
    second = add_doc(client, "coast.pdf", "ocean currents")
    monkeypatch.setattr(settings(), "retrieval_context_chars", 256)
    hits = vectors.retrieve("maple", [first, second])
    assert len(hits) == 2 and sum(len(h.text) for h in hits) == 256
    assert all(hit.metadata["document_id"] == first for hit in hits)
    assert vectors.retrieve("maple", [second]) == []


def test_chat_multi_document_citations_and_history_isolation(client, monkeypatch, qa_classifier):
    ids = [
        add_doc(client, "A.pdf", "maple leaves"),
        add_doc(client, "B.pdf", "maple seeds"),
    ]
    chats = [client.post("/api/conversations", json={}).json()["id"] for _ in range(2)]
    calls = []

    async def provider(prompt, values):
        calls.append((prompt, values.get("history")))
        if prompt is pipeline.REWRITE:
            return "What else about maple?"
        return "Leaves and seeds [1] [2]."

    monkeypatch.setattr(pipeline, "generate", provider)

    def ask(cid, question):
        return client.post(
            f"/api/conversations/{cid}/messages",
            json={"question": question, "document_ids": ids},
        ).json()

    assert {s["document_id"] for s in ask(chats[0], "maple?")["citations"]} == set(ids)
    ask(chats[0], "What else?")
    ask(chats[1], "maple?")
    assert [p for p, _ in calls] == [
        pipeline.ANSWER,
        pipeline.REWRITE,
        pipeline.ANSWER,
        pipeline.ANSWER,
    ]
    assert "maple?" in calls[1][1]
    assert all(history is None for prompt, history in calls if prompt is pipeline.ANSWER)


def test_vector_errors_are_actionable_and_private(client, monkeypatch):
    doc = add_doc(client, "notes.pdf", "maple seeds")

    def unavailable():
        raise RuntimeError("private storage location")

    with monkeypatch.context() as patch:
        patch.setattr(vectors, "collection", unavailable)
        with pytest.raises(Problem) as exc:
            vectors.retrieve("maple", [doc])
        assert exc.value.status == 503
        res = client.post(f"/api/documents/{doc}/summary", json={})
        assert res.status_code == 503 and "private" not in res.text


def test_mmr_weight_changes_second_result(client, monkeypatch):
    data = {
        "query": [1.0, 0.0],
        "first": [1.0, 0.0],
        "near": [0.99, 0.1],
        "different": [0.5, 0.866],
    }
    monkeypatch.setattr(vectors, "embed", lambda texts: [data[t] for t in texts])
    identity = upload(
        client, "rank.pdf", pdf_bytes("first", "near", "different")
    ).json()["id"]
    assert settled(client, identity)["status"] == "Ready"
    monkeypatch.setattr(settings(), "retrieval_top_k", 2)
    monkeypatch.setattr(settings(), "retrieval_mmr_lambda", 1)
    assert [c.text for c in vectors.retrieve("query", [identity])] == ["first", "near"]
    monkeypatch.setattr(settings(), "retrieval_mmr_lambda", 0.1)
    assert [c.text for c in vectors.retrieve("query", [identity])] == [
        "first",
        "different",
    ]


def test_irrelevant_question_abstains_without_model_call(client, monkeypatch, qa_classifier):
    doc = add_doc(client, "maple.pdf", "maple seeds")
    cid = client.post("/api/conversations", json={}).json()["id"]
    model = AsyncMock(side_effect=AssertionError("Model called without evidence"))
    monkeypatch.setattr(pipeline, "generate", model)
    res = client.post(
        f"/api/conversations/{cid}/messages",
        json={"question": "ocean?", "document_ids": [doc]},
    )
    assert (
        res.json()["content"] == pipeline.INSUFFICIENT and res.json()["citations"] == []
    )
    model.assert_not_awaited()


@pytest.mark.parametrize(
    ("include_b", "top_k", "expected"),
    [
        pytest.param(True, 2, ["a-count", "b-count"], id="different-facts-across-documents"),
        pytest.param(True, 3, ["a-count", "b-count", "a-method"], id="within-document-redundancy"),
        pytest.param(False, 2, ["a-count", "a-method"], id="single-document-original-mmr-order"),
    ],
)
def test_document_aware_mmr(client, monkeypatch, include_b, top_k, expected):
    question = "How many students participated in each study?"
    passages = [
        ("a-count", "A", "The study involved 120 students.", [1.0, 0.0]),
        ("a-repeat", "A", "There were 120 students in the study.", [0.999, 0.03]),
        ("a-method", "A", "Recruitment used random sampling.", [0.5, 0.866]),
        ("b-count", "B", "The study involved 200 students.", [0.997, -0.07]),
    ]
    embeddings = {text: vector for _, _, text, vector in passages}
    embeddings[question] = [1.0, 0.0]
    monkeypatch.setattr(vectors, "embed", lambda texts: [embeddings[t] for t in texts])
    monkeypatch.setattr(settings(), "retrieval_top_k", top_k)
    monkeypatch.setattr(settings(), "retrieval_mmr_lambda", 0.25)
    vectors.upsert([
        Chunk(chunk_id, text, {"document_id": doc_id})
        for chunk_id, doc_id, text, _ in passages
    ])

    hits = vectors.retrieve(question, ["A", "B"] if include_b else ["A"])
    assert [hit.id for hit in hits] == expected
