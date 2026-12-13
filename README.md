# ResearchSphere AI

ResearchSphere AI lets you ask factual questions, analyze evidence across PDFs, summarize a document and compare papers in one conversation. Open a numbered citation to inspect the original passage and page. The workspace stores PDFs, embeddings and conversations locally and uses Groq for intent classification and generation.

| Release scope | Features |
| --- | --- |
| Phase 1 · Document workspace | PDF upload and indexing, processing status, dashboard, streamed chat progress, saved conversations, citation inspector and PDF preview |
| Phase 2 · Document analysis | Document-scoped retrieval, cosine filtering and document-aware MMR, five cited summary modes, and side-by-side comparison across two to eight PDFs |
| Phase 3.1 · LangGraph foundation | Typed research state, asynchronous retrieval and answer generation, cancellable chat turns |
| Phase 3.2 · Intelligent query routing | Intent classification on every turn, route-specific document selection, conversational follow-ups, retrieval fallback and statement-level citation checks |
| Phase 3.3 · Document Research Agent | Multiple focused searches for analytical questions, deduplicated evidence, cited synthesis and explicit evidence gaps |

## Run on Windows

Use Python 3.13 (64-bit CPython) and Node.js 20.19+ on the 20.x line or 22.12+ on a supported newer line. Clone the repository and open two PowerShell terminals at its root. The first embedding-model download needs internet access and disk space for PyTorch and the model weights.

```powershell
git clone https://github.com/Darshit2607/ResearchSphere-AI.git
cd ResearchSphere-AI
```

**Terminal 1 — backend**

```powershell
Set-Location backend
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `GROQ_API_KEY` in the file, save it, and start the API from the same directory. The library, dashboard, preview, and local indexing work without a key.

**Upgrading an existing workspace.** Keep the backend working directory, `.env`, SQLite file, uploads and Chroma paths. Install the requirements in the existing virtual environment, run `npm.cmd ci` in `frontend/` and restart both services. Phase 3.3 uses the existing database schema and vector index.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — frontend**

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Open the [workspace](http://127.0.0.1:5173) or the [interactive REST API](http://127.0.0.1:8000/docs). On subsequent starts, run just the Uvicorn and Vite commands from their respective directories. Use one API worker. Stop either process with Ctrl+C.

## First conversation

1. Open **New chat** and ask “What can you do?” New chats start with no documents selected.
2. To work with papers, choose **Upload PDFs** on the dashboard. Upload text-based PDFs and wait for **Ready**. Failed uploads show the reason in the library.
3. In chat, open **Select documents** and choose one paper. Ask “How many students participated?”, then “How long did it last?” and “Summarize this paper in detail.”
4. Select a second paper and ask “Compare these two papers.” Follow up with “How many students participated in each study?” to get a focused answer with per-study references when supported.
5. Open a citation to read its saved excerpt, then choose **Open source page** to preview the PDF. Use **Conversation history** to reopen, rename or delete a chat.

The dashboard counts current documents, indexed chunks, saved conversations, and successfully saved questions. Removing a document updates the index. Removing a conversation also removes its messages and citations.

## Architecture

```mermaid
flowchart LR
  UI["React + Vite"] -->|"/api • REST and NDJSON"| API[FastAPI]
  API --> DB[(SQLite via SQLAlchemy)]
  API --> Files[Local PDF files]
  API --> Worker[Single ingestion worker]
  Worker --> Embed[Sentence Transformers]
  Embed --> Index[(Persistent Chroma)]
  API -->|Chat| Graph[LangGraph workflow]
  Graph -->|Classify current request with bounded history| Groq[Groq chat model]
  Graph -->|Document questions| RAG[Conversational RAG]
  Graph -->|Analytical questions| Research[Document Research Agent]
  Research -->|Decompose the question| Groq
  Research -->|Focused searches and combined evidence| RAG
  Graph -->|Summaries and comparisons| Intelligence[Document analysis]
  Graph -->|Greetings and capability requests| Help[Workspace help and availability messages]
  RAG --> Embed
  RAG --> Index
  RAG -->|"History for rewriting, excerpts for answers"| Groq
  API -->|Dedicated analysis endpoints| Intelligence
  Intelligence -->|Read original indexed chunks| Index
  Intelligence -->|Bounded evidence batches| Groq
  Intelligence --> Checks[Pydantic and source validation]
  RAG --> Checks
  Checks --> UI
```

### Technology stack

**Frontend.** React, TypeScript, Vite, React Router, Tailwind CSS, Lucide React, and locally served DM Sans. Axios handles REST requests. Fetch reads the cancelable response stream. React Markdown and remark-gfm render tables and code blocks. Appearance preferences persist in the browser.

**Backend.** FastAPI, Uvicorn, Pydantic Settings, and SQLAlchemy 2. SQLite holds application records. Chroma stores chunk text, metadata, and vectors. Files use generated UUID paths. A SHA-256 uniqueness constraint prevents concurrent duplicate uploads.

**Ingestion.** PyPDF extracts each page separately. LangChain’s recursive character splitter keeps chunks on one page. Each chunk receives a stable document-and-index ID. A single background worker embeds batches with `all-MiniLM-L6-v2`. Startup resumes pending work and interrupted deletion. Search only includes ready documents.

## Intelligent query routing

Both chat endpoints run the same LangGraph workflow. Groq classifies the latest request using recent conversation history. Pydantic validates the intent and summary mode, then conditional edges select the workflow. A factual follow-up can switch from comparison back to document Q&A within the same conversation.

| Intent | Ready PDFs required | Chat behavior |
| --- | --- | --- |
| `document_qa` | 1 or more | Retrieves passages from the selected PDFs and answers with page citations. |
| `document_research` | 1 or more | Investigates several aspects of an analytical question, combines cited findings and identifies unresolved aspects. |
| `summarization` | Exactly 1 | Uses the requested summary mode, defaulting to a short overview. |
| `comparison` | 2–8 distinct PDFs | Groups cited values by parameter and includes supported cross-document findings. The dedicated comparison page displays the table. |
| `general_chat` | None | Responds to greetings, thanks and questions about the workspace with a brief guide to its features. |
| `web_research` | None | Explains that web research is unavailable. |
| `research_report` | None | Explains that research report generation is unavailable. |

The graph checks document selection after classification. If the selection is empty, stale or unsuitable for a document task, chat asks you to select the required PDFs. **All ready documents** includes the entire ready library. If the classifier fails or returns invalid output, the graph falls back to document Q&A with the same selection.

## Conversational RAG

```mermaid
flowchart TD
  Q[Document Q&A with ready PDFs] --> H[Read recent conversation history]
  H --> R[Resolve follow-up references if history exists]
  R --> E[Embed standalone search query]
  E --> V[Retrieve candidates within selected ready documents]
  V --> Filter[Check cosine distance and remove duplicate text]
  Filter --> Rank[Select top-k with MMR and a character budget]
  Rank --> P[Build prompt with numbered page excerpts]
  P --> L[ChatGroq via LangChain LCEL]
  L --> C[Check citation IDs and placement against retrieved evidence]
  C --> M[Save question, answer and citation snapshots in one transaction]
  M --> UI[Display answer and clickable page references]
```

The rewriter can resolve a phrase such as “its results” using previous turns. The answer model receives the original question, the resolved query and the retrieved passages. It can correct a contradicted assumption with a citation, including when a question asks why something happened. It must preserve source units such as percentages and percentage points. Numeric citations such as `【1】` are normalized to `[1]` before validation and display.

If a rewritten query misses any selected document, the retriever also tries the original question. It uses the original results only when they cover more distinct documents. Each search uses the same cosine cutoff, top-k and character budget.

Document Q&A checks citation IDs against the retrieved excerpts and looks for references next to individual statements. For questions about each study, it also checks citation coverage across the documents represented in the evidence. If the IDs are valid but placement or coverage fails, the model gets one more attempt using the same evidence. Missing evidence, invalid references or a failed retry produce the insufficient-evidence response.

The browser receives live progress records followed by the validated answer. Text is buffered until citation validation is complete. Stopping the stream cancels pending generation where supported. Completed turns are saved atomically. Interrupted or failed generations can be retried. An in-flight provider request may still incur usage.

The retriever requests up to four times the configured top-k across the selected documents. Lower cosine distance means closer embeddings. After the distance cutoff and text deduplication, maximum marginal relevance (MMR) takes the closest passage first. It then balances relevance against similarity to passages already chosen from the same document. The top-k limit and excerpt character budget apply across all selected documents. Setting the MMR weight to 1 gives relevance ordering.

## Document Research Agent

Select one or more ready PDFs and ask an analytical question in chat. For example, “How do the study designs, sample sizes and limitations affect confidence in the reported results?” The classifier can route this to `document_research`. A factual follow-up such as “How many students participated in each study?” uses `document_qa`.

### Workflow

1. **Decompose the question.** LangGraph checks which selected documents are ready and keeps that selection for the turn. Groq proposes short search phrases and Pydantic validates them. For likely follow-ups, decomposition can use the last two messages. If the phrases are invalid, the workflow falls back to ordinary Q&A over the same selection.
2. **Search the selected PDFs.** The agent runs each search sequentially without a separate rewrite. Each search keeps its closest qualifying passage. With MMR enabled, later slots favor new evidence by penalizing exact chunks already retrieved during the turn.
3. **Combine evidence.** The agent interleaves the ranked results, removes duplicate passages within each document and assigns shared reference numbers. It retains the filename, document ID, page and excerpt for the citation inspector.
4. **Synthesize and validate.** Groq returns structured claims, supporting reference IDs and unresolved aspects. The server checks citations before displaying the answer. If the PDFs report test scores but omit costs, the answer can cite the scores and list costs as unresolved. If no supported answer passes validation, chat reports insufficient evidence.

### Resource limits

| Resource | Limit per research turn |
| --- | --- |
| Searches | 2–5 focused searches in one pass, one per validated phrase |
| Passages per search | `RETRIEVAL_TOP_K` (default 4) across the selected PDFs, subject to `RETRIEVAL_MAX_DISTANCE` (default 0.75) |
| Combined evidence | At most 12 unique passages and `RETRIEVAL_CONTEXT_CHARS` excerpt characters (default 6,000) across all searches |
| Groq calls | Normally three for classification, decomposition and synthesis. At most one additional synthesis attempt uses the same evidence. |
| Structured answer | Up to 16 claims of up to 600 characters each |

Call counts cover the multi-query path. A fallback to conversational Q&A can add a history rewrite, and provider retries can add network requests. **Stop Generation** cancels pending work and prevents later searches from starting. A local search already running may finish in the background.

## Summaries and comparisons

**Summaries** reads a ready document in page order and produces a short summary, detailed summary, key findings, important concepts, or main conclusions. Important concepts pairs each distinct concept name with a concise, cited explanation. The library's summarize action opens the page with that PDF selected.

**Compare documents** accepts two to eight ready PDFs. Its table places documents in columns and supported parameters in rows. These can include methodology, participants, duration, key results, limitations, conclusions and measures specific to the source material. Click a cell's citation to inspect that document's original passage. “Not reported” means the analysis found no supporting value for that cell. Common findings, major differences, contradictory findings, unique contributions and overall conclusions appear below the table.

Large documents use hierarchical summarization. The service reads all indexed chunks, splits long text into pieces of up to 1,400 characters, and assigns each piece the reference of its original chunk. Groups of at most ten pieces become up to four cited notes each. Further rounds reduce those notes until the final prompt fits. For comparisons the service extracts up to 16 cited parameter values per document, then uses those values for the table and cross-document analysis.

LangChain requests JSON output and parses it into Pydantic models. At every stage the server verifies that each reference was present in that stage's evidence. Each shared concept, major difference and contradiction must cite at least two different documents. Citation names, page numbers and excerpts come from stored chunk metadata. Click a reference to inspect the passage and open its page. Invalid model output produces a recoverable error.

## Project layout

```text
backend/
  app/
    main.py              Application lifecycle, CORS, error handling
    core/                Environment settings and domain errors
    db.py                SQLAlchemy engine and transaction scope
    models.py            Documents, conversations, messages, citations
    schemas.py           Request and response validation
    api/routes.py        HTTP endpoints and streaming transport
    agents/routing.py    Groq intent classifier and validated summary mode
    agents/document_research.py   Query decomposition, sequential searches and evidence aggregation
    agents/workflow.py   Typed state, conditional LangGraph edges and chat responses
    rag/ingestion.py     PDF extraction and page-preserving splitting
    rag/pipeline.py      Query rewriting, evidence prompts and citation checks
    rag/intelligence.py  Hierarchical summarization, comparisons and report schemas
    services/documents.py   File lifecycle and resumable indexing
    services/vectors.py     Shared embeddings and persistent vector store
    services/chat.py        Bounded history and transactional message storage
  tests/                 Offline regressions, API integration and opt-in live tests
  .env.example
  requirements.txt
  requirements-dev.txt
frontend/
  src/                   Application shell, pages, typed API client and styles
    Intelligence.tsx     Summary and comparison views
    SourceDetails.tsx    Shared citation inspector and PDF preview
  public/                Workspace identity
  tests/                 Playwright checks for document selection and cancellation
  vite.config.ts         Loopback development server and API proxy
```

## Configuration

Copy `backend/.env.example` to `backend/.env`. Paths are relative to the backend working directory. Restart the API after edits.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | empty | Credential for intent classification, answers, follow-up rewriting, summaries and comparisons |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq chat model ID |
| `DATABASE_URL` | `sqlite:///./researchsphere.db` | SQLAlchemy connection |
| `CHROMA_DB_PATH` | `./storage/chroma` | Persistent vector index |
| `UPLOAD_DIR` | `./storage/uploads` | Uploaded PDFs |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Shared local encoder |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 100 | Characters per chunk and overlap target |
| `RETRIEVAL_TOP_K` | 4 | Maximum passages per query |
| `RETRIEVAL_MAX_DISTANCE` | 0.75 | Inclusive cosine-distance cutoff (0–2). Lower values require closer matches |
| `RETRIEVAL_CONTEXT_CHARS` | 6000 | Total retrieved excerpt characters sent to chat |
| `RETRIEVAL_MMR_LAMBDA` | 0.75 | Relevance weight (0–1). Smaller values favor diverse evidence |
| `HISTORY_CHARS` | 8000 | History character budget across up to 12 recent messages |
| `MAX_UPLOAD_MB` | 25 | Maximum size per PDF in MiB |
| `CORS_ORIGINS` | Localhost and 127.0.0.1 on port 5173 | JSON array of allowed browser origins |

The query encoder must match the existing index. To change embedding models, remove the documents through the UI with the old configuration, use a fresh Chroma directory, restart, then re-upload. Changed chunk sizes apply to newly indexed documents. If model weights are already cached, `$env:HF_HUB_OFFLINE="1"` enables offline embedding. Groq still requires a network connection.

## REST API

All paths below start with `/api`. Interactive request and response schemas are available in [Swagger UI](http://127.0.0.1:8000/docs).

| Method | Path | Operation |
| --- | --- | --- |
| GET | `/health` | API availability |
| GET | `/settings` | Effective public configuration and key presence |
| GET | `/dashboard` | Counts, recent records, processing status |
| POST | `/documents` | Multipart field `file`. Returns 202 and a document record |
| GET | `/documents` | List documents |
| GET | `/documents/{id}` | Document details and processing status |
| GET | `/documents/{id}/preview` | Inline PDF |
| POST | `/documents/{id}/summary` | Body `{"mode":"key_findings"}`. Returns document identity, cited points and source excerpts |
| POST | `/comparisons` | Body `{"document_ids":["id-a","id-b"]}`. Returns per-document overviews in request order, comparison rows, five comparison sections and citations. Each row has a `parameter` and `cells` keyed by document ID. Each cell holds a list of cited points, empty for “Not reported”. |
| DELETE | `/documents/{id}` | Remove file, index entries, and database record |
| POST | `/conversations` | Create with `{}` or an optional title |
| GET | `/conversations` | List conversations, most recently updated first |
| PATCH | `/conversations/{id}` | Rename with `{"title":"Forest notes"}` |
| DELETE | `/conversations/{id}` | Remove conversation and messages |
| GET | `/conversations/{id}/messages` | Ordered messages and citations |
| POST | `/conversations/{id}/messages` | Return one complete, validated assistant message |
| POST | `/conversations/{id}/stream` | Stream newline-delimited JSON progress and final result |

Both send routes accept `{"question":"What was measured?","document_ids":null}`. An empty array selects no documents. A nonempty array selects specific documents. Omitting the field or passing `null` selects all ready documents. The chat classifies the message before checking whether its intent requires documents. The browser uploads each selected file separately so one rejected file does not discard accepted uploads. A duplicate returns 409, an oversized file 413, and a non-PDF 415. Validation errors return 422. HTTP errors use an `error` string. Once streaming starts, failures are reported in a terminal `error` event with a status and message. Provider throttling uses 429.

Summary mode accepts `short` (default), `detailed`, `key_findings`, `concepts` or `conclusions`. Points have `text` and integer `refs` matching entries in `citations`. The intelligence endpoints return 404 for a missing document, 409 for a document that is not ready, 422 for invalid selections, 502 for an invalid model response, and 503 for missing configuration or an unavailable index.

## Testing

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check

Set-Location ..\frontend
npm.cmd run build
npm.cmd ls --depth=0
```

The default suite generates test PDFs, uses isolated SQLite databases and Chroma collections, and substitutes deterministic embeddings and provider responses. It covers ingestion, scoped retrieval, summaries, comparisons, citation validation and streamed chat persistence. The frontend build type-checks TypeScript and writes the production bundle to `frontend/dist/`.

For the browser regressions, run these commands in `frontend/` with Microsoft Edge installed. The tests start a local Vite server and mock API responses to exercise empty selections, cancellation and immediate retries.

```powershell
$env:PLAYWRIGHT_CHANNEL = "msedge"
npm.cmd test
Remove-Item Env:PLAYWRIGHT_CHANNEL
```

For the full backend suite, run the following in `backend/` with a Groq key and access to the embedding model. Live checks cover all seven intents, false-premise corrections, numerical units, contradictory findings and conversational follow-ups. The research regression asks three questions about study design, effectiveness and teaching recommendations. It checks citations from both studies and flags missing costs and long-term outcomes. Live tests send test questions and excerpts to Groq. The tests generate fictional PDFs by default. Set `STUDY_A_TEST_PDF` and `STUDY_B_TEST_PDF` to local copies of the corresponding fictional fixtures to replay those files.

```powershell
$env:RUN_LIVE_RAG_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:RUN_LIVE_RAG_TESTS
```

### Manual document and chat checks

1. Upload two text PDFs with a shared topic and distinct findings. Wait for **Ready**. In **New chat → Select documents**, select one PDF and ask about its finding. Inspect the citation name and page. Ask a follow-up such as “How was that measured?” and verify the selected scope is retained. Open a second chat to check that its history starts empty.
2. Select both PDFs and ask about their findings together. Check that each reference opens the correct excerpt. Switch back to **All ready documents** and ask about an unrelated subject. When no passage qualifies, the assistant should explain that evidence is insufficient.
3. Open **Documents → Summarize** on a ready PDF. Generate each of the five formats. Inspect a reference and open its PDF page. Repeat with a long PDF containing relevant material on later pages to exercise hierarchical reduction.
4. Open **Compare documents**. Select two PDFs and inspect the same parameter across both columns. Open a citation in each column and check its document and page. Look for “Not reported” where only one source supplies a value. Add more PDFs and scroll the table horizontally. Check the sections below the table, including whether the sources actually support any reported contradiction.
5. Open **Settings** to inspect the effective retrieval values. To test tuning, record the old values, edit the three new retrieval variables in `backend/.env`, restart the API and repeat the same chat question. Try MMR weight 1 for relevance-only ordering, then a lower value for diversity. Tighten the distance cutoff and reduce the excerpt budget to exercise the fallback and size limits. Restore your settings after testing.
6. Try a password-protected or image-only PDF. Check its failure reason and verify that only ready documents are selectable for analysis. Using Swagger UI, submit a repeated ID to the comparison endpoint (422) and a missing ID to the summary endpoint (404). Use a narrow viewport to inspect source panels and comparison sections.

## Known limitations

- The application is a single-user loopback workspace. It uses one API process with an in-process indexing worker. Keep the UI and API bound to loopback. Public or shared deployment requires authentication and per-user storage isolation.
- PDFs and vectors reside locally. Ingestion runs locally. Chat sends questions, bounded history and selected passages to Groq. Summarization and comparison send the selected documents' indexed text in batches and may use multiple quota-counted requests.
- The dedicated summary and comparison pages keep results until the selection changes or the page closes. Chat saves completed turns, including summaries and comparisons, in SQLite. The current browser tab remembers each conversation's document selection.
- Classification adds a Groq request to each chat turn. The configured model must support JSON object output for routing and document analysis. Hierarchical summaries can omit details. Comparisons ask the model to reserve contradictions for incompatible claims under comparable conditions.
- The Document Research Agent searches only the selected PDFs in one pass. It does not browse the web, plan additional searches, generate standalone research reports or independently verify conclusions. Search phrases can vary between runs. An unresolved aspect means the retrieved evidence did not establish an answer, even if a relevant passage exists elsewhere in a PDF.
- Text extraction supports text layers. Scanned PDFs need OCR first. Encrypted files need an unlocked copy. PDF preview and page navigation depend on the browser’s PDF viewer.
- Global top-k retrieval can omit a selected document or a relevant passage. A valid citation ID identifies a retrieved excerpt, but the reader must still check whether it supports the claim. Saved chat excerpts remain available after deleting a PDF. Back up the database, uploads and Chroma directory together while the application is stopped.
- SQLite is the tested application database. A PostgreSQL deployment would require a driver, a data migration and validation.
