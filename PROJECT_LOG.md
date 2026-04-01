# Travel Chatbot — Project Log

A step-by-step record of what we built, why, and the key decisions made along the way.

---

## Stack

| Component | Tool |
|-----------|------|
| LLM | Groq + Llama 3.3-70b-versatile |
| Vector store | ChromaDB (local) |
| Embeddings | all-MiniLM-L6-v2 (HuggingFace, local) |
| RAG framework | LangChain (LCEL) |
| Conversation memory | LangGraph |
| Location data | Google Places API |
| Web search | Tavily |
| Backend (next) | FastAPI |
| Frontend | Streamlit |

---

## Step 1 — Project setup

- Created folder structure: `data/pdfs/`, `src/`, `tests/`, `notebooks/`
- Created `.env` for API keys (GROQ, Google Places, Tavily)
- Created `requirements.txt` with pinned dependencies
- Set up Python virtual environment (`.venv`)

**Key decision:** UTF-8 encoding forced on `.env` and `requirements.txt` — Windows `echo` writes UTF-16 by default which Python can't read.

---

## Step 2 — PDF ingestion (`src/ingest.py`)

Loads travel guide PDFs → splits into chunks → embeds with a local HuggingFace model → stores vectors in ChromaDB on disk.

**Key decisions:**
- Chunk size tuned from 500 → 1500 chars after discovering that 500-char chunks were capturing TOC entries and index fragments instead of real paragraphs
- Chunk overlap: 150 chars to avoid losing context at boundaries
- Embedding model `all-MiniLM-L6-v2` runs locally — no API key needed, fast enough for this scale
- ChromaDB persisted to `data/chroma_db/` so re-embedding only needed when PDFs change

**Debugging:** ChromaDB files lock on Windows when a notebook kernel holds them open — must restart kernel before deleting the DB folder.

---

## Step 3 — Basic RAG chain (`src/rag_chain.py`)

Connected ChromaDB retriever to Groq LLM using LangChain LCEL pipeline:

```
question → retriever → format_docs → prompt → LLM → StrOutputParser
```

The `|` pipe operator chains steps left to right. The dict step fans one input into two named values (`context` and `question`) that the prompt template needs.

**Key learning:** broad questions ("top attractions") return poor results because k=4 chunks can't cover everything. RAG works best with specific, targeted questions.

---

## Step 4 — Conversational memory (`src/chat_graph.py` v1)

Wrapped the RAG chain in a LangGraph `StateGraph` to maintain message history across turns.

**State:**
```python
class ChatState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
```
`add_messages` is a reducer — it appends new messages instead of overwriting the list.

**Added query rewriting:** follow-up questions like "And what about food there?" are rewritten into standalone queries ("What is the food like in Beijing?") before hitting the retriever, so ChromaDB finds relevant chunks even when the user uses pronouns.

**Bug fixed:** `SystemMessage(content=...)` is a fixed object — `{context}` never gets substituted. Must use `("system", "...{context}...")` tuple form in `ChatPromptTemplate`.

---

## Step 5 — Google Places tool (`src/places_tool.py`)

Wrapped Google Places Text Search + Details APIs as a callable. Returns name, address, rating, open/closed status, and editorial summary for the top 3 results.

**Key decision:** avoided LangChain's `@tool` + LLM tool-calling pattern. Groq's Llama generates tool calls in Llama's native `<function=...>` format instead of JSON when the message history is complex, causing a 400 error. Solution: explicit routing in Python — the router classifies intent, then we call the function directly.

---

## Step 6 — Multi-node graph with explicit routing (`src/chat_graph.py` v2)

Replaced single-node graph with a branching graph:

```
entry → router → rag    → END
               → places → END
```

The `router` node uses a zero-temperature LLM call to classify intent into `"rag"` or `"places"`. Routing logic lives in Python (`route_after_router`), not in LLM tool calls.

---

## Step 7 — Web search (`src/web_search_tool.py` + `src/chat_graph.py` v3)

Added Tavily as a third data source for time-sensitive queries (visa requirements, current events, prices).

Graph updated:
```
entry → router → rag    → END
               → places → END
               → web    → END
```

Router now classifies into three categories:
- `rag` — general knowledge answerable from PDF guides
- `places` — real-time location data (open hours, nearby places)
- `web` — current internet information

---

## Step 8 — Streamlit UI (`app.py`)

Built a chat interface with:
- `st.cache_resource` to build the graph once per session (avoids reloading ChromaDB on every message)
- `st.session_state` for conversation history persistence across Streamlit reruns
- Route badge on each response (🟢 RAG / 🔵 PLACES / 🟠 WEB) showing which data source was used

---

## Step 9 — Query decomposition

**Problem:** complex questions covering multiple topics ("itinerary + transport + food + history + art") get a single embedding query that can't represent all subtopics simultaneously. k=4 chunks is insufficient.

**Solution:** decompose the question into sub-queries, retrieve independently for each, deduplicate, then merge into one context before answering.

```
complex question
      ↓ LLM decompose
[sub-query 1, sub-query 2, sub-query 3, ...]
      ↓ retrieve k=3 per sub-query
[chunks 1..3, chunks 4..6, chunks 7..9]
      ↓ deduplicate + cap at 6000 chars
merged context → LLM → answer
```

**Token limit issue:** query decomposition with k=10 generated ~22,000 tokens, exceeding Groq free tier (12,000 TPM). Fixed by reducing k=3 per sub-query and capping total context at 6,000 chars before sending to LLM.

---

## Step 10 — Hybrid search (`src/chat_graph.py`)

**Problem:** semantic search alone misses exact proper nouns — specific temple names, restaurant names, Chinese place names.

**Solution:** `EnsembleRetriever` combining two retrievers via Reciprocal Rank Fusion (RRF):

- **Semantic retriever** (ChromaDB) — finds chunks by meaning/concept
- **BM25 retriever** — finds chunks by exact keyword frequency

```
query → semantic retriever → ranked list A
      → BM25 retriever     → ranked list B
      → RRF merge: score = 1/(rank_A + k) + 1/(rank_B + k)
      → top chunks win if they rank high in BOTH lists
```

Weights set to `[0.5, 0.5]` — equal importance. Can be tuned toward semantic (e.g. `[0.7, 0.3]`) for more conceptual queries or toward BM25 (`[0.3, 0.7]`) for more keyword-heavy queries.

**Best for:** queries mixing proper nouns + concepts, e.g. *"Wenshu Monastery Chengdu vegetarian food"*

---

## Evaluation — RAGAS (`notebooks/02_ragas_eval.ipynb`)

Measures three metrics (0–1, higher is better):

| Metric | What it measures |
|--------|-----------------|
| **Faithfulness** | Is the answer grounded in retrieved chunks, or hallucinating? |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Precision** | Are retrieved chunks relevant to the question? |

Uses LLM-as-judge pattern — the same Groq/Llama model scores each response automatically.

---

## Known issues & tuning knobs

| Issue | Tuning knob |
|-------|-------------|
| Broad questions get poor context | Increase k, add query decomposition |
| Follow-up questions miss context | Query rewriting (already added) |
| LLM adds info not in chunks | Lower temperature, stricter system prompt |
| Slow first load | ChromaDB + embedding model cached after first run |
| Groq tool-call format bug | Use explicit routing instead of LLM tool calling |

---

## Next steps

- [ ] Improved Streamlit UI
- [ ] Vision support (photo understanding with Llama 4 Maverick)
- [ ] FastAPI backend endpoint
- [ ] Docker + deployment
