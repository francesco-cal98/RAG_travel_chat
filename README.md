# 🐉 China Travel Assistant

> *"ChatGPT gives you the Great Wall. This gives you the hole-in-the-wall."*

---

## The story behind this

My girlfriend and I travel a lot. And like most people, we spent hours asking ChatGPT to plan our itineraries — only to get the same polished, tourist-brochure answers every time. Great Wall, Forbidden City, dim sum. Repeat.

What we actually wanted was the stuff that takes years to know: the Taoist temples hidden in Sichuan valleys, the night markets that don't appear on Google Maps, the local trains that are cheaper and more beautiful than the bullet train. The kind of knowledge that lives in a well-worn Lonely Planet guide, not in a general-purpose language model.

At the same time, I wanted to go deeper into two things I'd been meaning to learn properly: **Retrieval-Augmented Generation** and **agentic orchestration**. Not toy examples — a real system that routes queries intelligently, retrieves from multiple sources, and knows when to look in a book versus when to search the web.

So I built this. A travel assistant grounded in actual Lonely Planet guides, augmented with live data from Google Places and the web, and capable of looking at a photo of a temple and telling you its history.

---

## What it does

- **Ask about destinations** → retrieves answers from Lonely Planet PDFs using hybrid semantic + keyword search
- **Find places nearby** → queries Google Places API for real-time ratings, open hours, addresses
- **Ask time-sensitive questions** → searches the live web (visa requirements, current prices, recent events)
- **Upload a travel photo** → Llama 4 Scout identifies it and enriches the answer with web search
- **Multi-turn conversation** → remembers context across turns so follow-ups like *"what about food there?"* work correctly

---

## Architecture

```
User message / photo
        ↓
   Router (LLM)
        │
        ├─── RAG ──────────────► Query decomposition
        │                        → Hybrid search (BM25 + Semantic)
        │                        → ChromaDB retrieval
        │                        → Groq / Llama 3.3-70b
        │
        ├─── Places ───────────► Google Places API
        │                        → Groq / Llama 3.3-70b
        │
        ├─── Web ──────────────► Tavily search
        │                        → Groq / Llama 3.3-70b
        │
        └─── Vision ───────────► Llama 4 Scout (image → text)
                                 → Tavily web enrichment
                                 → Groq / Llama 3.3-70b
```

**Key design decisions:**
- Explicit routing in Python instead of LLM tool-calling — avoids Groq's Llama tool-call format bug
- Query decomposition for complex multi-topic questions (itineraries, cultural guides)
- BM25 + semantic ensemble retriever — semantic alone misses proper nouns like temple names
- Context capped at 6,000 chars to stay within Groq free tier (12K TPM)

---

## Tech stack

| Layer | Tool |
|-------|------|
| LLM | [Groq](https://groq.com) + Llama 3.3-70b-versatile |
| Vision | Llama 4 Scout (via Groq) |
| Vector store | ChromaDB (local) |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace, runs locally) |
| RAG framework | LangChain LCEL |
| Agentic memory | LangGraph StateGraph |
| Hybrid search | BM25 + ChromaDB via `EnsembleRetriever` |
| Location data | Google Places API |
| Web search | Tavily |
| Frontend | Streamlit |

---

## Run it locally

**1. Clone and set up environment**
```bash
git clone https://github.com/your-username/RAG_travel_chat.git
cd RAG_travel_chat
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

**2. Add your API keys**
```bash
cp .env.example .env
# Edit .env and fill in your keys
```

You need:
- **Groq** — free at [console.groq.com](https://console.groq.com)
- **Google Places** — [console.cloud.google.com](https://console.cloud.google.com) (enable Places API, $200/month free credit)
- **Tavily** — free tier at [app.tavily.com](https://app.tavily.com)

**3. Add your travel guide PDFs**

Drop any travel guide PDFs into `data/pdfs/` then run:
```bash
python src/ingest.py
```
This builds the ChromaDB vector store. Only needed once (or when you add new PDFs).

**4. Launch**
```bash
streamlit run app.py
```

---

## Project structure

```
RAG_travel_chat/
├── src/
│   ├── ingest.py          # PDF → chunks → ChromaDB
│   ├── rag_chain.py       # Basic RAG chain (LCEL)
│   ├── chat_graph.py      # LangGraph multi-node graph
│   ├── places_tool.py     # Google Places wrapper
│   ├── web_search_tool.py # Tavily wrapper
│   └── vision_node.py     # Llama 4 Scout + web enrichment
├── notebooks/
│   ├── 01_ingest_explore.ipynb   # Visualise ingestion pipeline
│   └── 02_ragas_eval.ipynb       # RAG quality evaluation
├── data/
│   └── pdfs/              # Your travel guides go here (not in git)
├── app.py                 # Streamlit frontend
├── PROJECT_LOG.md         # Step-by-step build log
└── requirements.txt
```

---

## What I learned

Building this taught me more about RAG failure modes than any tutorial: why chunk size matters, why broad questions break naive retrieval, why tool-calling fails on smaller models, and why explicit routing often beats letting the LLM decide everything. The `PROJECT_LOG.md` documents every bug, fix, and architectural decision along the way.
