"""
chat_graph.py — RAG chatbot with conversational memory (LangGraph),
Google Places for real-time location data, and Tavily for web search.
The router classifies each question and directs it to the right node.
"""

import os
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict

import sys
sys.path.insert(0, str(Path(__file__).parent))
from places_tool import find_places
from web_search_tool import web_search
from vision_node import make_vision_node

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
CHROMA_DIR      = Path(__file__).parent.parent / "data" / "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL       = "llama-3.3-70b-versatile"


# ── 1. State ───────────────────────────────────────────────────────────────────
class ChatState(TypedDict):
    messages:    Annotated[Sequence[BaseMessage], add_messages]
    route:       str    # "rag" | "places" | "web" | "vision"
    image_bytes: bytes  # set by the UI when an image is uploaded, else b""


# ── 2. Shared resources ────────────────────────────────────────────────────────
def build_retriever():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    # Semantic retriever — finds chunks by meaning
    semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # BM25 retriever — finds chunks by exact keyword matches.
    # Needs all documents loaded into memory (fine for our scale).
    all_docs = vectorstore.get()["documents"]
    from langchain_core.documents import Document
    bm25_docs = [Document(page_content=text) for text in all_docs]
    bm25_retriever = BM25Retriever.from_documents(bm25_docs, k=3)

    # EnsembleRetriever combines both via Reciprocal Rank Fusion.
    # weights=[0.5, 0.5] means equal importance — tune if needed.
    return EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )


def build_llm():
    return ChatGroq(model=LLM_MODEL, temperature=0.2,
                    api_key=os.getenv("GROQ_API_KEY"))


def build_plain_llm():
    """Zero-temperature LLM for deterministic tasks (routing, query rewriting)."""
    return ChatGroq(model=LLM_MODEL, temperature=0,
                    api_key=os.getenv("GROQ_API_KEY"))


# ── 3. Router node ─────────────────────────────────────────────────────────────
def make_router_node(plain_llm):
    """
    Classifies intent into one of three routes:
    - 'rag'    : general travel knowledge from the PDF guides
    - 'places' : real-time location data (open now, nearby, ratings)
    - 'web'    : current info not in the guides (news, recent events, tips)
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system",
            "Classify the user's latest message into exactly one category:\n"
            "- 'places': needs real-time location data (open now, find nearby, ratings)\n"
            "- 'web': needs current internet information (recent news, travel tips, "
            "  weather, visa requirements, prices, anything time-sensitive). "
            "  ALSO use 'web' if the user explicitly says things like 'look online', "
            "'search the web', 'check online', 'find on the internet', 'look it up'.\n"
            "- 'rag': general travel knowledge a guidebook would cover\n\n"
            "Reply with ONLY one word: places, web, or rag"
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    chain = prompt | plain_llm | StrOutputParser()

    def router_node(state: ChatState) -> dict:
        # If image is present, always go to vision regardless of text
        if state.get("image_bytes"):
            print("[router] → vision (image detected)")
            return {"route": "vision"}

        raw = chain.invoke({"messages": state["messages"]}).strip().lower()
        if "places" in raw:
            route = "places"
        elif "web" in raw:
            route = "web"
        else:
            route = "rag"
        print(f"[router] → {route}")
        return {"route": route}

    return router_node


# ── 4. RAG node ────────────────────────────────────────────────────────────────
def make_rag_node(retriever, llm, plain_llm):
    """
    Rewrites question → decomposes into sub-queries → retrieves for each →
    merges contexts → answers with full conversation history.
    """

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "Rewrite the user's latest question as a fully standalone question "
            "(no pronouns, no references to prior turns). "
            "Return ONLY the rewritten question."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    decompose_prompt = ChatPromptTemplate.from_template(
        "Break the following travel question into 2-4 specific sub-queries "
        "that can each be searched independently in a travel guide. "
        "Return ONLY a Python list of strings, e.g. [\"query1\", \"query2\"].\n\n"
        "Question: {question}"
    )

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are a travel assistant. Answer using ONLY the context below. "
            "If the answer is not there, say so.\n\nContext:\n{context}"
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    def parse_sub_queries(raw: str) -> list[str]:
        """Extract list of strings from LLM output robustly."""
        import ast, re
        # Find the first [...] block in the output
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            try:
                return ast.literal_eval(match.group())
            except Exception:
                pass
        # Fallback: treat each non-empty line as a sub-query
        return [line.strip('- "\'') for line in raw.splitlines() if line.strip()]

    def rag_node(state: ChatState) -> dict:
        # Step 1: make question standalone
        standalone = (contextualize_prompt | plain_llm | StrOutputParser()).invoke(
            {"messages": state["messages"]}
        )
        print(f"[standalone] {standalone}")

        # Step 2: decompose into sub-queries
        raw_queries = (decompose_prompt | plain_llm | StrOutputParser()).invoke(
            {"question": standalone}
        )
        sub_queries = parse_sub_queries(raw_queries)
        print(f"[sub-queries] {sub_queries}")

        # Step 3: retrieve for each sub-query and deduplicate by content
        seen, all_docs = set(), []
        for q in sub_queries:
            for doc in retriever.invoke(q):
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    all_docs.append(doc)

        # Cap total context at ~6000 chars to stay within Groq's free tier token limit
        MAX_CONTEXT_CHARS = 6000
        print(f"[retrieved] {len(all_docs)} unique chunks")
        context, total = [], 0
        for doc in all_docs:
            if total + len(doc.page_content) > MAX_CONTEXT_CHARS:
                break
            context.append(doc.page_content)
            total += len(doc.page_content)
        context = "\n\n".join(context)
        print(f"[context] {total} chars sent to LLM")

        # Step 4: answer using merged context + full history
        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "messages": state["messages"],
        })
        return {"messages": [AIMessage(content=answer)]}

    return rag_node


# ── 5. Places node ─────────────────────────────────────────────────────────────
def make_places_node(llm, plain_llm):
    """Extracts a search query → calls Google Places → formats the answer."""

    query_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "Extract a concise Google Places search query from the user's latest message. "
            "Include the location if mentioned. Return ONLY the search query string."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are a travel assistant. Use the places data below to answer the user. "
            "Be concise and helpful.\n\nPlaces data:\n{data}"
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    def places_node(state: ChatState) -> dict:
        search_query = (query_prompt | plain_llm | StrOutputParser()).invoke(
            {"messages": state["messages"]}
        )
        print(f"[places query] {search_query}")

        places_data = find_places.invoke({"query": search_query})

        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "data": places_data,
            "messages": state["messages"],
        })
        return {"messages": [AIMessage(content=answer)]}

    return places_node


# ── 6. Web search node ─────────────────────────────────────────────────────────
def make_web_node(llm, plain_llm):
    """Extracts a search query → calls Tavily → formats the answer."""

    query_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "Extract a concise web search query from the user's latest message. "
            "Make it specific and include relevant context (location, topic). "
            "Return ONLY the search query string."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system",
            "You are a travel assistant. Use the web search results below to answer "
            "the user. Cite sources where useful. Be concise.\n\nSearch results:\n{data}"
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

    def web_node(state: ChatState) -> dict:
        search_query = (query_prompt | plain_llm | StrOutputParser()).invoke(
            {"messages": state["messages"]}
        )
        print(f"[web query] {search_query}")

        search_results = web_search(search_query)

        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "data": search_results,
            "messages": state["messages"],
        })
        return {"messages": [AIMessage(content=answer)]}

    return web_node


# ── 7. Routing function ────────────────────────────────────────────────────────
def route_after_router(state: ChatState) -> str:
    return state["route"]


# ── 8. Assemble the graph ──────────────────────────────────────────────────────
def build_chat_graph():
    retriever = build_retriever()
    llm       = build_llm()
    plain_llm = build_plain_llm()

    graph = StateGraph(ChatState)

    graph.add_node("router", make_router_node(plain_llm))
    graph.add_node("rag",    make_rag_node(retriever, llm, plain_llm))
    graph.add_node("places", make_places_node(llm, plain_llm))
    graph.add_node("web",    make_web_node(llm, plain_llm))
    graph.add_node("vision", make_vision_node(llm))

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"rag": "rag", "places": "places", "web": "web", "vision": "vision"},
    )

    graph.add_edge("rag",    END)
    graph.add_edge("places", END)
    graph.add_edge("web",    END)
    graph.add_edge("vision", END)

    return graph.compile()


# ── 9. REPL ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = build_chat_graph()
    history = []

    print("Travel chatbot ready. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break

        history.append(HumanMessage(content=user_input))
        result = app.invoke({"messages": history, "route": ""})

        ai_message = result["messages"][-1]
        history = list(result["messages"])
        print(f"\nAssistant: {ai_message.content}\n")
