"""
app.py — Portfolio-grade Streamlit UI for the China Travel Assistant.
Run with: streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import HumanMessage, AIMessage

sys.path.insert(0, str(Path(__file__).parent / "src"))
from chat_graph import build_chat_graph

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="China Travel Assistant",
    page_icon="🐉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0f1117;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #161b27;
    border-right: 1px solid #2a2f3e;
}

[data-testid="stSidebar"] .stMarkdown p {
    color: #8b95a8;
    font-size: 0.85rem;
    line-height: 1.6;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background-color: transparent !important;
    border: none !important;
    padding: 0.5rem 0 !important;
}

/* User bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
    background: linear-gradient(135deg, #1e3a5f, #1a3350);
    border: 1px solid #2a4a6e;
    border-radius: 18px 18px 4px 18px;
    padding: 14px 18px;
    color: #e2e8f0;
    max-width: 80%;
    margin-left: auto;
}

/* Assistant bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
    background: #1a1f2e;
    border: 1px solid #2a2f3e;
    border-radius: 18px 18px 18px 4px;
    padding: 14px 18px;
    color: #e2e8f0;
    max-width: 85%;
}

/* ── Source badge ── */
.source-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.badge-rag {
    background: #0d2818;
    color: #4ade80;
    border: 1px solid #166534;
}
.badge-places {
    background: #0d1f3c;
    color: #60a5fa;
    border: 1px solid #1e3a5f;
}
.badge-web {
    background: #2d1810;
    color: #fb923c;
    border: 1px solid #7c2d12;
}
.badge-vision {
    background: #1e1030;
    color: #c084fc;
    border: 1px solid #6b21a8;
}

/* ── Tech pill ── */
.tech-pill {
    display: inline-block;
    background: #1e2433;
    border: 1px solid #2a3048;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 0.75rem;
    color: #94a3b8;
    margin: 2px 2px;
}

/* ── Section header in sidebar ── */
.sidebar-section {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #4a5568;
    margin: 20px 0 8px 0;
}

/* ── Welcome card ── */
.welcome-card {
    background: linear-gradient(135deg, #161b27, #1a1f2e);
    border: 1px solid #2a2f3e;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
    text-align: center;
}
.welcome-title {
    font-size: 1.8rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 8px;
}
.welcome-sub {
    color: #64748b;
    font-size: 0.95rem;
}

/* ── Suggestion chip ── */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 16px;
}
.chip {
    background: #1e2433;
    border: 1px solid #2a3048;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.8rem;
    color: #94a3b8;
    cursor: pointer;
}

/* ── Input box ── */
[data-testid="stChatInput"] {
    background: #161b27 !important;
    border: 1px solid #2a2f3e !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea {
    color: #e2e8f0 !important;
}

/* ── Divider ── */
hr {
    border-color: #2a2f3e !important;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐉 China Travel Assistant")
    st.markdown(
        "An AI travel companion powered by Retrieval-Augmented Generation. "
        "Ask anything about travelling in China — from ancient temples to street food."
    )

    st.markdown('<div class="sidebar-section">Data Sources</div>', unsafe_allow_html=True)
    st.markdown("""
<span class="source-badge badge-rag">🟢 RAG</span> Lonely Planet guides (PDF)<br><br>
<span class="source-badge badge-places">🔵 Places</span> Google Places API<br><br>
<span class="source-badge badge-web">🟠 Web</span> Live web search (Tavily)<br><br>
<span class="source-badge badge-vision">🟣 Vision</span> Llama 4 Scout (image)
""", unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Tech Stack</div>', unsafe_allow_html=True)
    techs = [
        "LangChain", "LangGraph", "ChromaDB", "Groq",
        "Llama 3.3-70b", "Llama 4 Scout", "HuggingFace", "BM25", "Google Places",
        "Tavily", "Streamlit", "Python"
    ]
    pills = "".join(f'<span class="tech-pill">{t}</span>' for t in techs)
    st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
```
User query / image
    ↓
Router (LLM)
    ├─ RAG    → Query decomposition
    │           → Hybrid search
    │           → ChromaDB
    ├─ Places → Google Places API
    ├─ Web    → Tavily search
    └─ Vision → Llama 4 Scout
                → Web enrichment
    ↓
Answer
```
""")

    st.markdown("---")
    st.markdown('<div class="sidebar-section">Upload a photo</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Identify any travel photo",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        st.session_state.uploaded_file = uploaded_file
        st.image(uploaded_file, use_container_width=True)
        st.caption("📷 Image ready — type a question or just press Enter")
    elif not uploaded_file:
        st.session_state.uploaded_file = None

    st.markdown("---")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.display  = []
        st.rerun()


# ── Graph (cached) ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_graph():
    with st.spinner("Loading knowledge base..."):
        return build_chat_graph()

app = get_graph()

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "display" not in st.session_state:
    st.session_state.display  = []
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

# ── Main content area ──────────────────────────────────────────────────────────
col_main, col_pad = st.columns([3, 0.01])

with col_main:
    # Welcome card — only shown when conversation is empty
    if not st.session_state.display:
        st.markdown("""
<div class="welcome-card">
    <div class="welcome-title">🐉 China Travel Assistant</div>
    <div class="welcome-sub">
        Powered by RAG on Lonely Planet guides · Google Places · Live web search
    </div>
    <div class="chip-row">
        <span class="chip">🗺️ Plan an itinerary</span>
        <span class="chip">🍜 Find vegetarian food</span>
        <span class="chip">🏯 Explore temples</span>
        <span class="chip">🚄 Transport options</span>
        <span class="chip">📍 Places near me</span>
        <span class="chip">🌐 Visa requirements</span>
    </div>
</div>
""", unsafe_allow_html=True)

    # Conversation history
    for item in st.session_state.display:
        role, text, badge = item["role"], item["text"], item.get("badge", "")
        with st.chat_message(role):
            if item.get("image"):
                st.image(item["image"], width=300)
            if badge:
                st.markdown(badge, unsafe_allow_html=True)
            st.markdown(text)

    # ── Chat input ─────────────────────────────────────────────────────────────
    if user_input := st.chat_input("Ask about China travel, or upload a photo in the sidebar..."):
        f = st.session_state.uploaded_file
        image_bytes = f.read() if f else b""

        # Show user message
        with st.chat_message("user"):
            if f:
                st.image(f, width=300)
            st.markdown(user_input or "What is this place?")

        st.session_state.display.append({
            "role":  "user",
            "text":  user_input or "What is this place?",
            "image": f if f else None,
        })

        st.session_state.messages.append(
            HumanMessage(content=user_input or "What is this place?")
        )

        with st.chat_message("assistant"):
            route_placeholder = st.empty()
            with st.spinner(""):
                result = app.invoke({
                    "messages":    st.session_state.messages,
                    "route":       "",
                    "image_bytes": image_bytes,
                })

            ai_message = result["messages"][-1]
            route = result.get("route", "")

            badge_map = {
                "rag":    '<span class="source-badge badge-rag">🟢 Travel Guides</span>',
                "places": '<span class="source-badge badge-places">🔵 Google Places</span>',
                "web":    '<span class="source-badge badge-web">🟠 Web Search</span>',
                "vision": '<span class="source-badge badge-vision">🟣 Vision + Web</span>',
            }
            badge_html = badge_map.get(route, "")

            route_placeholder.markdown(badge_html, unsafe_allow_html=True)
            st.markdown(ai_message.content)

        st.session_state.messages = list(result["messages"])
        st.session_state.display.append({
            "role":  "assistant",
            "text":  ai_message.content,
            "badge": badge_html,
        })

        # Auto-scroll to bottom after each response
        components.html("""
            <script>
                window.parent.document.querySelector(
                    '[data-testid="stAppScrollToBottomContainer"]'
                )?.scrollTo(0, 999999);
            </script>
        """, height=0)
