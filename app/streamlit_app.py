"""
Phase 6 — Streamlit chat interface for RAG Events 2026.

A clean, production-style chatbot UI with:
- Conversational chat interface with message history
- Sidebar filters (region, city)
- Source documents display (expandable)
- Agent reasoning trace (expandable)
"""

import streamlit as st
import time

from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_EMBED_MODEL,
    MISTRAL_CHAT_MODEL,
    QDRANT_COLLECTION,
    QDRANT_HOST,
    QDRANT_PORT,
    RETRIEVAL_K,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)
from src.graph import build_graph


# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Events 2026 — Cultural Events Assistant",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/color/96/theatre-mask.png", width=80)
    st.title("RAG Events 2026")
    st.caption("Powered by Mistral AI + Qdrant + LangGraph")

    st.divider()

    st.subheader("About")
    st.markdown(
        """
        An AI-powered cultural events assistant for France.
        
        Ask questions in **French** or **English** about concerts, 
        exhibitions, workshops, festivals, and more across all 
        French regions.
        
        **Stack:** Mistral Small (LLM) · Mistral Embed · 
        Qdrant (vector DB) · LangGraph (agent) · Streamlit (UI)
        """
    )

    st.divider()

    st.subheader("Configuration")
    st.markdown(f"""
    - **LLM:** `{MISTRAL_CHAT_MODEL}`
    - **Embeddings:** `{MISTRAL_EMBED_MODEL}`
    - **Vector DB:** Qdrant (`{QDRANT_HOST}:{QDRANT_PORT}`)
    - **Collection:** `{QDRANT_COLLECTION}`
    - **Retrieval K:** {RETRIEVAL_K}
    - **Temperature:** {LLM_TEMPERATURE}
    """)

    st.divider()

    st.subheader("Sample questions")
    sample_questions = [
        "Quels concerts de jazz à Bordeaux ?",
        "Family-friendly museums in Paris?",
        "Événements gratuits en Bretagne",
        "Spectacles de danse en Île-de-France",
        "What outdoor festivals are in Occitanie?",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sample_{q}", use_container_width=True):
            st.session_state["prefill_question"] = q


# ──────────────────────────────────────────────
# Initialize session state
# ──────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "graph" not in st.session_state:
    with st.spinner("Loading RAG pipeline..."):
        st.session_state.graph = build_graph()


# ──────────────────────────────────────────────
# Chat UI
# ──────────────────────────────────────────────

st.title("🎭 Cultural Events Assistant")
st.caption("Ask me anything about cultural events in France — in French or English!")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources if available
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 Source documents"):
                for doc in message["sources"]:
                    st.markdown(
                        f"**{doc['title']}** — {doc['city']}, {doc['region']} "
                        f"| {doc['date']} | Score: {doc['score']:.3f}"
                    )
                    if doc.get("url"):
                        st.markdown(f"[🔗 Link]({doc['url']})")
                    st.divider()

        # Show reasoning trace if available
        if message["role"] == "assistant" and "trace" in message:
            with st.expander("🔍 Agent reasoning trace"):
                trace = message["trace"]
                st.markdown(f"**Rewritten query:** {trace.get('rewritten_query', 'N/A')}")
                st.markdown(f"**Detected region:** {trace.get('detected_region', 'All')}")
                st.markdown(f"**Detected city:** {trace.get('detected_city', 'All')}")
                st.markdown(f"**Retries:** {trace.get('retry_count', 0)}")


# ──────────────────────────────────────────────
# Handle input
# ──────────────────────────────────────────────

# Check for prefilled question from sidebar
prefill = st.session_state.pop("prefill_question", None)
user_input = st.chat_input("Ask about cultural events in France...")

question = prefill or user_input

if question:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching events and generating response..."):
            try:
                result = st.session_state.graph.invoke({
                    "question": question,
                    "rewritten_query": "",
                    "detected_region": "",
                    "detected_city": "",
                    "documents": [],
                    "documents_relevant": True,
                    "generation": "",
                    "retry_count": 0,
                })

                response = result.get("generation", "Sorry, I couldn't generate a response.")
                st.markdown(response)

                # Prepare sources
                sources = [
                    {
                        "title": d.get("title", ""),
                        "city": d.get("city", ""),
                        "region": d.get("region", ""),
                        "date": d.get("date", ""),
                        "score": d.get("score", 0),
                        "url": d.get("url", ""),
                    }
                    for d in result.get("documents", [])
                ]

                # Prepare trace
                trace = {
                    "rewritten_query": result.get("rewritten_query", ""),
                    "detected_region": result.get("detected_region", ""),
                    "detected_city": result.get("detected_city", ""),
                    "retry_count": result.get("retry_count", 0),
                }

                # Show sources
                if sources:
                    with st.expander("📚 Source documents"):
                        for doc in sources:
                            st.markdown(
                                f"**{doc['title']}** — {doc['city']}, {doc['region']} "
                                f"| {doc['date']} | Score: {doc['score']:.3f}"
                            )
                            if doc.get("url"):
                                st.markdown(f"[🔗 Link]({doc['url']})")
                            st.divider()

                # Show reasoning trace
                with st.expander("🔍 Agent reasoning trace"):
                    st.markdown(f"**Rewritten query:** {trace.get('rewritten_query', 'N/A')}")
                    st.markdown(f"**Detected region:** {trace.get('detected_region', 'All')}")
                    st.markdown(f"**Detected city:** {trace.get('detected_city', 'All')}")
                    st.markdown(f"**Retries:** {trace.get('retry_count', 0)}")

                # Store in history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources,
                    "trace": trace,
                })

            except Exception as e:
                error_msg = f"⚠️ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
