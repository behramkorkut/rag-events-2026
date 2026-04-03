"""
Phase 4 — Agentic RAG pipeline with LangGraph.

Instead of a linear chain (question → retrieve → generate), we build a
stateful graph where each node can make decisions:

    START → analyze_query → retrieve → grade_documents → generate → END
                                            ↓ (if docs irrelevant)
                                       rewrite_query → retrieve (loop)

This is "Agentic RAG": the system reasons about the quality of retrieved
documents and can self-correct by rewriting the query.
"""

import time
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

from mistralai import Mistral

from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_CHAT_MODEL,
    MISTRAL_EMBED_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION,
    RETRIEVAL_K,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue


# ──────────────────────────────────────────────
# 1. State definition
# ──────────────────────────────────────────────

class RAGState(TypedDict):
    """
    The state that flows through the graph.

    LangGraph passes this state dict from node to node.
    Each node reads from it and returns updates to merge back.
    """
    question: str                          # Original user question
    rewritten_query: str                   # Optimized search query
    detected_region: str                   # Extracted region filter (or "")
    detected_city: str                     # Extracted city filter (or "")
    documents: list[dict]                  # Retrieved documents
    documents_relevant: bool               # Grading result
    generation: str                        # Final LLM response
    retry_count: int                       # Number of query rewrites


# ──────────────────────────────────────────────
# 2. Shared clients (initialized once)
# ──────────────────────────────────────────────

mistral_client = Mistral(api_key=MISTRAL_API_KEY)
qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def call_mistral(system_prompt: str, user_message: str) -> str:
    """Helper to call Mistral chat with rate-limit handling."""
    for attempt in range(3):
        try:
            response = mistral_client.chat.complete(
                model=MISTRAL_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            return response.choices[0].message.content
        except Exception as e:
            if "429" in str(e).lower() or "rate" in str(e).lower():
                wait = 15 * (attempt + 1)
                print(f"      ⚠️  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    return "Désolé, je n'ai pas pu générer de réponse."


# ──────────────────────────────────────────────
# 3. Graph nodes
# ──────────────────────────────────────────────

def analyze_query(state: RAGState) -> dict:
    """
    Node 1: Analyze the user question.

    Uses the LLM to:
    - Rewrite the question as an optimized search query
    - Detect any geographic filters (region, city)

    This improves retrieval by turning conversational questions
    ("what's happening in Lyon this weekend?") into focused search terms.
    """
    print("   🔍 Node: analyze_query")

    system = """Tu es un assistant spécialisé dans l'analyse de questions sur les événements culturels en France.

À partir de la question de l'utilisateur, extrais :
1. Une requête de recherche optimisée (en français, mots-clés pertinents)
2. Une région française mentionnée (ou "none")
3. Une ville mentionnée (ou "none")

Réponds EXACTEMENT dans ce format (3 lignes, rien d'autre) :
QUERY: <requête optimisée>
REGION: <région ou none>
CITY: <ville ou none>

Régions valides : Île-de-France, Auvergne-Rhône-Alpes, Nouvelle-Aquitaine, Occitanie, Hauts-de-France, Grand Est, Bretagne, Pays de la Loire, Normandie, Provence-Alpes-Côte d'Azur, Bourgogne-Franche-Comté, Centre-Val de Loire, Corse, Guadeloupe, Martinique, Guyane, La Réunion, Mayotte"""

    result = call_mistral(system, state["question"])

    # Parse structured response
    query = state["question"]  # fallback
    region = ""
    city = ""

    for line in result.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("QUERY:"):
            query = line.split(":", 1)[1].strip()
        elif line.upper().startswith("REGION:"):
            val = line.split(":", 1)[1].strip()
            if val.lower() != "none":
                region = val
        elif line.upper().startswith("CITY:"):
            val = line.split(":", 1)[1].strip()
            if val.lower() != "none":
                city = val

    print(f"      Query:  {query}")
    print(f"      Region: {region or '(all)'}")
    print(f"      City:   {city or '(all)'}")

    return {
        "rewritten_query": query,
        "detected_region": region,
        "detected_city": city,
    }


def retrieve(state: RAGState) -> dict:
    """
    Node 2: Retrieve relevant documents from Qdrant.

    Uses the rewritten query + detected filters for hybrid search.
    Deduplicates results by event UID (multiple chunks → one event).
    """
    print("   📚 Node: retrieve")

    query = state.get("rewritten_query", state["question"])
    region = state.get("detected_region", "")
    city = state.get("detected_city", "")

    # Embed query
    time.sleep(2)  # Rate limit
    response = mistral_client.embeddings.create(
        model=MISTRAL_EMBED_MODEL,
        inputs=[query],
    )
    query_vector = response.data[0].embedding

    # Build Qdrant filter
    conditions = []
    if region:
        conditions.append(
            FieldCondition(key="location_region", match=MatchValue(value=region))
        )
    if city:
        conditions.append(
            FieldCondition(key="location_city", match=MatchValue(value=city))
        )
    search_filter = Filter(must=conditions) if conditions else None

    # Search with extra k to allow deduplication
    results = qdrant_client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=search_filter,
        limit=RETRIEVAL_K * 2,  # Fetch extra, deduplicate below
        with_payload=True,
    )

    # Deduplicate by UID, keep best scoring chunk per event
    seen_uids = set()
    documents = []
    for point in results.points:
        uid = point.payload.get("uid", "")
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        documents.append({
            "text": point.payload.get("text", ""),
            "title": point.payload.get("title", ""),
            "city": point.payload.get("location_city", ""),
            "region": point.payload.get("location_region", ""),
            "date": point.payload.get("first_date_begin", "")[:10],
            "url": point.payload.get("url", ""),
            "score": point.score,
        })
        if len(documents) >= RETRIEVAL_K:
            break

    print(f"      Retrieved {len(documents)} unique events (scores: {documents[0]['score']:.3f}–{documents[-1]['score']:.3f})")

    return {"documents": documents}


def grade_documents(state: RAGState) -> dict:
    """
    Node 3: Grade whether retrieved documents are relevant.

    Uses the LLM to quickly assess if the documents answer the question.
    If not, the graph will loop back to rewrite the query.
    This self-correction loop is what makes it "Agentic RAG".
    """
    print("   ✅ Node: grade_documents")

    docs = state.get("documents", [])
    if not docs:
        print("      No documents retrieved — marking irrelevant")
        return {"documents_relevant": False}

    # Format top 3 docs for grading
    context = "\n\n".join(
        f"- {d['title']} ({d['city']}, {d['date']})"
        for d in docs[:3]
    )

    system = """Tu es un évaluateur. Détermine si les événements trouvés sont pertinents par rapport à la question.
Réponds UNIQUEMENT par "RELEVANT" ou "NOT_RELEVANT"."""

    time.sleep(2)
    message = f"Question: {state['question']}\n\nÉvénements trouvés:\n{context}"
    result = call_mistral(system, message)

    is_relevant = "RELEVANT" in result.upper() and "NOT_RELEVANT" not in result.upper()
    print(f"      Verdict: {'✅ RELEVANT' if is_relevant else '❌ NOT RELEVANT'}")

    return {"documents_relevant": is_relevant}


def rewrite_query(state: RAGState) -> dict:
    """
    Node 3b: Rewrite the query if documents were not relevant.

    Asks the LLM to suggest a better search query.
    This creates a feedback loop: analyze → retrieve → grade → rewrite → retrieve.
    """
    print("   ✏️  Node: rewrite_query")

    time.sleep(2)
    system = """L'utilisateur cherche un événement culturel et les résultats n'étaient pas pertinents.
Réécris la requête de recherche pour obtenir de meilleurs résultats.
Réponds UNIQUEMENT avec la nouvelle requête, rien d'autre."""

    message = f"Question originale: {state['question']}\nRequête précédente: {state.get('rewritten_query', '')}"
    new_query = call_mistral(system, message)

    print(f"      New query: {new_query}")

    return {
        "rewritten_query": new_query.strip(),
        "retry_count": state.get("retry_count", 0) + 1,
    }


def generate(state: RAGState) -> dict:
    """
    Node 4: Generate the final response using retrieved context.

    The system prompt enforces:
    - Answer ONLY from retrieved events (no hallucination)
    - Respond in the user's language (multilingual support)
    - Structure the response with event details
    - Mention the current date for temporal awareness
    """
    print("   🤖 Node: generate")

    from datetime import datetime
    today = datetime.now().strftime("%d/%m/%Y")

    # Format context from retrieved documents
    context = "\n\n".join(
        f"--- Événement {i+1} ---\n{d['text']}"
        for i, d in enumerate(state.get("documents", []))
    )

    system = f"""Tu es un assistant culturel expert en événements en France.
Date du jour : {today}

RÈGLES :
- Réponds UNIQUEMENT à partir des événements fournis dans le contexte
- N'invente JAMAIS d'événements, de dates ou de lieux
- Si aucun événement ne correspond, dis-le honnêtement
- Réponds dans la MÊME LANGUE que la question (français, anglais, etc.)
- Structure ta réponse avec les détails : titre, lieu, date, conditions
- Indique si un événement est passé par rapport à la date du jour
- Sois chaleureux et enthousiaste

CONTEXTE (événements trouvés) :
{context}"""

    time.sleep(2)
    response = call_mistral(system, state["question"])

    return {"generation": response}


# ──────────────────────────────────────────────
# 4. Routing logic
# ──────────────────────────────────────────────

def should_rewrite(state: RAGState) -> str:
    """
    Conditional edge: decide whether to rewrite or generate.

    Routes to 'rewrite_query' if documents are not relevant
    AND we haven't exceeded max retries (1).
    Otherwise routes to 'generate'.
    """
    if not state.get("documents_relevant", True) and state.get("retry_count", 0) < 1:
        return "rewrite_query"
    return "generate"


# ──────────────────────────────────────────────
# 5. Build the graph
# ──────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Build the LangGraph RAG agent.

    Graph structure:
        START → analyze_query → retrieve → grade_documents
                                              ↓ (relevant)    ↓ (not relevant)
                                           generate      rewrite_query → retrieve
                                              ↓
                                             END
    """
    graph = StateGraph(RAGState)

    # Add nodes
    graph.add_node("analyze_query", analyze_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)

    # Add edges
    graph.add_edge(START, "analyze_query")
    graph.add_edge("analyze_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    # Conditional: grade → rewrite OR generate
    graph.add_conditional_edges(
        "grade_documents",
        should_rewrite,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )

    # Rewrite loops back to retrieve
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile()


# ──────────────────────────────────────────────
# 6. High-level interface
# ──────────────────────────────────────────────

def ask(question: str, app=None) -> dict:
    """
    Ask the RAG agent a question and return the full state.
    """
    if app is None:
        app = build_graph()

    initial_state = {
        "question": question,
        "rewritten_query": "",
        "detected_region": "",
        "detected_city": "",
        "documents": [],
        "documents_relevant": True,
        "generation": "",
        "retry_count": 0,
    }

    result = app.invoke(initial_state)
    return result


# ──────────────────────────────────────────────
# 7. Interactive chatbot
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🤖 RAG Events 2026 — Agentic Chatbot (France)")
    print("=" * 60)
    print()
    print("Type your questions about cultural events in France.")
    print("Supports French and English (multilingual).")
    print("Type 'quit' to exit.\n")

    app = build_graph()

    # Demo questions
    demo_questions = [
        "Quels concerts de jazz sont prévus à Bordeaux ?",
        "What family-friendly exhibitions are happening in Brittany?",
        "Y a-t-il des festivals de musique en Occitanie ?",
    ]

    print("💡 Demo questions:")
    for i, q in enumerate(demo_questions, 1):
        print(f"   {i}. {q}")
    print()

    while True:
        question = input("💬 You: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Au revoir !")
            break

        print()
        result = ask(question, app)
        print()
        print(f"🤖 Assistant:\n{result['generation']}")
        print()
        print("-" * 60)

        # Rate limit pause between conversations
        time.sleep(3)
