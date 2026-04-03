"""
Phase 3.2 — Embed documents and index them in Qdrant.

Uses Mistral Embed (1024-dim) via the Mistral API free tier.
Qdrant stores vectors + metadata payload for hybrid search
(semantic similarity + metadata filtering).
"""

import json
import time
from mistralai import Mistral

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_EMBED_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION,
    DOCUMENTS_PATH,
)


# ──────────────────────────────────────────────
# 1. Embedding helper
# ──────────────────────────────────────────────

def get_embeddings(texts: list[str], client: Mistral) -> list[list[float]]:
    """
    Get embeddings for a batch of texts using Mistral Embed.
    
    Mistral Embed produces 1024-dimensional vectors.
    Free tier: 1 request/second global limit.
    """
    response = client.embeddings.create(
        model=MISTRAL_EMBED_MODEL,
        inputs=texts,
    )
    return [item.embedding for item in response.data]


# ──────────────────────────────────────────────
# 2. Qdrant collection management
# ──────────────────────────────────────────────

def create_collection(client: QdrantClient, collection_name: str = QDRANT_COLLECTION):
    """
    Create a Qdrant collection for 1024-dim Mistral embeddings.
    
    Uses Cosine distance (standard for text embeddings).
    Drops existing collection if present (for re-indexing).
    """
    # Check if exists
    collections = [c.name for c in client.get_collections().collections]
    if collection_name in collections:
        print(f"   🗑️  Dropping existing collection '{collection_name}'")
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=1024,  # Mistral Embed dimension
            distance=Distance.COSINE,
        ),
    )
    print(f"   ✅ Created collection '{collection_name}' (1024-dim, Cosine)")


# ──────────────────────────────────────────────
# 3. Indexing pipeline
# ──────────────────────────────────────────────

def index_documents(
    documents: list[dict],
    batch_size: int = 20,
    pause: float = 2.5,
) -> None:
    """
    Embed and index all documents into Qdrant.

    Process:
    1. Batch documents (20 per API call to stay within free tier limits)
    2. Call Mistral Embed for each batch
    3. Upsert vectors + metadata into Qdrant
    4. Pause between batches to respect rate limits (1 req/s)
    
    Args:
        documents: list of {text, metadata} dicts
        batch_size: docs per embedding API call (keep low for free tier)
        pause: seconds between batches (>= 2s for free tier safety)
    """
    mistral_client = Mistral(api_key=MISTRAL_API_KEY)
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # Create/recreate collection
    create_collection(qdrant_client)

    total_batches = (len(documents) + batch_size - 1) // batch_size
    indexed = 0

    print(f"\n   🚀 Indexing {len(documents):,} documents in {total_batches} batches")
    print(f"      Batch size: {batch_size} | Pause: {pause}s")
    print()

    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        batch_num = i // batch_size + 1
        texts = [doc["text"] for doc in batch]

        # Retry logic for rate limits
        for attempt in range(3):
            try:
                embeddings = get_embeddings(texts, mistral_client)
                break
            except Exception as e:
                error_str = str(e).lower()
                if "429" in error_str or "rate" in error_str:
                    wait = 30 * (attempt + 1)
                    print(f"   ⚠️  Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"   ❌ Error batch {batch_num}: {e}")
                    raise

        # Build Qdrant points
        points = []
        for j, (doc, embedding) in enumerate(zip(batch, embeddings)):
            point_id = i + j  # Unique integer ID
            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "text": doc["text"],
                        **doc["metadata"],
                    },
                )
            )

        # Upsert to Qdrant
        qdrant_client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points,
        )

        indexed += len(batch)
        if batch_num % 25 == 0 or batch_num == total_batches:
            print(f"   📦 Batch {batch_num}/{total_batches} — {indexed:,} indexed")

        time.sleep(pause)

    print(f"\n   ✅ Indexing complete: {indexed:,} vectors in Qdrant")


# ──────────────────────────────────────────────
# 4. Search helpers
# ──────────────────────────────────────────────

def search(
    query: str,
    k: int = 5,
    region: str | None = None,
    city: str | None = None,
) -> list[dict]:
    """
    Search Qdrant with optional metadata filters.

    This is where Qdrant shines vs FAISS: you can combine semantic
    similarity with structured filters in a single query.
    
    Example: search("concert jazz", region="Bretagne") returns
    semantically similar results ONLY from Bretagne.
    """
    mistral_client = Mistral(api_key=MISTRAL_API_KEY)
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # Embed the query
    query_embedding = get_embeddings([query], mistral_client)[0]

    # Build optional filter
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

    # Search
    results = qdrant_client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_embedding,
        query_filter=search_filter,
        limit=k,
        with_payload=True,
    )

    return [
        {
            "score": point.score,
            "text": point.payload.get("text", ""),
            "title": point.payload.get("title", ""),
            "city": point.payload.get("location_city", ""),
            "region": point.payload.get("location_region", ""),
            "date": point.payload.get("first_date_begin", "")[:10],
            "url": point.payload.get("url", ""),
        }
        for point in results.points
    ]


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🔢 RAG Events 2026 — Qdrant Indexing")
    print("=" * 60)
    print()

    # Load preprocessed documents
    print(f"   📂 Loading documents from {DOCUMENTS_PATH}")
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)
    print(f"   📄 Loaded {len(documents):,} documents")

    # Index
    index_documents(documents)

    # Test searches
    print()
    print("=" * 60)
    print("🔍 Test Searches")
    print("=" * 60)

    test_queries = [
        {"query": "concert de jazz", "region": None, "city": None},
        {"query": "exposition pour enfants", "region": "Bretagne", "city": None},
        {"query": "théâtre", "region": None, "city": "Lyon"},
        {"query": "festival de musique en plein air", "region": "Occitanie", "city": None},
        {"query": "atelier créatif", "region": None, "city": None},
    ]

    time.sleep(3)  # Wait for rate limit reset

    for tq in test_queries:
        q = tq["query"]
        region = tq["region"]
        city = tq["city"]

        filter_str = ""
        if region:
            filter_str += f" [region={region}]"
        if city:
            filter_str += f" [city={city}]"

        print(f"\n   💬 \"{q}\"{filter_str}")
        print("   " + "-" * 50)

        time.sleep(3)  # Rate limit pause between queries

        results = search(q, k=3, region=region, city=city)
        for r in results:
            print(f"     🎭 {r['title'][:55]}")
            print(f"        {r['city']}, {r['region']} | {r['date']} | score: {r['score']:.3f}")

    print("\n✅ Qdrant indexing and search test complete.")
