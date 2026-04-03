"""
Phase 3.1 — Preprocess events into text documents for embedding.

Each event is converted into a natural-language text block, then split
into chunks if necessary. Metadata is preserved for Qdrant filtering.
"""

import json
from src.config import (
    CLEAN_DATA_PATH,
    DOCUMENTS_PATH,
    MAX_CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def build_event_text(event: dict) -> str:
    """
    Build a natural-language text block from a structured event dict.

    Uses semantic prefixes (not Markdown) for better embedding quality.
    Embedding models perform best on natural language, not formatted syntax.
    """
    parts = [f"Événement : {event['title']}"]

    if event.get("description"):
        parts.append(f"Description : {event['description']}")

    if event.get("long_description"):
        parts.append(f"Détails : {event['long_description']}")

    if event.get("daterange"):
        parts.append(f"Dates : {event['daterange']}")
    elif event.get("first_date_begin"):
        date_str = event["first_date_begin"][:10]
        if event.get("last_date_end"):
            date_str += f" au {event['last_date_end'][:10]}"
        parts.append(f"Dates : {date_str}")

    location_parts = []
    if event.get("location_name"):
        location_parts.append(event["location_name"])
    if event.get("location_address"):
        location_parts.append(event["location_address"])
    if event.get("location_city"):
        location_parts.append(event["location_city"])
    if event.get("location_department"):
        location_parts.append(f"({event['location_department']})")
    if event.get("location_region"):
        location_parts.append(f"— {event['location_region']}")
    if location_parts:
        parts.append(f"Lieu : {', '.join(location_parts)}")

    if event.get("conditions"):
        parts.append(f"Conditions : {event['conditions']}")

    if event.get("keywords"):
        kw = event["keywords"]
        if isinstance(kw, list):
            kw = ", ".join(kw)
        parts.append(f"Mots-clés : {kw}")

    if event.get("age_min") or event.get("age_max"):
        age = ""
        if event.get("age_min"):
            age += f"à partir de {event['age_min']} ans"
        if event.get("age_max"):
            age += f" jusqu'à {event['age_max']} ans"
        parts.append(f"Public : {age.strip()}")

    if event.get("url"):
        parts.append(f"Lien : {event['url']}")

    return "\n".join(parts)


def build_chunk_header(event: dict) -> str:
    """
    Short header repeated at the start of secondary chunks.
    Ensures each chunk retains the event identity even after splitting.
    """
    header = f"Événement : {event['title']}"
    if event.get("location_city"):
        header += f" | {event['location_city']}"
    if event.get("first_date_begin"):
        header += f" | {event['first_date_begin'][:10]}"
    return header


def chunk_text(
    text: str,
    header: str = "",
    max_size: int = MAX_CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks, respecting sentence boundaries.

    If the text fits in one chunk, return it as-is.
    Secondary chunks get the header prepended to preserve context.
    """
    if len(text) <= max_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + max_size

        # If not the last chunk, try to break at a sentence boundary
        if end < len(text):
            # Prefer newline, then period, then space
            for sep in ["\n", ". ", " "]:
                last_sep = text.rfind(sep, start + max_size // 2, end)
                if last_sep != -1:
                    end = last_sep + len(sep)
                    break

        chunk = text[start:end].strip()

        # Prepend header to secondary chunks
        if chunks and header:
            chunk = header + "\n" + chunk

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def build_metadata(event: dict, chunk_index: int, total_chunks: int) -> dict:
    """
    Build metadata dict for a single chunk.

    These fields will be stored as Qdrant payload and used for filtering.
    Qdrant supports native filtering on any payload field.
    """
    return {
        "uid": event.get("uid", ""),
        "title": event.get("title", ""),
        "url": event.get("url", ""),
        "location_city": event.get("location_city", ""),
        "location_department": event.get("location_department", ""),
        "location_region": event.get("location_region", ""),
        "first_date_begin": event.get("first_date_begin", ""),
        "last_date_end": event.get("last_date_end", ""),
        "daterange": event.get("daterange", ""),
        "source_agenda": event.get("source_agenda", ""),
        "keywords": event.get("keywords", ""),
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
    }


def prepare_documents(events: list[dict] | None = None) -> list[dict]:
    """
    Main preprocessing pipeline: events → text → chunks → documents.

    Returns a list of {text, metadata} dicts ready for embedding.
    """
    if events is None:
        print(f"   📂 Loading events from {CLEAN_DATA_PATH}")
        with open(CLEAN_DATA_PATH, "r", encoding="utf-8") as f:
            events = json.load(f)

    documents = []
    multi_chunk_count = 0
    total_chars = 0

    for i, event in enumerate(events):
        text = build_event_text(event)
        header = build_chunk_header(event)
        chunks = chunk_text(text, header=header)

        if len(chunks) > 1:
            multi_chunk_count += 1

        for j, chunk in enumerate(chunks):
            total_chars += len(chunk)
            documents.append({
                "text": chunk,
                "metadata": build_metadata(event, j, len(chunks)),
            })

        if (i + 1) % 1000 == 0:
            print(f"   ⏳ Processed {i + 1:,} / {len(events):,} events")

    avg_size = total_chars // len(documents) if documents else 0

    print(f"\n   📊 Preprocessing Summary:")
    print(f"      Events processed:    {len(events):,}")
    print(f"      Total chunks:        {len(documents):,}")
    print(f"      Multi-chunk events:  {multi_chunk_count:,}")
    print(f"      Avg chunk size:      {avg_size:,} chars")

    return documents


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("📝 RAG Events 2026 — Preprocessing")
    print("=" * 60)
    print()

    docs = prepare_documents()

    # Save
    with open(DOCUMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"\n   💾 Saved {len(docs):,} documents → {DOCUMENTS_PATH}")

    # Show examples
    print("\n   📄 Example documents:")
    for doc in docs[:3]:
        preview = doc["text"][:120].replace("\n", " ")
        city = doc["metadata"]["location_city"]
        region = doc["metadata"]["location_region"]
        print(f"     • [{city}, {region}] {preview}...")

    print("\n✅ Preprocessing complete. Next: Qdrant indexing")
