"""
Phase 2 — Collect cultural events from OpenDataSoft (France-wide).

Data source: OpenAgenda public events aggregated by OpenDataSoft.
API: https://public.opendatasoft.com/api/explore/v2.1
Dataset: evenements-publics-openagenda

No API key required. Pagination via offset/limit (max 100 per call).
"""

import json
import time
import re
import requests
from datetime import datetime

from src.config import (
    ODS_BASE_URL,
    ODS_DATASET,
    TARGET_COUNTRY,
    DATE_MIN,
    DATE_MAX,
    MAX_EVENTS,
    RAW_DATA_PATH,
    CLEAN_DATA_PATH,
)


# ──────────────────────────────────────────────
# 1. Fetch events from OpenDataSoft API
# ──────────────────────────────────────────────

def fetch_events(
    max_events: int = MAX_EVENTS,
    country: str = TARGET_COUNTRY,
    date_min: str = DATE_MIN,
    date_max: str = DATE_MAX,
) -> list[dict]:
    """
    Fetch events from the OpenDataSoft API with pagination.
    
    The API supports SQL-like WHERE clauses and returns max 100 rows per call.
    We paginate using offset until we reach max_events or exhaust results.
    """
    url = f"{ODS_BASE_URL}/catalog/datasets/{ODS_DATASET}/records"

    # SQL-like filter: country-level, date range, non-null French title/description
    where_clause = (
        f'location_countrycode="FR" '
        f'AND firstdate_begin>="{date_min}" '
        f'AND firstdate_begin<="{date_max}" '
        f'AND title_fr IS NOT NULL '
        f'AND description_fr IS NOT NULL'
    )

    all_records = []
    offset = 0
    limit = 100  # API max per request
    total_available = None

    print(f"🔍 Fetching events for {country}")
    print(f"   Date range: {date_min[:10]} → {date_max[:10]}")
    print(f"   Max events: {max_events}")
    print()

    while offset < max_events:
        params = {
            "where": where_clause,
            "limit": min(limit, max_events - offset),
            "offset": offset,
            "select": (
                "uid, title_fr, description_fr, longdescription_fr, "
                "keywords_fr, firstdate_begin, lastdate_end, "
                "location_name, location_address, location_city, "
                "location_department, location_region, location_countrycode, "
                "location_coordinates, image, canonicalurl, "
                "daterange_fr, conditions_fr, age_min, age_max, "
                "originagenda_title"
            ),
        }

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            print(f"   ⚠️  API error at offset {offset}: {e}")
            time.sleep(2)
            continue

        if total_available is None:
            total_available = data.get("total_count", 0)
            print(f"   📊 Total available: {total_available:,} events")

        results = data.get("results", [])
        if not results:
            print(f"   ✅ No more results at offset {offset}")
            break

        all_records.extend(results)
        offset += len(results)

        if offset % 500 == 0 or offset >= max_events:
            print(f"   📥 Fetched {offset:,} / {min(max_events, total_available):,}")

        # Respect API rate limits
        time.sleep(0.3)

    print(f"\n   ✅ Total fetched: {len(all_records):,} events")
    return all_records


# ──────────────────────────────────────────────
# 2. Clean and structure events
# ──────────────────────────────────────────────

def clean_html(text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_event(record: dict) -> dict:
    """
    Extract and clean a single event record into a structured dict.
    
    This is the canonical event format used throughout the pipeline.
    """
    coords = record.get("location_coordinates") or {}

    return {
        "uid": record.get("uid", ""),
        "title": clean_html(record.get("title_fr", "")),
        "description": clean_html(record.get("description_fr", "")),
        "long_description": clean_html(record.get("longdescription_fr", ""))[:800],
        "keywords": record.get("keywords_fr", ""),
        "first_date_begin": record.get("firstdate_begin", ""),
        "last_date_end": record.get("lastdate_end", ""),
        "daterange": record.get("daterange_fr", ""),
        "location_name": record.get("location_name", ""),
        "location_address": record.get("location_address", ""),
        "location_city": record.get("location_city", ""),
        "location_department": record.get("location_department", ""),
        "location_region": record.get("location_region", ""),
        "location_lat": coords.get("lat"),
        "location_lon": coords.get("lon"),
        "image_url": record.get("image"),
        "url": record.get("canonicalurl", ""),
        "conditions": record.get("conditions_fr", ""),
        "age_min": record.get("age_min"),
        "age_max": record.get("age_max"),
        "source_agenda": record.get("originagenda_title", ""),
    }


def clean_events(raw_records: list[dict]) -> list[dict]:
    """
    Clean, deduplicate, and validate event records.
    
    Removes events missing title or description, and deduplicates by UID.
    """
    seen_uids = set()
    cleaned = []

    for record in raw_records:
        event = extract_event(record)

        # Skip if missing essential fields
        if not event["title"] or not event["description"]:
            continue

        # Skip duplicates
        if event["uid"] in seen_uids:
            continue
        seen_uids.add(event["uid"])

        cleaned.append(event)

    return cleaned


# ──────────────────────────────────────────────
# 3. I/O helpers
# ──────────────────────────────────────────────

def save_json(data: list[dict], path) -> None:
    """Write list of dicts to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"   💾 Saved {len(data):,} records → {path}")


def load_json(path) -> list[dict]:
    """Load list of dicts from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# 4. Main pipeline
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("📅 RAG Events 2026 — Data Collection (France-wide)")
    print("=" * 60)
    print()

    # Collect
    raw_records = fetch_events()

    # Save raw
    save_json(raw_records, RAW_DATA_PATH)

    # Clean
    events = clean_events(raw_records)

    # Save clean
    save_json(events, CLEAN_DATA_PATH)

    # Summary
    print()
    print("=" * 60)
    print("📊 Collection Summary")
    print("=" * 60)

    cities = set(e["location_city"] for e in events if e["location_city"])
    regions = set(e["location_region"] for e in events if e["location_region"])
    departments = set(e["location_department"] for e in events if e["location_department"])
    agendas = set(e["source_agenda"] for e in events if e["source_agenda"])

    print(f"   Events (cleaned):  {len(events):,}")
    print(f"   Cities:            {len(cities):,}")
    print(f"   Departments:       {len(departments):,}")
    print(f"   Regions:           {len(regions):,}")
    print(f"   Source agendas:    {len(agendas):,}")
    print()

    # Top 10 regions by event count
    from collections import Counter
    region_counts = Counter(e["location_region"] for e in events if e["location_region"])
    print("   Top 10 regions:")
    for region, count in region_counts.most_common(10):
        print(f"     • {region}: {count:,}")

    print()
    print("   Sample events:")
    for e in events[:5]:
        print(f"     🎭 {e['title'][:60]} | {e['location_city']} | {e['first_date_begin'][:10]}")

    print()
    print("✅ Data collection complete. Next: preprocessing + Qdrant indexing")
