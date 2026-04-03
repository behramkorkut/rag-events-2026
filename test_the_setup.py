"""Verify the project setup is complete."""

def test_imports():
    """All core dependencies are importable."""
    from importlib.metadata import version

    packages = {
        "langchain": "langchain",
        "langgraph": "langgraph",
        "qdrant-client": "qdrant_client",
        "streamlit": "streamlit",
        "pandas": "pandas",
        "ragas": "ragas",
    }

    for pkg_name, import_name in packages.items():
        __import__(import_name)
        v = version(pkg_name)
        print(f"✅ {pkg_name} {v}")



def test_qdrant_connection():
    """Qdrant is running and reachable."""
    from qdrant_client import QdrantClient
    client = QdrantClient(host="localhost", port=6333)
    info = client.get_collections()
    print(f"✅ Qdrant connected — {len(info.collections)} collections")

def test_config():
    """Config loads without errors."""
    from src.config import (
        MISTRAL_API_KEY, ODS_BASE_URL, QDRANT_HOST,
        DATA_DIR, MAX_EVENTS, TARGET_COUNTRY
    )
    assert DATA_DIR.exists(), "data/ directory missing"
    assert TARGET_COUNTRY == "France"
    assert MAX_EVENTS == 5000
    print(f"✅ Config OK — target: {TARGET_COUNTRY}, max events: {MAX_EVENTS}")
    if MISTRAL_API_KEY:
        print(f"✅ Mistral API key found ({MISTRAL_API_KEY[:8]}...)")
    else:
        print("⚠️  Mistral API key not set")

if __name__ == "__main__":
    test_imports()
    test_qdrant_connection()
    test_config()
    print("\n🎉 All setup checks passed!")
