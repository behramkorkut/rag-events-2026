"""
One-time script to populate Qdrant from documents.json.
Run after docker-compose up when Qdrant is empty.
"""
import json
import sys
import os

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vectorstore import index_documents
from src.config import DOCUMENTS_PATH

if __name__ == "__main__":
    print("Loading documents...")
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)
    print(f"Loaded {len(documents)} documents. Starting indexing...")
    index_documents(documents)
    print("Done!")
