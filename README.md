# 🎭 RAG Events 2026 — AI Cultural Events Assistant for France

A modern Retrieval-Augmented Generation (RAG) chatbot that recommends cultural
events across France. Built with a 2026 production-ready stack: **LangGraph**
(agentic orchestration), **Qdrant** (vector database), **Mistral AI**
(embeddings + LLM), and **Streamlit** (chat UI).

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1.5-green)
![Qdrant](https://img.shields.io/badge/Qdrant-1.17.1-red)
![Mistral](https://img.shields.io/badge/Mistral_AI-Small_4-orange)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Architecture

User (Streamlit UI) 
    │  
    ▼ 
    LangGraph Agent 
    │ 
    ├── [Node 1] analyze_query → Intent detection, region/city extraction 
    │ 
    ├── [Node 2] retrieve → Qdrant hybrid search (semantic + metadata) 
    │ 
    ├── [Node 3] grade_documents → LLM relevance check 
    │ 
    ↓ 
    (not relevant) 
    │ rewrite_query → retrieve → Self-correction loop 
    │ 
    ├── [Node 4] generate → Mistral Small (multilingual FR/EN) 
    │ 
    ▼ 
    Structured response + sources


## Key Features

- **Agentic RAG**: Self-correcting pipeline with query rewriting when
  retrieved documents are not relevant (LangGraph state machine)
- **Hybrid Search**: Semantic similarity + metadata filtering (region, city)
  in a single Qdrant query
- **Multilingual**: Ask in French or English, get answers in the same language
- **Zero Hallucination**: Strict grounding — the LLM only uses retrieved context
- **Temporal Awareness**: Current date injected in system prompt; past events flagged
- **Production-Ready**: Dockerized (multi-stage build), Docker Compose orchestration

## Tech Stack
| Component       | Technology                     | Purpose                              |
|-----------------|--------------------------------|--------------------------------------|
| Package Manager | uv 0.10.10 (Astral, Rust)     | Fast dependency management           |
| Python          | 3.12                           | Runtime                              |
| Orchestration   | LangGraph 1.1.5               | Agentic state graph                  |
| Vector DB       | Qdrant 1.17.1                  | Vector storage + metadata filtering  |
| Embeddings      | Mistral Embed (1024-dim)       | Text vectorization                   |
| LLM             | Mistral Small 4 (multilingual) | Query analysis + generation          |
| Evaluation      | RAGAS 0.4.3 + custom metrics   | Faithfulness, relevancy, precision   |
| UI              | Streamlit 1.56.0               | Chat interface                       |
| Containers      | Docker + Docker Compose        | Deployment                           |
| Data Source     | OpenDataSoft / OpenAgenda      | 5,000 events across France           |

## Data Pipeline

OpenDataSoft API (no key required) 
            │ 
            ▼ 
src/data_collection.py 5,000 events (33 regions, 1,945 cities, 122 departments) 
            │ 
            ▼ 
src/preprocessing.py 5,180 text chunks (avg 915 chars, 150 char overlap) 
            │ 
            ▼ 
src/vectorstore.py 5,180 vectors in Qdrant (1024-dim, Cosine distance)  
            │ 
            ▼ 
src/graph.py LangGraph agentic RAG pipeline 
            │ 
            ▼ 
app/streamlit_app.py Interactive chat UI with source attribution


## Quick Start

### Prerequisites
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- [Docker](https://www.docker.com/) + Docker Compose
- [Mistral AI API key](https://console.mistral.ai/) (free tier works)

### Option 1: Docker Compose (recommended)

```bash
# Clone and configure
git clone https://github.com/YOUR_USERNAME/rag-events-2026.git
cd rag-events-2026
cp .env.example .env
# Edit .env and add your MISTRAL_API_KEY

# Start services
docker compose up --build -d

# Wait for healthy status
docker compose ps

# Populate vector database (one-time, ~15 min with free tier)
docker compose exec app python scripts/init_qdrant.py

# Open http://localhost:8501
```
### Option 2: Local Development
```bash
# Install dependencies
curl -LsSf https://astral.sh/uv/install.sh | sh
cd rag-events-2026
uv sync

# Start Qdrant
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:latest

# Configure
cp .env.example .env
# Edit .env and add your MISTRAL_API_KEY

# Run pipeline
uv run python -m src.data_collection    # ~2 min
uv run python -m src.preprocessing      # ~2 sec
uv run python -m src.vectorstore        # ~15 min (free tier)

# Launch chatbot (terminal)
uv run python -m src.graph

# Or launch Streamlit UI
PYTHONPATH=. uv run streamlit run app/streamlit_app.py
```

## Evaluation Results (30 annotated questions)
```
Metric 	                    Value
Total questions 	        30
Error rate 	                0.0%
Empty response rate 	    0.0%
Avg response length 	    1,549 chars
Avg docs retrieved 	        7.8 / 8
Avg top similarity 	        0.771
Query rewrite rate 	        46.7%
```

Categories tested: music, theater, dance, workshops, festivals, family events, free events, accessibility, multilingual (EN), temporal queries, niche topics, multi-criteria, recommendations.

## Project Structure
```bash
rag-events-2026/
├── src/
│   ├── config.py              # Configuration and environment
│   ├── data_collection.py     # OpenDataSoft API client
│   ├── preprocessing.py       # Text chunking with overlap
│   ├── vectorstore.py         # Qdrant indexing + search
│   ├── graph.py               # LangGraph agentic RAG pipeline
│   └── evaluation.py          # RAGAS + custom evaluation
├── app/
│   └── streamlit_app.py       # Streamlit chat interface
├── scripts/
│   └── init_qdrant.py         # One-time Qdrant population
├── tests/
│   └── test_data.py           # Data validation tests
├── data/                      # Generated data (gitignored)
├── docs/                      # Technical report, slides
├── Dockerfile                 # Multi-stage build with uv
├── docker-compose.yml         # App + Qdrant orchestration
├── pyproject.toml             # Dependencies (uv)
├── uv.lock                    # Lockfile
├── .env.example               # Environment template
└── README.md
```

## Improvements & Roadmap

    Conversational memory (LangGraph state persistence)
    Gemini Embedding 2 comparison (multimodal, 3072-dim)
    RAGAS full evaluation (requires paid API tier)
    Real-time data refresh (CRON + OpenAgenda API v2)
    AWS EC2 deployment (Free Tier t2.micro)
    Re-ranker (cross-encoder or Cohere Rerank)
    TurboQuant embedding compression for scale

## License

MIT


