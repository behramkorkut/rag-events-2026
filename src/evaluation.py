"""
Phase 5 — RAG Evaluation with RAGAS.

RAGAS (Retrieval Augmented Generation Assessment) provides four core metrics:

1. Faithfulness: Does the answer only contain info from the context?
   (Anti-hallucination metric — the most important for RAG)

2. Answer Relevancy: Is the answer relevant to the question?

3. Context Precision: Are the retrieved docs relevant? (top-ranked = better)

4. Context Recall: Did we retrieve all the information needed?

Reference: https://docs.ragas.io/
"""

import json
import time
from datetime import datetime

from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_CHAT_MODEL,
    MISTRAL_EMBED_MODEL,
    DATA_DIR,
)
from src.graph import build_graph, ask


# ──────────────────────────────────────────────
# 1. Annotated test dataset (30 questions)
# ──────────────────────────────────────────────

TEST_DATASET = [
    # --- Straightforward retrieval (FR) ---
    {
        "question": "Quels concerts de jazz sont prévus à Bordeaux ?",
        "ground_truth": "Des concerts de jazz au Thélonious Café Live Club à Bordeaux",
        "category": "music_specific_city",
    },
    {
        "question": "Y a-t-il des expositions pour enfants en Bretagne ?",
        "ground_truth": "Expositions et activités pour enfants dans des villes bretonnes",
        "category": "kids_region",
    },
    {
        "question": "Quels festivals de musique ont lieu en Occitanie cet été ?",
        "ground_truth": "Festivals et événements musicaux en Occitanie",
        "category": "festival_region",
    },
    {
        "question": "Je cherche des ateliers créatifs à Paris",
        "ground_truth": "Ateliers créatifs et artistiques à Paris",
        "category": "workshop_city",
    },
    {
        "question": "Quels spectacles de théâtre peut-on voir à Lyon ?",
        "ground_truth": "Spectacles et pièces de théâtre à Lyon",
        "category": "theater_city",
    },

    # --- Geographic filtering ---
    {
        "question": "Que faire à Nantes ce mois-ci ?",
        "ground_truth": "Événements culturels divers à Nantes",
        "category": "general_city",
    },
    {
        "question": "Événements culturels en Normandie",
        "ground_truth": "Événements culturels dans la région Normandie",
        "category": "general_region",
    },
    {
        "question": "Y a-t-il des concerts à Toulouse ?",
        "ground_truth": "Concerts et événements musicaux à Toulouse",
        "category": "music_city",
    },
    {
        "question": "Activités familiales en Pays de la Loire",
        "ground_truth": "Activités pour familles dans la région Pays de la Loire",
        "category": "family_region",
    },
    {
        "question": "Spectacles à Marseille ou Aix-en-Provence",
        "ground_truth": "Spectacles en Provence-Alpes-Côte d'Azur",
        "category": "theater_multi_city",
    },

    # --- Multilingual (EN) ---
    {
        "question": "What cultural events are happening in Paris?",
        "ground_truth": "Cultural events in Paris, Île-de-France",
        "category": "en_general",
    },
    {
        "question": "Are there any free outdoor festivals in France?",
        "ground_truth": "Free outdoor events and festivals across France",
        "category": "en_free_outdoor",
    },
    {
        "question": "Family-friendly museums in Île-de-France",
        "ground_truth": "Museum visits and family activities in Île-de-France",
        "category": "en_family_museum",
    },

    # --- Temporal queries ---
    {
        "question": "Quels événements ont lieu en mai 2025 ?",
        "ground_truth": "Événements programmés en mai 2025",
        "category": "temporal_month",
    },
    {
        "question": "Y a-t-il des événements ce week-end à Lille ?",
        "ground_truth": "Événements du week-end à Lille",
        "category": "temporal_weekend",
    },

    # --- Specific types ---
    {
        "question": "Visites guidées de musées à Paris",
        "ground_truth": "Visites guidées dans les musées parisiens",
        "category": "guided_visits",
    },
    {
        "question": "Où voir de la danse contemporaine en Île-de-France ?",
        "ground_truth": "Spectacles de danse contemporaine en Île-de-France",
        "category": "dance",
    },
    {
        "question": "Ateliers de cuisine pour enfants",
        "ground_truth": "Ateliers culinaires pour le jeune public",
        "category": "cooking_kids",
    },
    {
        "question": "Concerts de musique classique dans le Grand Est",
        "ground_truth": "Concerts classiques dans la région Grand Est",
        "category": "classical_region",
    },
    {
        "question": "Marchés de Noël en Alsace",
        "ground_truth": "Marchés de Noël dans les villes alsaciennes du Grand Est",
        "category": "christmas_market",
    },

    # --- Edge cases ---
    {
        "question": "Événements de surf à Biarritz",
        "ground_truth": "Événements sportifs ou liés au surf à Biarritz",
        "category": "niche_sport",
    },
    {
        "question": "Y a-t-il des événements en Corse ?",
        "ground_truth": "Événements culturels en Corse",
        "category": "small_region",
    },
    {
        "question": "Opéra à Paris ou Versailles",
        "ground_truth": "Représentations d'opéra à Paris ou Versailles",
        "category": "opera",
    },
    {
        "question": "Je cherche des événements gratuits",
        "ground_truth": "Événements gratuits dans toute la France",
        "category": "free_events",
    },
    {
        "question": "Événements pour seniors",
        "ground_truth": "Événements adaptés aux personnes âgées",
        "category": "seniors",
    },

    # --- Complex / multi-criteria ---
    {
        "question": "Concert gratuit en plein air à Toulouse cet été",
        "ground_truth": "Concerts gratuits en plein air à Toulouse",
        "category": "multi_criteria",
    },
    {
        "question": "Que recommandes-tu pour un week-end culturel à Strasbourg ?",
        "ground_truth": "Événements culturels variés à Strasbourg",
        "category": "recommendation",
    },
    {
        "question": "Quels événements sont accessibles aux personnes handicapées ?",
        "ground_truth": "Événements avec accessibilité PMR",
        "category": "accessibility",
    },
    {
        "question": "Spectacle de magie ou cirque pour enfants en Île-de-France",
        "ground_truth": "Spectacles de magie ou cirque pour jeune public en Île-de-France",
        "category": "magic_circus",
    },
    {
        "question": "Where can I see street art exhibitions in France?",
        "ground_truth": "Street art exhibitions and urban art events in France",
        "category": "en_street_art",
    },
]


# ──────────────────────────────────────────────
# 2. Run evaluation pipeline
# ──────────────────────────────────────────────

def run_evaluation(
    max_questions: int = None,
    pause_between: float = 8,
) -> dict:
    """
    Run the full RAG pipeline on each test question, collect results
    for RAGAS evaluation.

    Returns a dict with questions, answers, contexts, and ground truths.
    """
    app = build_graph()

    questions = []
    answers = []
    contexts = []
    ground_truths = []
    categories = []
    metadata_list = []

    dataset = TEST_DATASET[:max_questions] if max_questions else TEST_DATASET

    print(f"   📝 Evaluating {len(dataset)} questions...")
    print()

    for i, item in enumerate(dataset):
        q = item["question"]
        gt = item["ground_truth"]
        cat = item["category"]

        print(f"   [{i+1}/{len(dataset)}] {q}")

        try:
            result = ask(q, app)

            # Extract context from retrieved documents
            docs = result.get("documents", [])
            context_texts = [d["text"] for d in docs]

            questions.append(q)
            answers.append(result.get("generation", ""))
            contexts.append(context_texts)
            ground_truths.append(gt)
            categories.append(cat)

            metadata_list.append({
                "rewritten_query": result.get("rewritten_query", ""),
                "detected_region": result.get("detected_region", ""),
                "detected_city": result.get("detected_city", ""),
                "retry_count": result.get("retry_count", 0),
                "num_docs": len(docs),
                "top_score": docs[0]["score"] if docs else 0,
            })

            print(f"       ✅ Answer length: {len(result.get('generation', ''))} chars")
            print(f"       📊 Docs: {len(docs)}, Top score: {docs[0]['score']:.3f}" if docs else "       📊 No docs")

        except Exception as e:
            print(f"       ❌ Error: {e}")
            questions.append(q)
            answers.append(f"Error: {e}")
            contexts.append([])
            ground_truths.append(gt)
            categories.append(cat)
            metadata_list.append({})

        # Rate limit pause
        if i < len(dataset) - 1:
            print(f"       ⏳ Waiting {pause_between}s...")
            time.sleep(pause_between)

    return {
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
        "categories": categories,
        "metadata": metadata_list,
    }


# ──────────────────────────────────────────────
# 3. Compute RAGAS metrics
# ──────────────────────────────────────────────

def compute_ragas_metrics(eval_results: dict) -> dict:
    """
    Compute RAGAS metrics using the evaluation results.

    Metrics:
    - Faithfulness: answer grounded in context (0-1)
    - Answer Relevancy: answer addresses the question (0-1)
    - Context Precision: retrieved docs are relevant (0-1)
    - Context Recall: context contains ground truth info (0-1)
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
        from datasets import Dataset

        # Wrap Mistral for RAGAS
        llm = LangchainLLMWrapper(
            ChatMistralAI(
                model=MISTRAL_CHAT_MODEL,
                api_key=MISTRAL_API_KEY,
                temperature=0.1,
            )
        )
        embeddings = LangchainEmbeddingsWrapper(
            MistralAIEmbeddings(
                model=MISTRAL_EMBED_MODEL,
                api_key=MISTRAL_API_KEY,
            )
        )

        # Build HuggingFace Dataset
        data = {
            "question": eval_results["questions"],
            "answer": eval_results["answers"],
            "contexts": eval_results["contexts"],
            "ground_truth": eval_results["ground_truths"],
        }
        dataset = Dataset.from_dict(data)

        # Run RAGAS evaluation
        print("\n   🧮 Computing RAGAS metrics (this may take a while)...")
        results = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
            llm=llm,
            embeddings=embeddings,
        )

        return dict(results)

    except ImportError as e:
        print(f"\n   ⚠️  RAGAS dependencies missing: {e}")
        print("   Install with: uv add datasets ragas")
        return {}
    except Exception as e:
        print(f"\n   ⚠️  RAGAS evaluation error: {e}")
        print("   Falling back to basic metrics only.")
        return {}


# ──────────────────────────────────────────────
# 4. Basic metrics (always computed)
# ──────────────────────────────────────────────

def compute_basic_metrics(eval_results: dict) -> dict:
    """
    Compute simple metrics that don't require RAGAS.
    These serve as a fallback and complement RAGAS scores.
    """
    answers = eval_results["answers"]
    contexts = eval_results["contexts"]
    metadata = eval_results["metadata"]

    n = len(answers)
    if n == 0:
        return {}

    # Response stats
    avg_length = sum(len(a) for a in answers) / n
    error_count = sum(1 for a in answers if a.startswith("Error:"))
    empty_count = sum(1 for a in answers if len(a) < 20)

    # Retrieval stats
    avg_docs = sum(m.get("num_docs", 0) for m in metadata) / n
    avg_top_score = sum(m.get("top_score", 0) for m in metadata) / n
    retry_count = sum(1 for m in metadata if m.get("retry_count", 0) > 0)

    return {
        "total_questions": n,
        "avg_response_length": round(avg_length),
        "error_rate": round(error_count / n, 3),
        "empty_rate": round(empty_count / n, 3),
        "avg_docs_retrieved": round(avg_docs, 1),
        "avg_top_similarity": round(avg_top_score, 3),
        "query_rewrite_rate": round(retry_count / n, 3),
    }


# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("📊 RAG Events 2026 — Evaluation")
    print("=" * 60)
    print()

    # Run pipeline on all test questions
    eval_results = run_evaluation()

    # Basic metrics (always works)
    print("\n" + "=" * 60)
    print("📈 Basic Metrics")
    print("=" * 60)
    basic = compute_basic_metrics(eval_results)
    for key, val in basic.items():
        print(f"   {key}: {val}")

    # RAGAS metrics (may fail if deps missing)
    print("\n" + "=" * 60)
    print("🧮 RAGAS Metrics")
    print("=" * 60)
    ragas_scores = compute_ragas_metrics(eval_results)
    if ragas_scores:
        for key, val in ragas_scores.items():
            if isinstance(val, float):
                print(f"   {key}: {val:.4f}")
    else:
        print("   (RAGAS metrics unavailable — see basic metrics above)")

    # Save everything
    output = {
        "timestamp": datetime.now().isoformat(),
        "basic_metrics": basic,
        "ragas_metrics": {k: v for k, v in ragas_scores.items() if isinstance(v, float)} if ragas_scores else {},
        "details": [
            {
                "question": eval_results["questions"][i],
                "category": eval_results["categories"][i],
                "answer": eval_results["answers"][i],
                "ground_truth": eval_results["ground_truths"][i],
                "num_docs": eval_results["metadata"][i].get("num_docs", 0),
                "top_score": eval_results["metadata"][i].get("top_score", 0),
                "retry_count": eval_results["metadata"][i].get("retry_count", 0),
            }
            for i in range(len(eval_results["questions"]))
        ],
    }

    output_path = DATA_DIR / "evaluation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n   💾 Results saved → {output_path}")
    print("\n✅ Evaluation complete.")
