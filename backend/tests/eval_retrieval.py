
import json
import sys
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.hybrid_search import hybrid_search
from backend.app.reranker import rerank_chunks


def evaluate_retrieval_pipeline(
    eval_dataset_path: str,
    top_k: int = 3,
    candidate_k: int = 12,
) -> dict:
    dataset_path = Path(eval_dataset_path)

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return {}

    with dataset_path.open("r", encoding="utf-8") as file:
        test_cases = json.load(file)

    if not test_cases:
        print("Evaluation dataset is empty.")
        return {}

    total_precision = 0.0
    total_recall = 0.0

    print(
        f"\nRunning retrieval benchmark: "
        f"{len(test_cases)} queries | top_k={top_k}\n"
    )

    for index, test in enumerate(test_cases, start=1):
        query = test["question"]

        # Support both old and new dataset formats
        if "expected_pages" in test:
            expected_pages = set(test["expected_pages"])
        else:
            expected_pages = {test["expected_page"]}

        # Stage 1: Hybrid retrieval
        candidates = hybrid_search(query, top_n=candidate_k)

        # Stage 2: Cross-encoder reranking
        top_chunks = rerank_chunks(
            query,
            candidates,
            top_k=top_k,
        )

        retrieved_pages = {
            int(chunk["page_number"])
            for chunk in top_chunks
        }

        relevant_retrieved = (
            retrieved_pages & expected_pages
        )

        # Precision@k
        precision = (
            len(relevant_retrieved) / len(top_chunks)
            if top_chunks else 0.0
        )

        # Recall@k
        recall = (
            len(relevant_retrieved) / len(expected_pages)
            if expected_pages else 0.0
        )

        total_precision += precision
        total_recall += recall

        status = "PASS" if relevant_retrieved else "FAIL"

        print(f"Query {index}: {status}")
        print(f"  Question: {query}")
        print(f"  Expected pages: {sorted(expected_pages)}")
        print(f"  Retrieved pages: {sorted(retrieved_pages)}")
        print(f"  Precision@{top_k}: {precision:.2%}")
        print(f"  Recall@{top_k}:    {recall:.2%}\n")

    # Macro-average across queries
    query_count = len(test_cases)

    precision_at_k = total_precision / query_count
    recall_at_k = total_recall / query_count

    summary = {
        "queries": query_count,
        "top_k": top_k,
        "precision_at_k": round(precision_at_k * 100, 2),
        "recall_at_k": round(recall_at_k * 100, 2),
    }

    print("=" * 48)
    print(f"Precision@{top_k}: {summary['precision_at_k']}%")
    print(f"Recall@{top_k}:    {summary['recall_at_k']}%")
    print("=" * 48)

    return summary


if __name__ == "__main__":
    evaluate_retrieval_pipeline(
        str(ROOT / "backend" / "tests" / "eval_dataset.json"),
        top_k=3,
    )
