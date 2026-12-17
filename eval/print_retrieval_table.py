"""Print the saved five-way practice retrieval comparison."""

import json
from pathlib import Path


REPORTS = (
    ("Dense", "dense"),
    ("BM25", "bm25"),
    ("Hybrid", "hybrid"),
    ("Dense + reranker", "dense_reranked"),
    ("Hybrid + reranker", "hybrid_reranked"),
)


def main():
    results_dir = Path(__file__).resolve().parent / "results"
    print("| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@20 | Median search (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, filename in REPORTS:
        report = results_dir / f"retrieval_{filename}_practice.json"
        metrics = json.loads(report.read_text(encoding="utf-8"))["metrics"]
        total = metrics["total_answerable_questions"]
        hits = [f"{metrics['any_page_hit_count'][f'hit@{k}']}/{total}" for k in (1, 5, 10, 20)]
        row = [name, *hits, f"{metrics['any_page_mrr']:.4f}", f"{metrics['median_retrieval_latency_ms']:.2f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
