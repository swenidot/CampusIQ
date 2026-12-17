"""
CampusIQ Retrieval Evaluation Harness
Benchmarks hit rate, MRR, and the dense refusal gate against the eval dataset.
Saves reproducible baseline numbers to eval/results/retrieval_baseline.json.
"""

import argparse
import hashlib
import json
import logging
import os
import time
from statistics import median, quantiles
from typing import Dict, List
from rag.qa import DEFAULT_SIMILARITY_THRESHOLD
from retrieval.bm25 import B, K1, BM25Index
from retrieval.fusion import RRF_CANDIDATE_DEPTH, RRF_CONSTANT, reciprocal_rank_fusion
from retrieval.reranker import BATCH_SIZE, MODEL_NAME, MODEL_REVISION, PassageReranker
from retrieval.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("campusiq.eval_retrieval")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_QUESTIONS = os.path.join(BASE_DIR, "eval", "questions.jsonl")
DEFAULT_RESULTS_DIR = os.path.join(BASE_DIR, "eval", "results")
DEFAULT_OUT_FILE = os.path.join(DEFAULT_RESULTS_DIR, "retrieval_baseline.json")
BM25_OUT_FILE = os.path.join(DEFAULT_RESULTS_DIR, "retrieval_bm25.json")
HYBRID_OUT_FILE = os.path.join(DEFAULT_RESULTS_DIR, "retrieval_hybrid.json")
DEFAULT_OUTPUTS = {"dense": DEFAULT_OUT_FILE, "bm25": BM25_OUT_FILE, "hybrid": HYBRID_OUT_FILE}


def evaluate_retrieval(
    questions_file: str = DEFAULT_QUESTIONS,
    persist_dir: str = os.path.join(BASE_DIR, "chroma_db"),
    out_file: str | None = None,
    top_k: int = 10,
    method: str = "dense",
    rerank: bool = False,
) -> Dict:
    if method not in DEFAULT_OUTPUTS:
        raise ValueError("method must be dense, bm25, or hybrid")
    if rerank and (method == "bm25" or top_k > RRF_CANDIDATE_DEPTH):
        raise ValueError("Reranking requires dense or hybrid search with top_k at most 20")
    if out_file is None:
        out_file = DEFAULT_OUTPUTS[method]
        if rerank:
            out_file = out_file.replace(".json", "_reranked.json")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)

    if not os.path.exists(questions_file):
        raise FileNotFoundError(f"Questions file not found: {questions_file}")

    store = VectorStore(persist_dir=persist_dir)
    index_size = store.count()
    if index_size == 0:
        raise ValueError("ChromaDB is empty. Please run index_corpus.py first.")
    corpus = store.collection.get(include=["documents", "metadatas"])
    indexed_passages = sorted(zip(corpus["ids"], corpus["documents"], corpus["metadatas"]))
    corpus_hash = hashlib.sha256(json.dumps(indexed_passages, sort_keys=True).encode("utf-8")).hexdigest()
    keyword_index = BM25Index(indexed_passages) if method != "dense" else None

    questions: List[Dict] = []
    with open(questions_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))

    # Evaluate answerable questions with ground truth
    answerable_questions = [q for q in questions if q.get("answerable") is True]
    if not answerable_questions:
        raise ValueError("At least one answerable question is required to measure retrieval")
    logger.info(f"Loaded {len(questions)} total questions ({len(answerable_questions)} answerable ground-truth).")
    reranker = None
    if rerank:
        logger.info("Loading CPU reranker %s", MODEL_NAME)
        start_time = time.perf_counter()
        reranker = PassageReranker()
        model_load_ms = (time.perf_counter() - start_time) * 1000
        text_by_id = {chunk_id: text for chunk_id, text, _ in indexed_passages}

    k_values = [k for k in (1, 3, 5, 10, 20) if k <= top_k]
    doc_hits = {k: 0 for k in k_values}
    any_page_hits = {k: 0 for k in k_values}
    first_page_hits = {k: 0 for k in k_values}
    # Within 1 page window (page +- 1) hits
    page_window_hits = {k: 0 for k in k_values}

    doc_reciprocal_ranks: List[float] = []
    any_page_reciprocal_ranks: List[float] = []
    first_page_reciprocal_ranks: List[float] = []
    latencies: List[float] = []

    per_question_results: List[Dict] = []
    gate_results: List[Dict] = []

    for q in questions:
        q_id = q["id"]
        q_text = q["question"]

        start_time = time.perf_counter()
        if method == "bm25":
            retrieved = keyword_index.search(q_text, k=top_k) if q["answerable"] else []
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            dense_hits = store.search(q_text, k=top_k)
        else:
            depth = RRF_CANDIDATE_DEPTH if method == "hybrid" or rerank else top_k
            dense_hits = store.search(q_text, k=depth)
            retrieved = dense_hits
            if method == "hybrid" and q["answerable"]:
                keyword_hits = keyword_index.search(q_text, k=depth)
                retrieved = reciprocal_rank_fusion(dense_hits, keyword_hits, k=depth if rerank else top_k)
            if reranker is not None and q["answerable"]:
                candidates = retrieved
                rerank_start = time.perf_counter()
                retrieved = reranker.rank(q_text, candidates, text_by_id)[:top_k]
                rerank_ms = (time.perf_counter() - rerank_start) * 1000
            elapsed_ms = (time.perf_counter() - start_time) * 1000
        # Refusals use the original dense score even when ranking uses other scores.
        top_score = dense_hits[0].score if dense_hits else 0.0
        gate_results.append({
            "id": q_id,
            "answerable": q["answerable"],
            "dense_top_score": top_score,
            "abstained": not dense_hits or top_score < DEFAULT_SIMILARITY_THRESHOLD,
        })
        if not q["answerable"]:
            continue

        expected_doc = q["source_doc"]
        if "expected_pages" in q and q["expected_pages"]:
            expected_pages = [int(p) for p in q["expected_pages"]]
        elif "source_page" in q:
            expected_pages = [int(q["source_page"])]
        else:
            expected_pages = []

        primary_page = expected_pages[0] if expected_pages else None

        latencies.append(elapsed_ms)

        first_doc_rank = None
        first_any_page_rank = None
        first_listed_page_rank = None

        for rank, res in enumerate(retrieved, start=1):
            if res.doc_id == expected_doc and first_doc_rank is None:
                first_doc_rank = rank

            # Match exact doc and any of expected_pages
            if res.doc_id == expected_doc and res.page in expected_pages and first_any_page_rank is None:
                first_any_page_rank = rank

            # Match exact doc and primary (first-listed) expected page
            if res.doc_id == expected_doc and primary_page is not None and res.page == primary_page and first_listed_page_rank is None:
                first_listed_page_rank = rank

        # Update hit counts
        for k in k_values:
            top_k_results = retrieved[:k]
            if any(r.doc_id == expected_doc for r in top_k_results):
                doc_hits[k] += 1
            if any(r.doc_id == expected_doc and r.page in expected_pages for r in top_k_results):
                any_page_hits[k] += 1
            if any(r.doc_id == expected_doc and primary_page is not None and r.page == primary_page for r in top_k_results):
                first_page_hits[k] += 1
            if any(r.doc_id == expected_doc and any(abs(r.page - ep) <= 1 for ep in expected_pages) for r in top_k_results):
                page_window_hits[k] += 1

        doc_reciprocal_ranks.append(1.0 / first_doc_rank if first_doc_rank else 0.0)
        any_page_reciprocal_ranks.append(1.0 / first_any_page_rank if first_any_page_rank else 0.0)
        first_page_reciprocal_ranks.append(1.0 / first_listed_page_rank if first_listed_page_rank else 0.0)

        per_question_results.append({
            "id": q_id,
            "question": q_text,
            "expected_doc": expected_doc,
            "expected_pages": expected_pages,
            "primary_page": primary_page,
            "first_doc_rank": first_doc_rank,
            "first_any_page_rank": first_any_page_rank,
            "first_listed_page_rank": first_listed_page_rank,
            "top1_retrieved": f"[{retrieved[0].doc_id}, p.{retrieved[0].page}] (score={retrieved[0].score})" if retrieved else "None",
            "latency_ms": round(elapsed_ms, 2),
        })
        if reranker is not None:
            per_question_results[-1].update({
                "candidate_page_hit": any(hit.doc_id == expected_doc and hit.page in expected_pages for hit in candidates),
                "rerank_latency_ms": round(rerank_ms, 2),
            })

    n = len(answerable_questions)
    metrics = {
        "total_answerable_questions": n,
        "average_retrieval_latency_ms": round(sum(latencies) / n, 2),
        "median_retrieval_latency_ms": round(median(latencies), 2),
        "p95_retrieval_latency_ms": round(quantiles(latencies, n=20, method="inclusive")[-1] if n > 1 else latencies[0], 2),
        "doc_mrr": round(sum(doc_reciprocal_ranks) / n, 4),
        "any_page_mrr": round(sum(any_page_reciprocal_ranks) / n, 4),
        "first_listed_page_mrr": round(sum(first_page_reciprocal_ranks) / n, 4),
        "page_mrr": round(sum(any_page_reciprocal_ranks) / n, 4),
        "doc_hit_rate": {f"hit@{k}": round(doc_hits[k] / n, 4) for k in k_values},
        "any_page_hit_rate": {f"hit@{k}": round(any_page_hits[k] / n, 4) for k in k_values},
        "any_page_hit_count": {f"hit@{k}": any_page_hits[k] for k in k_values},
        "first_listed_page_hit_rate": {f"hit@{k}": round(first_page_hits[k] / n, 4) for k in k_values},
        "page_hit_rate_exact": {f"hit@{k}": round(any_page_hits[k] / n, 4) for k in k_values},
        "page_hit_rate_window1": {f"hit@{k}": round(page_window_hits[k] / n, 4) for k in k_values},
    }

    correct_abstentions = [row["id"] for row in gate_results if row["abstained"] and not row["answerable"]]
    wrong_abstentions = [row["id"] for row in gate_results if row["abstained"] and row["answerable"]]
    unanswerable_count = len(questions) - n
    report = {
        "benchmark": f"CampusIQ {method.upper()} Retrieval",
        "retrieval_method": method,
        "embedding_model": store.embedder.model_name,
        "indexed_chunks": index_size,
        "indexed_passages_sha256": corpus_hash,
        "top_k": top_k,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "questions": per_question_results,
        "dense_refusal_gate": {
            "threshold": DEFAULT_SIMILARITY_THRESHOLD,
            "unanswerable_questions": unanswerable_count,
            "correct_abstentions": len(correct_abstentions),
            "correct_abstention_ids": correct_abstentions,
            "wrong_abstentions": len(wrong_abstentions),
            "wrong_abstention_ids": wrong_abstentions,
            "questions": gate_results,
        },
    }
    if keyword_index is not None:
        report["bm25"] = {"k1": K1, "b": B, "latency_excludes_dense_gate": method == "bm25"}
    if method == "hybrid":
        report["rrf"] = {"rank_constant": RRF_CONSTANT, "candidate_depth_per_method": RRF_CANDIDATE_DEPTH}
    if reranker is not None:
        report["benchmark"] += " + Reranker"
        report["reranker"] = {
            "model": MODEL_NAME,
            "revision": MODEL_REVISION,
            "device": "cpu",
            "batch_size": BATCH_SIZE,
            "candidate_depth": RRF_CANDIDATE_DEPTH,
            "candidate_page_hits": sum(row["candidate_page_hit"] for row in per_question_results),
            "median_rerank_latency_ms": round(median(row["rerank_latency_ms"] for row in per_question_results), 2),
            "model_load_ms": round(model_load_ms, 2),
        }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print summary table
    print("\n" + "=" * 75)
    print(f"{report['benchmark']:^75}")
    print("=" * 75)
    print(f"Total Evaluated Questions : {n}")
    print(f"Avg Retrieval Latency     : {metrics['average_retrieval_latency_ms']:.2f} ms")
    print(f"Doc MRR / Any-Page MRR / First-Page MRR : {metrics['doc_mrr']:.4f} / {metrics['any_page_mrr']:.4f} / {metrics['first_listed_page_mrr']:.4f}")
    print("-" * 75)
    print(f"{'Metric':<28} | " + " | ".join(f"{f'k={k}':>8}" for k in k_values))
    print("-" * 75)
    for label, key in (
        ("Document Hit Rate", "doc_hit_rate"),
        ("Any-Page Hit Rate", "any_page_hit_rate"),
        ("First-Listed-Page Hit Rate", "first_listed_page_hit_rate"),
        ("Page (±1) Hit Rate", "page_hit_rate_window1"),
    ):
        values = " | ".join(f"{metrics[key][f'hit@{k}'] * 100:>7.1f}%" for k in k_values)
        print(f"{label:<28} | {values}")
    print(f"Dense gate refusals: {len(correct_abstentions)}/{unanswerable_count} unsupported, {len(wrong_abstentions)}/{n} answerable")
    print("-" * 75)
    print(f"Full benchmark results saved to: {out_file}")
    print("=" * 75 + "\n")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate ChromaDB Retrieval against Eval Set")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS, help="Path to questions.jsonl")
    parser.add_argument("--persist-dir", default=os.path.join(BASE_DIR, "chroma_db"), help="ChromaDB path")
    parser.add_argument("--out-file", help="Path to output the report JSON")
    parser.add_argument("--method", choices=tuple(DEFAULT_OUTPUTS), default="dense")
    parser.add_argument("--rerank", action="store_true", help="Rerank 20 candidates with a local CPU model")
    parser.add_argument("--top-k", type=int, default=10, help="Top K results to evaluate (default: 10)")
    args = parser.parse_args()

    evaluate_retrieval(
        questions_file=args.questions,
        persist_dir=args.persist_dir,
        out_file=args.out_file,
        top_k=args.top_k,
        method=args.method,
        rerank=args.rerank,
    )


if __name__ == "__main__":
    main()
