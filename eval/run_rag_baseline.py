"""
CampusIQ Baseline RAG Evaluation Runner
Runs the selected evaluation questions through the RAG pipeline.
Saves raw outputs to eval/results/rag_baseline_raw.jsonl.
Ensures single consistent model (gemini-3.5-flash-lite),
stores exact model in every row, parsed citations, and full retrieved chunks.
"""

import json
import logging
import os
import time
from typing import Dict, List
from rag.qa import RAGPipeline, DEFAULT_SIMILARITY_THRESHOLD
from rag.generator import GeminiGenerator
from eval.dataset import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("campusiq.rag.runner")

TARGET_MODEL = "gemini-3.5-flash-lite"


def run_benchmark(questions_file=None):
    questions, results_dir = load_dataset(questions_file)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / "rag_baseline_raw.jsonl"
    logger.info(f"Loaded {len(questions)} evaluation questions")

    # Explicitly use single target model
    generator = GeminiGenerator(model=TARGET_MODEL, cache_file=str(results_dir / "rag_cache.json"))
    pipeline = RAGPipeline(generator=generator, similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD, top_k=5)

    completed: Dict[str, Dict] = {}
    if os.path.exists(out_file):
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        # Only reuse if it was completed with TARGET_MODEL or threshold abstained (model None)
                        # and has the new structured fields
                        row_model = item.get("model")
                        has_retrieved = "retrieved" in item
                        is_valid_row = (row_model == TARGET_MODEL or (row_model is None and item.get("abstained"))) and has_retrieved
                        if is_valid_row:
                            completed[item["id"]] = item
            logger.info(f"Loaded {len(completed)} validated records with model={TARGET_MODEL} from {out_file}")
        except Exception as e:
            logger.warning(f"Could not read existing {out_file}: {e}")

    results: List[Dict] = []
    total_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    print("\n" + "=" * 75)
    print(f"{f'Running CampusIQ Baseline Evaluation (n={len(questions)})':^75}")
    print(f"{'Target Model: ' + TARGET_MODEL:^75}")
    print("=" * 75)

    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        q_text = q["question"]
        is_answerable = q.get("answerable", False)

        if qid in completed and completed[qid]["question"] == q_text:
            logger.info(f"[{idx}/{len(questions)}] Skipping {qid} (already completed with {TARGET_MODEL})")
            record = completed[qid]
            results.append(record)
            tokens = record.get("tokens") or record.get("token_usage", {})
            total_tokens += tokens.get("total_tokens", 0)
            total_prompt_tokens += tokens.get("input_tokens", 0)
            total_completion_tokens += tokens.get("output_tokens", 0)
            continue

        logger.info(f"[{idx}/{len(questions)}] Processing {qid} (answerable={is_answerable})...")
        res = pipeline.answer(q_text)

        tokens = res.get("tokens") or res.get("token_usage", {})
        total_tokens += tokens.get("total_tokens", 0)
        total_prompt_tokens += tokens.get("input_tokens", 0)
        total_completion_tokens += tokens.get("output_tokens", 0)

        record = {
            "id": qid,
            "question": q_text,
            "ground_truth_answerable": is_answerable,
            "expected_answer": q.get("expected_answer", ""),
            "expected_doc": q.get("source_doc"),
            "expected_pages": q.get("expected_pages", []),
            "generated_answer": res["answer"],
            "abstained": res["abstained"],
            "abstention_stage": res.get("abstention_stage"),
            "abstention_reason": res.get("abstention_reason"),
            "model": res.get("model"),
            "citations": res.get("citations", []),
            "retrieved": res.get("retrieved", []),
            "top_score": res.get("top_score"),
            "tokens": tokens,
            "token_usage": tokens,
            "latency_ms": res.get("latency_ms"),
            "cached": res.get("cached", False),
        }
        results.append(record)

        # Write incrementally to out_file so progress is never lost
        with open(out_file, "a", encoding="utf-8") as f_out:
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Pacing for free tier rate limits (15 RPM) if an actual LLM call was made and not cached
        if not res.get("cached") and not res.get("abstained") and res.get("generation_latency_ms", 0) > 0:
            time.sleep(5.0)

    # Overwrite complete file cleanly
    with open(out_file, "w", encoding="utf-8") as f_out:
        for r in results:
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(f"Saved all {len(results)} outputs to {out_file}")

    # Print summary
    abstained_count = sum(1 for r in results if r["abstained"])
    answered_count = len(results) - abstained_count

    print("\n" + "=" * 75)
    print(f"{'Phase 3/4 RAG Execution Summary':^75}")
    print("=" * 75)
    print(f"Total Questions Evaluated : {len(results)}")
    print(f"Generated Answers        : {answered_count}")
    print(f"Abstained Responses       : {abstained_count}")
    print(f"Total Tokens Used         : {total_tokens} (prompt: {total_prompt_tokens}, completion: {total_completion_tokens})")
    print(f"Raw Results Saved To      : {out_file}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CampusIQ baseline evaluation runner")
    parser.add_argument("--questions", help="Path to a JSONL question set")
    args = parser.parse_args()
    run_benchmark(questions_file=args.questions)
