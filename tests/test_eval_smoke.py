"""Exercise both benchmark runners and the scorer without Gemini calls."""

import json
from unittest.mock import Mock

from eval import dataset, run_multi_agent, run_rag_baseline, score_rag


def test_eval_smoke(tmp_path, monkeypatch):
    practice, _ = dataset.load_dataset()
    answerable = next(q for q in practice if q["id"] == "q03")
    unsupported = next(q for q in practice if not q["answerable"])
    questions = tmp_path / "practice_subset.jsonl"
    questions.write_text(
        "".join(json.dumps(q) + "\n" for q in (answerable, unsupported)),
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset, "RESULTS_DIR", tmp_path)

    def fixed_answer(question, **kwargs):
        if question == unsupported["question"]:
            return {
                "answer": "I could not find this in the documents.",
                "abstained": True,
                "latency_ms": 1.0,
            }
        assert question == answerable["question"]
        return {
            "answer": answerable["expected_answer"],
            "abstained": False,
            "model": run_rag_baseline.TARGET_MODEL,
            "latency_ms": 1.0,
            "citations": [{
                "chunk_id": "rules_ug_2019_p34_c0",
                "doc_title": "Academic Regulations and Degree Requirements",
                "page": 34,
            }],
        }

    pipeline = Mock(answer=fixed_answer)
    for runner, pipeline_class in (
        (run_rag_baseline, "RAGPipeline"),
        (run_multi_agent, "MultiAgentPipeline"),
    ):
        monkeypatch.setattr(runner, pipeline_class, Mock(return_value=pipeline))
        monkeypatch.setattr(runner, "GeminiGenerator", Mock())

    judge = Mock()
    judge.generate.return_value = {"text": '{"verdict": "CORRECT", "reason": "Fixture reply"}'}
    monkeypatch.setattr(score_rag, "GeminiGenerator", Mock(return_value=judge))
    monkeypatch.setattr(score_rag, "time", Mock())

    run_rag_baseline.run_benchmark(questions_file=questions)
    run_multi_agent.run_benchmark(tag="ci", questions_file=questions)
    for tag in (None, "ci"):
        report = score_rag.evaluate(tag=tag, questions_file=questions)
        summary = report["summary"]
        assert summary["total_questions"] == 2
        assert summary["citation_metrics"]["citation_accuracy_hits"] == 1
        assert summary["unanswerable_questions"]["correct_abstentions"] == 1
        assert summary["correctness_judge_verdicts"]["CORRECT"] == 2
        assert [row["id"] for row in report["results"]] == [answerable["id"], unsupported["id"]]

    assert judge.generate.call_count == 2
