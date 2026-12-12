"""Load a question set and locate its evaluation artifacts."""

import hashlib
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


def load_dataset(questions_file=None):
    path = Path(questions_file or DEFAULT_QUESTIONS).resolve()
    contents = path.read_bytes()
    questions = [json.loads(line) for line in contents.decode("utf-8").splitlines() if line.strip()]
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError(f"{path} must contain at least one question and unique IDs")
    results_dir = RESULTS_DIR
    if path != DEFAULT_QUESTIONS:
        digest = hashlib.sha256(contents).hexdigest()[:12]
        results_dir = RESULTS_DIR / f"{path.stem}-{digest}"
    return questions, results_dir
