"""Run the question set and record retrieval checks plus answers for human review."""
import csv
import json
from pathlib import Path

from src.config import EVALUATION_DIR
from src.generate import answer_question


def run() -> Path:
    questions_path = EVALUATION_DIR / "questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    output = EVALUATION_DIR / "results.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "question", "answerable",
            "expected_answer", "expected_sources", "retrieved_sources",
            "expected_source_retrieved", "system_answer"])
        writer.writeheader()
        for item in questions:
            result = answer_question(item["question"])
            retrieved = sorted({s["metadata"]["source"] for s in result["sources"]})
            expected = item["expected_sources"]
            writer.writerow({"id": item["id"], "question": item["question"],
                "answerable": bool(expected),
                "expected_answer": item["expected_answer"], "expected_sources": "; ".join(expected),
                "retrieved_sources": "; ".join(retrieved),
                "expected_source_retrieved": bool(set(expected) & set(retrieved)),
                "system_answer": result["answer"]})
    print(f"Wrote human-review results to {output}")
    return output


if __name__ == "__main__":
    run()
