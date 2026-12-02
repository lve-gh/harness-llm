import argparse
import json
import random
from pathlib import Path

import httpx

from evalh.extract import normalize
from evalh.io import json_text, write_atomic
from evalh.judge import Annotation

URL = (
    "https://raw.githubusercontent.com/google-research-datasets/answer-equivalence-dataset/"
    "5032298f3fe69bebab4a013de5606231a948cebc/v1/ae_test.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 50 human-rated answer-equivalence rows")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    response = httpx.get(URL, timeout=90)
    response.raise_for_status()
    records = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    random.Random(42).shuffle(records)
    used_questions = set()
    selected = []
    counts = {False: 0, True: 0}
    for row in records:
        correct = row["label"] == "equivalent"
        question_id = row["qid"]
        if (
            counts[correct] >= 25
            or question_id in used_questions
            or not row["candidate"].strip()
            or normalize(row["candidate"]) == normalize(row["reference"])
        ):
            continue
        selected.append(
            Annotation(
                id=question_id,
                question=row["question"],
                context=row["context"],
                reference=row["reference"],
                response=row["candidate"],
                human_correct=correct,
            )
        )
        used_questions.add(question_id)
        counts[correct] += 1
        if len(selected) == 50:
            break
    if len(selected) != 50:
        raise ValueError(f"expected 25 examples per label, got {counts}")
    write_atomic(args.output, (json_text(row.model_dump()) + "\n" for row in selected))


if __name__ == "__main__":
    main()
