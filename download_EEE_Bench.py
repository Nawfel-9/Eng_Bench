"""Download the EEE-Bench questions and images from Hugging Face.

    python download_EEE_Bench.py

Only the "test" split is used. The dataset also has a "testmini" split, but its 572
questions are all copies of test questions: keeping both would count them twice and
put the same question in the development and test sets.
"""

import json
from pathlib import Path

from datasets import load_dataset

SPLIT = "test"
ROOT = Path("EEE_Bench")


def main() -> None:
    samples = load_dataset("afdsafas/EEE-Bench", split=SPLIT)
    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    (ROOT / "qa").mkdir(parents=True, exist_ok=True)

    questions = []
    for i, sample in enumerate(samples):
        name = f"{SPLIT}_{i}"
        if sample["image"] is not None:
            sample["image"].save(ROOT / "images" / f"{name}.png")
        questions.append({
            "id": name,
            "split": SPLIT,
            "image": f"{name}.png",
            "question": sample.get("problem", ""),
            "answer": sample.get("solution", ""),
        })

    target = ROOT / "qa" / "eee_bench_qa.json"
    target.write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"Saved {len(questions)} questions to {target}")


if __name__ == "__main__":
    main()
