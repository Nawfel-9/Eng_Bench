"""Download the EEE-Bench questions and images, and divide them into two sets.

    python prepare_data.py

Writes EEE_Bench/images/, EEE_Bench/dev_split.csv (20%, to try prompts and settings)
and EEE_Bench/test_split.csv (80%, for the final score).

Only the "test" part of the dataset is used. Its "testmini" part has 572 questions
which are all copies of test questions: keeping both would count them twice and put
the same question in the development and test sets.
"""

from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from answers import infer_answer_format

FOLDER = Path("EEE_Bench")


def split(questions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the same share of each kind of answer. A kind with one question goes to the test set."""
    counts = questions["answer_format"].map(questions["answer_format"].value_counts())
    common, rare = questions[counts > 1], questions[counts == 1]
    dev, test = train_test_split(common, test_size=0.8, random_state=42, stratify=common["answer_format"])
    return dev, pd.concat([test, rare])


def main() -> None:
    (FOLDER / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sample in enumerate(load_dataset("afdsafas/EEE-Bench", split="test")):
        if sample["image"] is None:
            continue
        image = FOLDER / "images" / f"test_{i}.png"
        sample["image"].save(image)
        rows.append({
            "image_id": f"test_{i}",
            "image_path": image.as_posix(),
            "question": sample["problem"],
            "answer": str(sample["solution"]).strip(),
            "answer_format": infer_answer_format(sample["problem"]),
        })
    dev, test = split(pd.DataFrame(rows))
    dev.to_csv(FOLDER / "dev_split.csv", index=False)
    test.to_csv(FOLDER / "test_split.csv", index=False)
    print(f"{len(dev)} development questions, {len(test)} test questions")
    print(pd.DataFrame({"dev": dev["answer_format"].value_counts(), "test": test["answer_format"].value_counts()})
          .fillna(0).astype(int))


if __name__ == "__main__":
    main()
