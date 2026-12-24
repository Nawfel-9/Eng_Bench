"""Grade the saved answers and rank the models.

    python evaluate_results.py                                    # everything in results/
    python evaluate_results.py results/qwen3vl8b_Q8_0_test.jsonl  # one or several files

Writes results/scores.csv, results/details.csv and results/comparison.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score.rouge_scorer import RougeScorer

from answers import answers_match, extract_final_answer, normalize_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
ROUGE = RougeScorer(["rougeL"], use_stemmer=True)
SCORES = ["accuracy", "exact", "contains", "f1", "bleu", "rouge"]


def token_f1(reply: str, truth: str) -> float:
    reply_words, truth_words = set(reply.split()), set(truth.split())
    common = len(reply_words & truth_words)
    return 2 * common / (len(reply_words) + len(truth_words)) if common else 0.0


def bleu(reply: str, truth: str) -> float:
    if not reply or not truth:
        return 0.0
    return float(sentence_bleu([truth.split()], reply.split(), smoothing_function=SmoothingFunction().method4))


def grade(reply: str, truth: str, answer_format: str) -> dict:
    """Accuracy looks at the final answer only. The other scores compare the whole reply with the truth."""
    # The reply is always read again: a saved final answer may come from an older version of the reader.
    final = extract_final_answer(reply, answer_format)
    text, truth_text = normalize_text(reply), normalize_text(truth)
    return {
        "final": final,
        "accuracy": int(answers_match(final, truth, answer_format)),
        "exact": int(text == truth_text),
        "contains": int(bool(truth_text) and truth_text in text),
        "f1": token_f1(text, truth_text),
        "bleu": bleu(text, truth_text),
        "rouge": ROUGE.score(truth_text, text)["rougeL"].fmeasure,
    }


def draw(scores: pd.DataFrame, file: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    ranked = scores[::-1]
    left.barh(ranked.index, ranked["accuracy"], color="#3b7a8c")
    left.set_xlabel("Correct final answers (%)")
    right.scatter(scores["seconds"], scores["accuracy"], s=90, color="#3b7a8c")
    for name, row in scores.iterrows():
        right.annotate(name, (row["seconds"], row["accuracy"]), xytext=(8, 4), textcoords="offset points")
    right.set_xlabel("Seconds per question")
    right.set_ylabel("Correct final answers (%)")
    figure.savefig(file, dpi=150)


def main(files: list[Path]) -> None:
    if not files:
        raise SystemExit("No answers in results/. Run run_benchmark.py first.")
    rows = []
    for file in files:
        for row in map(json.loads, file.read_text(encoding="utf-8").splitlines()):
            rows.append({"run": file.stem, **row, **grade(row["prediction"], row["answer"], row["answer_format"])})
    details = pd.DataFrame(rows)
    details["failed"] = (details["error"] != "").astype(int)

    runs = details.groupby("run")
    scores = (runs[[*SCORES, "failed"]].mean() * 100).round(2)
    scores["seconds"] = runs["latency_s"].mean().round(2)
    scores["questions"] = runs.size()
    scores = scores.sort_values(["accuracy", "f1"], ascending=False)
    kinds = details.pivot_table(index="run", columns="answer_format", values="accuracy").mul(100).round(1)

    print(scores.to_string())
    print("\nAccuracy for each kind of answer")
    print(kinds.loc[scores.index].to_string())
    scores.to_csv(RESULTS / "scores.csv")
    details.to_csv(RESULTS / "details.csv", index=False)
    draw(scores, RESULTS / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="files to grade (default: everything in results/)")
    main(parser.parse_args().files or sorted(RESULTS.glob("*.jsonl")))
