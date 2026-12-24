"""Score example answers with the benchmark's own functions.

    python docs/evaluation/evaluate.py

Needs no model and no dataset. Writes docs/src/data/results.json, used by the figures.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluate_results import compute_bleu, compute_rouge_l, contains_match, exact_match, final_answer_match, token_f1
from scripts.benchmark_utils import build_prompt, extract_final_answer, infer_answer_format

QUESTION = (
    "In the circuit shown, a 12 V source feeds R1 = 4 ohm and R2 = 8 ohm in series. What is the current in A? "
    "Hint: Please answer the question requiring a floating-point number with two decimal places."
)
TRUTH = "1.00"
REPLIES = {
    "explained": "The resistors are in series, so the total is 12 ohm. I = 12 / 12 = 1 A.\n1.00",
    "short": "1.00",
    "other format": "The total resistance is 12 ohm.\nThe answer is 1 A",
    "wrong": "Only R2 limits the current. I = 12 / 8 = 1.5 A.\n1.50",
    "wrong but mentions it": "The current is not 1.00 A, because R1 is shorted. I = 12 / 4 = 3 A.\n3.00",
}
PARSER = [
    ("multiple_choice", "The gain is negative.\nB", "B"),
    ("multiple_choice", "A resistor divider halves it, so the answer is (C).", "C"),
    ("multiple_choice", r"\boxed{D}", "D"),
    ("float_2dp", "I = 4.7 x 10^-3 A\n0.0047", "0.00"),
    ("float_2dp", "The power is 1,250.5 W", "1250.50"),
    ("float_3dp", "tau = 2.2e-2 s", "0.022"),
    ("integer", "It needs 3.0 flip-flops", "3"),
    ("integer", "About 3.7", "4"),
    ("array", "The outputs are (0, 1, 1, 0)", "(0,1,1,0)"),
]


def main():
    kind = infer_answer_format(QUESTION)
    results = {"format": kind, "prompt": build_prompt(QUESTION, kind), "scores": {}, "parser": []}
    print("format:", kind, "\n", results["prompt"], "\n", sep="")
    for name, reply in REPLIES.items():
        final = extract_final_answer(reply, kind)
        row = {
            "final": final, "accuracy": final_answer_match(final, TRUTH, kind), "exact": exact_match(reply, TRUTH),
            "contains": contains_match(reply, TRUTH), "f1": round(token_f1(reply, TRUTH), 2),
            "bleu": round(compute_bleu(reply, TRUTH), 2), "rouge": round(compute_rouge_l(reply, TRUTH), 2),
        }
        results["scores"][name] = row
        print(f"{name:22}", row)
    for form, reply, truth in PARSER:
        final = extract_final_answer(reply, form)
        ok = bool(final_answer_match(final, truth, form))
        results["parser"].append([form, reply, final, truth, ok])
        print(f"{form:16} {reply!r:58} -> {final!r:14} expected {truth!r:12} {'correct' if ok else 'wrong'}")
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
