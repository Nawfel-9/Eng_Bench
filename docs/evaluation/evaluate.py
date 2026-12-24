"""Score example answers with the benchmark's own functions.

    python docs/evaluation/evaluate.py

Needs no model and no dataset. Writes docs/src/data/results.json, used by the figures.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from answers import answers_match, extract_final_answer, infer_answer_format
from evaluate_results import grade
from prompts import INSTRUCTIONS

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
    results = {"format": kind, "prompt": f"{QUESTION}\n\n{INSTRUCTIONS[kind]}", "scores": {}, "parser": []}
    print("format:", kind, "\n", results["prompt"], "\n", sep="")
    for title, reply in REPLIES.items():
        row = {name: round(value, 2) if isinstance(value, float) else value
               for name, value in grade(reply, TRUTH, kind).items()}
        results["scores"][title] = row
        print(f"{title:22}", row)
    for form, reply, truth in PARSER:
        final = extract_final_answer(reply, form)
        ok = answers_match(final, truth, form)
        results["parser"].append([form, reply, final, truth, ok])
        print(f"{form:16} {reply!r:58} -> {final!r:14} expected {truth!r:12} {'correct' if ok else 'wrong'}")
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
