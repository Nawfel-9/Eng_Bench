import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_benchmark as rb
from scripts.benchmark_utils import answers_match, extract_final_answer


@pytest.mark.parametrize("text, fmt, expected", [
    ("The answer is B, because it is a resistor.", "multiple_choice", "B"),
    ("Explanation about a diode.\nC", "multiple_choice", "C"),
    ("Explanation.\n**b**", "multiple_choice", "B"),
    ("Explanation.\n\\boxed{D}", "multiple_choice", "D"),
    ("Explanation.\n(B) 5 V", "multiple_choice", "B"),
    ("A resistor limits the current, so option D is right.", "multiple_choice", "D"),
    ("Final Answer: A", "multiple_choice", "A"),
    ("The answer is a resistor.", "multiple_choice", ""),
    ("3.2e-3", "float_3dp", "0.003"),
    ("I = 3.2 × 10^-3 A", "float_3dp", "0.003"),
    ("2.5 \\times 10^{2}", "float_1dp", "250.0"),
    ("1,234.5", "float_1dp", "1234.5"),
    ("−4.7", "float_1dp", "-4.7"),
    (".5", "float_2dp", "0.50"),
    ("12.5 V across R1", "float_1dp", "12.5"),
    ("5.", "integer", "5"),
    ("3.0", "integer", "3"),
    ("3.7", "integer", "3.7"),
    ("The final value is 42.", "integer", "42"),
    ("[1, 2]", "array", "[1, 2]"),
    ("Final Answer: 2.5", "other", "2.5"),
])
def test_extract(text, fmt, expected):
    assert extract_final_answer(text, fmt) == expected


@pytest.mark.parametrize("a, b, fmt, same", [
    ("2.50", "2.5", "float_2dp", True),
    ("2.51", "2.5", "float_2dp", False),
    ("3", "3.0", "integer", True),
    ("3.7", "3", "integer", False),
    ("[1,2]", "(1.0, 2)", "array", True),
    ("[2,1]", "[1,2]", "array", False),
    ("Band-pass filter.", "band-pass filter", "other", True),
    ("", "", "other", False),
])
def test_match(a, b, fmt, same):
    assert answers_match(a, b, fmt) is same


def test_resume_retries_failures_and_separates_quants(tmp_path, monkeypatch):
    split = tmp_path / "test_split.csv"
    pd.DataFrame([{"image_id": i, "raw_split": "t", "image_path": "x", "abs_image_path": "x",
                   "question": f"q{i}", "answer": "1", "answer_format": "integer"} for i in range(3)]
                 ).to_csv(split, index=False)
    calls = []

    class Runner:
        backend_name = "fake"
        broken = True

        def infer(self, image_path, prompt):
            calls.append(prompt)
            if self.broken and "q1" in prompt:
                raise RuntimeError("out of memory")
            return "1"

    monkeypatch.setattr(rb, "_make_runner", lambda **kwargs: Runner())
    first = rb.run_benchmark("qwen3vl8b", str(split), str(tmp_path / "out"), quant="Q8_0")
    assert len(calls) == 3
    Runner.broken = False
    assert rb.run_benchmark("qwen3vl8b", str(split), str(tmp_path / "out"), quant="Q8_0") == first
    assert len(calls) == 4
    rows = json.loads(first.read_text(encoding="utf-8"))
    assert len(rows) == 3 and not any(row["error"] for row in rows)
    assert rb.run_benchmark("qwen3vl8b", str(split), str(tmp_path / "out"), quant="Q4_K_M") != first
    assert len(calls) == 7
