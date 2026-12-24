import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate_results
import run_benchmark
from answers import answers_match, extract_final_answer
from prepare_data import split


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


def test_split_keeps_every_question_once():
    kinds = ["multiple_choice"] * 60 + ["integer"] * 40 + ["array"]
    questions = pd.DataFrame({"image_id": range(101), "answer_format": kinds})
    dev, test = split(questions)
    assert sorted([*dev["image_id"], *test["image_id"]]) == list(range(101))
    assert dev["answer_format"].value_counts().to_dict() == {"multiple_choice": 12, "integer": 8}
    assert 100 in set(test["image_id"])


@pytest.fixture
def server():
    """Stands in for llama-server. It refuses the questions listed in server.refused."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(body)
            question = body["messages"][1]["content"][1]["text"].split("\n")[0]
            refused = question in self.server.refused
            self.send_response(500 if refused else 200)
            self.end_headers()
            reply = {"choices": [{"message": {"content": "Because.\n1.00"}}]}
            self.wfile.write(b"out of memory" if refused else json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests, httpd.refused = [], set()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


def test_run_continues_and_asks_failed_questions_again(server, tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"picture")
    questions = pd.DataFrame([
        {"image_id": f"test_{i}", "image_path": str(image), "question": f"q{i}", "answer": "1.00",
         "answer_format": "float_2dp"} for i in range(3)
    ])
    address, file = f"http://127.0.0.1:{server.server_port}", tmp_path / "results" / "fake_Q8_0_test.jsonl"
    monkeypatch.setattr(evaluate_results, "RESULTS", file.parent)

    server.refused = {"q1"}
    run_benchmark.run(address, "fake", questions, file)
    assert len(server.requests) == 3
    evaluate_results.main([file])
    scores = pd.read_csv(file.parent / "scores.csv").iloc[0]
    assert (scores["accuracy"], scores["failed"]) == (66.67, 33.33)

    server.refused = set()
    run_benchmark.run(address, "fake", questions, file)
    assert len(server.requests) == 4
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    assert {row["image_id"] for row in rows} == {"test_0", "test_1", "test_2"}
    assert all(row["final_answer"] == "1.00" and not row["error"] for row in rows)


def test_run_stops_when_the_server_is_gone(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"picture")
    questions = pd.DataFrame([{"image_id": "a", "image_path": str(image), "question": "q", "answer": "1",
                               "answer_format": "integer"}])
    file = tmp_path / "results" / "x.jsonl"
    with pytest.raises(SystemExit):
        run_benchmark.run("http://127.0.0.1:9", "fake", questions, file)
    assert file.read_text() == ""
