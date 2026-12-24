"""Ask the questions to a model, and save its answers.

    python run_benchmark.py qwen3vl8b --split dev --max 20
    python run_benchmark.py qwen3vl8b

The model runs in llama-server, from llama.cpp, which downloads it the first time.
Each answer is saved at once: an interrupted run continues where it stopped, and
questions that ended with an error are asked again.
"""

import argparse
import base64
import json
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from answers import extract_final_answer
from models import MODELS
from prompts import INSTRUCTIONS, SYSTEM_PROMPT

RESULTS = Path("results")
PORT = 8089


@contextmanager
def llama_server(repository: str, quant: str, context: int):
    """Start llama-server, wait until the model is loaded, and stop it at the end."""
    RESULTS.mkdir(exist_ok=True)
    command = [
        "llama-server", "-hf", f"{repository}:{quant}", "--port", str(PORT),
        "--ctx-size", str(context), "--parallel", "1", "--reasoning-budget", "0",
    ]
    with open(RESULTS / "llama-server.log", "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            print("Loading the model. The first time, it is downloaded (5 to 13 GB).")
            while not is_ready(f"http://127.0.0.1:{PORT}"):
                if server.poll() is not None:
                    raise SystemExit(f"llama-server stopped. The reason is in {log.name}")
                time.sleep(1)
            yield f"http://127.0.0.1:{PORT}"
        finally:
            server.terminate()
            server.wait()


def is_ready(server: str) -> bool:
    try:
        return urllib.request.urlopen(f"{server}/health", timeout=5).status == 200
    except OSError:
        return False


def ask(server: str, image: str, question: str, answer_format: str, max_tokens: int) -> str:
    """Send one image and its question. Returns the reply."""
    picture = base64.b64encode(Path(image).read_bytes()).decode()
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
        {"type": "text", "text": f"{question.strip()}\n\n{INSTRUCTIONS[answer_format]}"},
    ]
    body = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        f"{server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def run(server: str, model: str, questions: pd.DataFrame, file: Path, max_tokens: int = 1024) -> None:
    """Ask the questions that have no answer yet in the file, which has one JSON object per line."""
    file.parent.mkdir(exist_ok=True)
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    answered = [row for row in map(json.loads, lines) if not row["error"]]
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in answered), encoding="utf-8")
    remaining = questions[~questions["image_id"].isin({row["image_id"] for row in answered})]
    print(f"{len(answered)} questions already answered, {len(remaining)} to ask")

    with file.open("a", encoding="utf-8") as results:
        for row in tqdm(remaining.to_dict("records"), desc=model):
            start, prediction, error = time.perf_counter(), "", ""
            try:
                prediction = ask(server, row["image_path"], row["question"], row["answer_format"], max_tokens)
            except urllib.error.HTTPError as problem:  # the server refused this question: continue
                error = f"{problem}: {problem.read().decode(errors='replace')}"
            except TimeoutError:
                error = "no reply after 10 minutes"
            except OSError as problem:
                raise SystemExit(f"llama-server does not answer any more ({problem}). Run the same command to continue.")
            row |= {
                "model": model,
                "answer": str(row["answer"]),
                "prediction": prediction,
                "final_answer": extract_final_answer(prediction, row["answer_format"]),
                "latency_s": round(time.perf_counter() - start, 3),
                "error": error,
            }
            results.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.flush()
    print(f"Saved in {file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--quant", default="Q8_0", help="precision of the model (default: Q8_0)")
    parser.add_argument("--max", type=int, help="ask only this number of questions, chosen at random")
    parser.add_argument("--max-tokens", type=int, default=1024, help="longest reply (default: 1024)")
    parser.add_argument("--context", type=int, default=8192, help="memory of the conversation (default: 8192)")
    parser.add_argument("--server", metavar="URL", help="use a llama-server that is already running")
    args = parser.parse_args()

    # Text, not numbers: "1.00" must not become 1.0
    questions = pd.read_csv(f"EEE_Bench/{args.split}_split.csv", dtype=str, keep_default_na=False)
    if args.max:
        questions = questions.sample(min(args.max, len(questions)), random_state=42)
    file = RESULTS / f"{args.model}_{args.quant}_{args.split}.jsonl"

    if args.server:
        run(args.server.rstrip("/"), args.model, questions, file, args.max_tokens)
    else:
        with llama_server(MODELS[args.model][1], args.quant, args.context) as server:
            run(server, args.model, questions, file, args.max_tokens)


if __name__ == "__main__":
    main()
