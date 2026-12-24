# Eng_Bench

A benchmark of local vision-language models on electrical and electronics diagrams, for one computer with a 16 GB graphics card.

**[Read the project report](https://nawfel-9.github.io/Eng_Bench/)** · [Lire le rapport en français](https://nawfel-9.github.io/Eng_Bench/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="A circuit and a question go to a local model, and the last line of its reply is graded">
</picture>

One question, from the diagram to the grade.

The models answer the 2,860 questions of the public [EEE-Bench](https://huggingface.co/datasets/afdsafas/EEE-Bench) dataset. Only the final answer is graded, and by value: `1`, `1.0` and `1.00` are the same.

**No model results are published yet.** The report describes the method and how answers are graded.

## Models

| Key | Model | Files, 8-bit |
|---|---|---|
| `gemma4e4b` | Gemma 4 E4B | 8.4 GiB |
| `minicpmv` | MiniCPM-V 2.6 8B | 8.5 GiB |
| `internvl35` | InternVL3.5 8B | 8.7 GiB |
| `qwen3vl8b` | Qwen3-VL 8B | 9.2 GiB |
| `pixtral` | Pixtral 12B | 12.9 GiB |

## Quick start

```bash
git clone https://github.com/Nawfel-9/Eng_Bench
cd Eng_Bench
winget install ggml.llamacpp
pip install -r requirements.txt

python prepare_data.py                            # questions and images
python run_benchmark.py qwen3vl8b --split dev --max 20
python evaluate_results.py
```

`winget` installs [llama.cpp](https://github.com/ggml-org/llama.cpp) on Windows. On another system, see [its installation page](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md). The model is downloaded on its first run.

The [guide](https://nawfel-9.github.io/Eng_Bench/guide/run/) covers the complete run and the comparison of several models.

## Structure

| Path | Content |
|---|---|
| `prepare_data.py` | downloads the questions and divides them into two sets |
| `run_benchmark.py` | asks the questions; an interrupted run continues where it stopped |
| `evaluate_results.py` | grades the answers, ranks the models and draws the chart |
| `models.py`, `prompts.py` | the models, and what they are told |
| `answers.py` | reads and compares the answers |
| `tests/` | automatic tests, without a model: `python -m pytest` |

## Documentation

- **[Project report](https://nawfel-9.github.io/Eng_Bench/)**, in English and [French](https://nawfel-9.github.io/Eng_Bench/fr/): method, figures, measured results and limits.

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9).
