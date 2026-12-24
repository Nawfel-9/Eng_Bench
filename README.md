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
| `llama32v` | Llama 3.2 Vision 11B | 11.5 GiB |
| `pixtral` | Pixtral 12B | 12.9 GiB |

## Quick start

```powershell
git clone https://github.com/Nawfel-9/Eng_Bench
cd Eng_Bench
$env:CMAKE_ARGS="-DGGML_CUDA=on"
pip install llama-cpp-python
pip install pandas tqdm pillow scikit-learn matplotlib seaborn rouge-score nltk datasets
```

```bash
python download_EEE_Bench.py          # questions and images
python scripts/build_index.py
python scripts/split_dataset.py
python scripts/download_models.py     # prints the download commands; set MODELS_ROOT in models/registry.py first
python run_benchmark.py --model qwen3vl8b --split EEE_Bench/dev_split.csv --max 20
```

The [guide](https://nawfel-9.github.io/Eng_Bench/guide/run/) covers the complete run, the comparison of several models and the use of `llama-server`.

> If you prepared the data with an older version, run `download_EEE_Bench.py` and the two scripts again. It used to include 572 questions twice.

## Structure

| Path | Content |
|---|---|
| `run_benchmark.py` | asks the questions; an interrupted run continues where it stopped |
| `evaluate_results.py`, `compare_models.py`, `plot_results.py` | scores, ranking and chart |
| `models/registry.py` | the models |
| `prompts/`, `scripts/` | instructions, reading of the answers, preparation of the data |
| `tests/` | checks of the reader on difficult answers |

## Documentation

- **[Project report](https://nawfel-9.github.io/Eng_Bench/)**, in English and [French](https://nawfel-9.github.io/Eng_Bench/fr/): method, figures, measured results and limits.
- Developer notes: [benchmark guide](VLM_Benchmark_Guide.md), [question pipeline](LLM_Question_Pipeline.md).

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9).
