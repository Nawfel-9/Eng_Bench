"""The models. llama.cpp must support them, including their image module."""

# key: (name, repository on Hugging Face)
MODELS = {
    "gemma4e4b": ("Gemma 4 E4B", "ggml-org/gemma-4-E4B-it-GGUF"),
    "minicpmv": ("MiniCPM-V 2.6 8B", "openbmb/MiniCPM-V-2_6-gguf"),
    "internvl35": ("InternVL3.5 8B", "lmstudio-community/InternVL3_5-8B-GGUF"),
    "qwen3vl8b": ("Qwen3-VL 8B", "Qwen/Qwen3-VL-8B-Instruct-GGUF"),
    "pixtral": ("Pixtral 12B", "ggml-org/pixtral-12b-GGUF"),
}
