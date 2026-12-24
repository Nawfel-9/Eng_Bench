"""What the model is told."""

SYSTEM_PROMPT = (
    "You are an expert electrical and electronics engineer. "
    "When shown a technical diagram, read it carefully and use only the information "
    "visible in the diagram and the question. Do not guess beyond the evidence."
)

_EXPLAIN = "Give a brief technical explanation. On the last line, write only the final "
_FOLLOW = "Follow the requested answer format exactly. On the last line, write only the final answer"

# Added after the question, according to the kind of answer
INSTRUCTIONS = {
    "multiple_choice": _EXPLAIN + "option letter.",
    "float_1dp": _EXPLAIN + "numeric answer with exactly one decimal place.",
    "float_2dp": _EXPLAIN + "numeric answer with exactly two decimal places.",
    "float_3dp": _EXPLAIN + "numeric answer with exactly three decimal places.",
    "integer": _EXPLAIN + "integer value.",
    "array": _FOLLOW + " in the requested array or tuple style.",
    "other": _FOLLOW + ".",
}
