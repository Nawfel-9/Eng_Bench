import re
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation

from prompts.task_prompts import USER_PROMPT, FORMAT_SUFFIXES


def infer_answer_format(question: str) -> str:
    text = question.lower()
    if "correct option letter" in text:
        return "multiple_choice"
    if "floating-point number with three decimal" in text:
        return "float_3dp"
    if "floating-point number with two decimal" in text:
        return "float_2dp"
    if "floating-point number with one decimal" in text:
        return "float_1dp"
    if "requiring an integer" in text:
        return "integer"
    if "data array" in text or "array or tuple" in text or "araary" in text:
        return "array"
    return "other"


def build_prompt(question: str, answer_format: str) -> str:
    """Build the user-turn text: question body + format-specific suffix."""
    suffix = FORMAT_SUFFIXES.get(answer_format, FORMAT_SUFFIXES["other"])
    return USER_PROMPT.format(question=question.strip()) + suffix


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s\.\-\(\),]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def quantize_decimal(value: str | Decimal, places: int) -> str:
    quant = Decimal("1").scaleb(-places)
    return format(Decimal(value).quantize(quant, rounding=ROUND_HALF_UP), "f")


_NUMBER = re.compile(
    # Skip digits that belong to a name or an exponent, such as R1 or 10^3.
    r"(?<![\w.^])[-+]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)?(?:(?<=\d)\.\d*|\.\d+)?(?<=[\d.])"
    r"(?:[eE][-+]?\d+|\s*(?:[x*×·]|\\times|\\cdot)\s*10\s*\^\s*\{?\s*[-+]?\d+\s*\}?)?"
)
_POWER_OF_TEN = re.compile(r"\s*(?:[x*×·]|\\times|\\cdot)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?")
_ANSWER_CUE = re.compile(
    r"(?i:\b(?:answer|option|choice)\b(?:\s+(?:is|letter|option|choice))*)[\s:=*_({\[\\]*"
    r"(?:(?i:boxed|text|option)[\s{(]*)*([A-Z])\b(?!')"
)
_FLOAT_PLACES = {"float_1dp": 1, "float_2dp": 2, "float_3dp": 3}


def _to_decimal(text: str) -> Decimal | None:
    """Parse a plain, comma-grouped or scientific-notation number."""
    cleaned = str(text).strip().replace("\u2212", "-").replace(",", "")
    cleaned = _POWER_OF_TEN.sub(r"e\1", cleaned)
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _extract_last_number(text: str) -> str:
    found = [m.group().strip() for m in _NUMBER.finditer(text.replace("\u2212", "-"))]
    found = [item for item in found if _to_decimal(item) is not None]
    return found[-1] if found else ""


def _extract_option_letter(tail: str, full: str) -> str:
    # The prompt asks for the letter alone on the last line.
    alone = re.fullmatch(r"[\W_]*(?:\\?(?:boxed|text)[\W_]*)*([A-Za-z])[\W_]*", tail)
    if alone:
        return alone.group(1).upper()
    # "B) 5 ohm" or "(B) 5 ohm"
    labelled = re.match(r"[\s*_(\[]*([A-Z])[)\].:]", tail)
    if labelled:
        return labelled.group(1)
    for text in (tail, full):
        cued = _ANSWER_CUE.findall(text)
        if cued:
            return cued[-1]
    # Otherwise take the last standalone capital, ignoring the article "A".
    for text in (tail, full):
        letters = re.findall(r"\b([B-H]|A(?!\s+[a-z]))\b(?!')", text)
        if letters:
            return letters[-1]
    return ""


def extract_final_answer(prediction: str, answer_format: str) -> str:
    if not prediction or prediction.startswith("ERROR:"):
        return ""

    lines = [line.strip() for line in str(prediction).splitlines() if line.strip()]
    tail = lines[-1] if lines else str(prediction).strip()
    full = str(prediction).strip()

    if answer_format == "multiple_choice":
        return _extract_option_letter(tail, full)

    if answer_format in _FLOAT_PLACES or answer_format == "integer":
        candidate = _extract_last_number(tail) or _extract_last_number(full)
        value = _to_decimal(candidate) if candidate else None
        if value is None:
            return ""
        if answer_format == "integer":
            # A non-integer reply stays as it is, so it is scored as wrong.
            return format(value.to_integral_value(), "f") if value == value.to_integral_value() else format(value, "f")
        return quantize_decimal(value, _FLOAT_PLACES[answer_format])

    if answer_format == "array":
        for text in (tail, full):
            groups = re.findall(r"\([^()]*\)|\[[^\[\]]*\]", text)
            if groups:
                return groups[-1]
        return tail

    return re.sub(r"^[\s*_]*(?:the\s+)?(?:final\s+)?answer(?:\s+is\b|\s*:)[\s*_:]*", "", tail, flags=re.IGNORECASE).strip(" *_")


def answers_match(predicted: str, expected: str, answer_format: str) -> bool:
    """Compare two final answers by value rather than by how they are written."""
    predicted, expected = str(predicted).strip(), str(expected).strip()
    if not predicted or not expected:
        return False
    if predicted == expected:
        return True

    if answer_format == "multiple_choice":
        return predicted.upper() == expected.strip("()[]. ").upper()

    left, right = _to_decimal(predicted), _to_decimal(expected)
    if left is not None and right is not None:
        places = _FLOAT_PLACES.get(answer_format)
        if places is not None:
            return quantize_decimal(left, places) == quantize_decimal(right, places)
        return left == right

    if answer_format == "array":
        left_items = [item.strip(" '\"") for item in predicted.strip("()[] ").split(",")]
        right_items = [item.strip(" '\"") for item in expected.strip("()[] ").split(",")]
        return len(left_items) == len(right_items) and all(
            answers_match(a, b, "other") for a, b in zip(left_items, right_items)
        )

    return normalize_text(predicted).rstrip(".") == normalize_text(expected).rstrip(".")
