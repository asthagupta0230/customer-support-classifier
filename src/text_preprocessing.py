import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never"}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
PLACEHOLDER_PATTERN = re.compile(r"\{\{[^{}]+\}\}")


def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    placeholders = PLACEHOLDER_PATTERN.findall(text)

    for index, placeholder in enumerate(placeholders):
        text = text.replace(
            placeholder,
            f"placeholdermarker{index}end",
            1,
        )

    tokens = TOKEN_PATTERN.findall(text)
    cleaned_tokens = [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]
    cleaned_text = " ".join(cleaned_tokens)

    for index, placeholder in enumerate(placeholders):
        cleaned_text = cleaned_text.replace(
            f"placeholdermarker{index}end",
            placeholder,
        )

    return cleaned_text