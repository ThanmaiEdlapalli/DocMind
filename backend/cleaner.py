import re

from backend.models import NormalizedElement


# Patterns that represent benchmark/document noise
NOISE_PATTERNS = [
    r"^\[RUNNING HEADER NOISE:.*\]$",
    r"^\[RUNNING FOOTER NOISE:.*\]$",
]


def is_noise(text: str) -> bool:
    """Return True if the text is a known noise element."""

    text = text.strip()

    for pattern in NOISE_PATTERNS:
        if re.match(pattern, text, re.IGNORECASE):
            return True

    return False


def clean_normalized_elements(
    elements: list[NormalizedElement],
) -> list[NormalizedElement]:

    cleaned_elements = []

    for element in elements:

        # --------------------------------------------------
        # 1. Clean whitespace
        # --------------------------------------------------
        content = element.content.strip()

        # --------------------------------------------------
        # 2. Remove known noise
        # --------------------------------------------------
        if is_noise(content):
            continue

        # --------------------------------------------------
        # 3. Remove completely empty text elements
        # --------------------------------------------------
        if not content and element.type in {"text", "heading", "list"}:
            continue

        # --------------------------------------------------
        # 4. Create cleaned element
        # --------------------------------------------------
        cleaned_element = NormalizedElement(
            type=element.type,
            content=content,
            page=element.page,
            coordinates=element.coordinates,
            metadata=element.metadata,
            structure=element.structure,
        )

        cleaned_elements.append(cleaned_element)

    return cleaned_elements