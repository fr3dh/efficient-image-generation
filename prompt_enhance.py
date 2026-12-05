import re


LEFT_RIGHT = re.compile(r"\s+to the (left|right) of\s+", re.IGNORECASE)


def enhance_prompt(prompt: str) -> str:
    """Rewrite a single explicit left/right relation as a complete sentence."""
    text = prompt.strip().removesuffix(".")
    if any(mark in text for mark in ".,!?\n"):
        return prompt

    parts = LEFT_RIGHT.split(text)
    if len(parts) != 3:
        return prompt

    subject, direction, reference = parts
    subject = subject.strip()
    reference = reference.strip()
    if not subject or not reference or re.search(r"\b(?:is|are|was|were)\b", subject, re.IGNORECASE):
        return prompt

    return f"{subject} is positioned to the {direction.lower()} of {reference}."
