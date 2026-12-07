"""Rule-based prompt enhancement.

The original prompt is kept verbatim (so its subjects and relationships are
preserved) and followed by sentences that make its content explicit:

1. Layout: a spatial relation (left/right, above/below, on top of, behind,
   in front of, next to, inside) is restated as an explicit image layout.
2. Counts: every number word is restated as "exactly N ...".
3. Attribute binding: with two or more colors, each color is re-bound to its
   object ("The cube is red, and the sphere is blue.").
4. Visual details: photographic style, lighting, and focus phrases, skipping
   any the prompt already specifies; short prompts also get a clean background.
"""

import re

COLORS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "black",
          "gray", "grey", "brown", "silver", "gold", "golden"}
NUMBERS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
ARTICLES = {"a", "an", "the"}
# Prepositions/conjunctions always end a noun phrase (when not its first word).
PREPS = {
    "on", "in", "at", "with", "while", "under", "near", "during", "by", "against", "across",
    "from", "over", "into", "through", "beneath", "above", "below", "behind", "beside",
    "next", "inside", "to", "for", "is", "are",
}
PARTICLES = {"up", "out", "down", "off", "away", "overhead"}
# Participles end a noun phrase only when used as verbs ("puppies sleeping in"),
# not as adjectives ("a sleeping cat", "colorful building blocks").
VERBS = {
    "sitting", "standing", "parked", "perched", "hanging", "floating", "flying", "fly",
    "swimming", "sleeping", "leaning", "hiding", "curled", "peeking", "resting", "lying",
    "holding", "building", "tied", "arranged", "surrounded", "selling", "wearing",
    "crashing", "photographed", "glowing",
}
PHRASE_END = PREPS | VERBS
STYLE_WORDS = ("photo", "photograph", "painting", "illustration", "render", "shot", "view",
               "studio", "drawing", "sketch")
LIGHT_WORDS = ("light", "sunset", "sunrise", "dawn", "dusk", "night", "candlelit", "afternoon",
               "morning", "sunny", "sunlit", "foggy", "misty", "rainy", "cloudy", "neon")

# (pattern, layout sentence template). {s}/{r} = subject/reference object,
# capitalized as {S}/{R}; {sbe}/{rbe} = "is" or "are" to agree with each.
RELATIONS = [
    (r"to the left of", "{S} {sbe} on the left side of the image and {r} {rbe} on the right side."),
    (r"to the right of", "{S} {sbe} on the right side of the image and {r} {rbe} on the left side."),
    (r"on top of", "{S} {sbe} resting directly on top of {r}."),
    (r"in front of", "{S} {sbe} in the foreground, in front of {r}."),
    (r"next to|beside", "{S} and {r} are side by side."),
    (r"behind", "{R} {rbe} in the foreground and {s} {sbe} behind, partly visible."),
    (r"above", "{S} {sbe} in the upper part of the image, directly above {r}."),
    (r"below|beneath|under", "{S} {sbe} in the lower part of the image, directly below {r}."),
    (r"inside", "{S} {sbe} clearly visible inside {r}."),
]
RELATION_RE = re.compile(r"\b(" + "|".join(p for p, _ in RELATIONS) + r")\b", re.IGNORECASE)


def _words(text: str) -> list[str]:
    """Word tokens plus punctuation tokens (punctuation ends noun phrases)."""
    return re.findall(r"[A-Za-z][A-Za-z'\-]*|[,.;:!?]", text)


def _is_verb_use(words: list[str], i: int) -> bool:
    """A participle acts as a verb unless it directly follows an article or
    is followed by another plain word (then it modifies a noun)."""
    if words[i - 1].lower() in ARTICLES:
        return False
    nxt = words[i + 1].lower() if i + 1 < len(words) else None
    return nxt is None or not nxt[0].isalpha() or nxt in ARTICLES | PREPS | PARTICLES


def _noun_phrase(words: list[str], stop_at_and: bool = False) -> list[str]:
    """Leading noun phrase of a token list."""
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if not lw[0].isalpha():
            break
        if i > 0 and (lw in PREPS or (stop_at_and and lw == "and")
                      or (lw in VERBS and _is_verb_use(words, i))):
            break
        out.append(w)
    return out


def _plural_word(word: str) -> bool:
    return word.endswith("s") and not word.endswith(("ss", "us", "is"))


def _is_plural(phrase: list[str]) -> bool:
    lw = [w.lower() for w in phrase]
    if lw[0] in NUMBERS - {"one"}:
        return True
    head = lw[:lw.index("of")][-1] if "of" in lw[1:] else lw[-1]
    return _plural_word(head)


def _definite(words: list[str]) -> str:
    """'A small dog' -> 'the small dog'; phrases without an article are kept."""
    if not words:
        return ""
    words = [w.lower() for w in words]
    if words[0] in ("a", "an"):
        words[0] = "the"
    return " ".join(words)


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _layout_sentence(text: str) -> str | None:
    m = RELATION_RE.search(text)
    if not m:
        return None
    before = _words(text[:m.start()])
    after = _words(text[m.end():].split(",")[0])
    # Subject: the noun phrase that ends right before the relation (drop leading verbs).
    subject = _noun_phrase(before)
    reference = _noun_phrase(after)
    if not subject or not reference:
        return None
    s, r = _definite(subject), _definite(reference)
    template = next(t for p, t in RELATIONS if re.fullmatch(p, m.group(1), re.IGNORECASE))
    be = lambda phrase: "are" if _is_plural(phrase) else "is"
    return template.format(s=s, r=r, S=_cap(s), R=_cap(r), sbe=be(subject), rbe=be(reference))


def _count_sentence(text: str) -> str | None:
    words = _words(text)
    phrases = []
    for i, w in enumerate(words):
        if w.lower() in NUMBERS:
            np = _noun_phrase(words[i:], stop_at_and=True)
            if len(np) > 1:
                phrases.append("exactly " + " ".join(x.lower() for x in np))
    if not phrases:
        return None
    return f"The image shows {' and '.join(phrases)}, each clearly separated and fully visible."


def _color_sentence(text: str) -> str | None:
    words = _words(text)
    pairs = []
    for i, w in enumerate(words):
        if w.lower() not in COLORS:
            continue
        head = None
        for nxt in words[i + 1:]:
            ln = nxt.lower()
            if (not ln[0].isalpha() or ln in PHRASE_END or ln in COLORS
                    or ln in ARTICLES or ln in ("and", "of")):
                break
            head = ln
        if head:
            pairs.append((w.lower(), head))
    if len({c for c, _ in pairs}) < 2:
        return None
    parts = [f"the {head} {'are' if _plural_word(head) else 'is'} {color}"
             for color, head in pairs]
    joined = ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]
    return _cap(joined) + "."


def _detail_suffix(text: str) -> str:
    lower = text.lower()
    details = []
    if not any(w in lower for w in STYLE_WORDS):
        details.append("realistic photograph")
    if not any(w in lower for w in LIGHT_WORDS):
        details.append("soft natural lighting")
    details.append("sharp focus, fine details")
    if sum(t[0].isalpha() for t in _words(text)) <= 8:
        details.append("clean uncluttered background")
    return _cap(", ".join(details)) + "."


def enhance_prompt(prompt: str) -> str:
    original = " ".join(prompt.split())
    if not original:
        return prompt
    if original[-1] not in ".!?":
        original += "."
    added = [_layout_sentence(original), _count_sentence(original),
             _color_sentence(original), _detail_suffix(original)]
    return " ".join([original] + [s for s in added if s])
