import re
from pathlib import Path

import pandas as pd
import pytest

from prompt_enhance import enhance_prompt

PROMPTS = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "prompts.csv")


@pytest.mark.parametrize("prompt", PROMPTS.prompt)
def test_preserves_original_and_adds_detail(prompt):
    enhanced = enhance_prompt(prompt)
    assert enhanced.startswith(prompt)
    assert len(enhanced) > len(prompt)
    # No empty noun phrases or broken agreement artifacts.
    assert not re.search(r"\bthe (is|are)\b|\bthe\s*,|  ", enhanced)


@pytest.mark.parametrize("row", PROMPTS[PROMPTS.category == "left_right"].itertuples())
def test_left_right_layout_matches_relation(row):
    enhanced = enhance_prompt(row.prompt)
    side = "left" if "to the left of" in row.prompt else "right"
    other = "right" if side == "left" else "left"
    assert f"on the {side} side of the image and" in enhanced
    assert enhanced.endswith(".") and f"on the {other} side." in enhanced


def test_examples():
    assert enhance_prompt("A dog to the left of a cat.") == (
        "A dog to the left of a cat. The dog is on the left side of the image and the cat "
        "is on the right side. Realistic photograph, soft natural lighting, sharp focus, "
        "fine details, clean uncluttered background.")
    assert "The cube is red and the sphere is blue." in enhance_prompt("A red cube and a blue sphere.")
    assert "exactly three red apples" in enhance_prompt("Three red apples.")
    assert "Five colorful kites are in the upper part" in enhance_prompt(
        "Five colorful kites flying above a grassy hill on a windy day.")


def test_existing_style_and_lighting_not_duplicated():
    e = enhance_prompt("A lantern above a dock at dawn, oil painting.")
    assert "realistic photograph" not in e.lower() and "natural lighting" not in e


def test_empty_prompt():
    assert enhance_prompt("   ") == "   "
