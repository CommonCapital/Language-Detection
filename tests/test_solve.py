import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solve  # noqa: E402


def test_fix_encoding_repairs_gbk_mojibake():
    original = "Түсімде аппақ"
    mangled = original.encode("utf-8").decode("gbk")
    assert solve.fix_encoding(mangled) == original


@pytest.mark.parametrize("text", ["Hello world", "Привет, мир", "", "123"])
def test_fix_encoding_leaves_clean_text_alone(text):
    assert solve.fix_encoding(text) == text


def test_fix_encoding_handles_non_strings():
    assert solve.fix_encoding(3.0) == "3.0"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Менің атым Айгүл", "kaz"),            # Kazakh-only letters
        ("олар келді", "kaz"),                   # Kazakh-only Cyrillic word
        ("Men Disnej alemine 6 ret bardym", "kaz"),  # Latin-script Kazakh
        ("Привет, как дела?", None),             # Russian -> model decides
        ("The weather is nice today", None),     # English -> model decides
        ("men are here", None),                  # one Kazakh-like word isn't enough
    ],
)
def test_rule_based_detect(text, expected):
    assert solve.rule_based_detect(text) == expected


def test_end_to_end_writes_valid_submission(tmp_path):
    out = tmp_path / "solution.csv"
    solve.main(["--data-dir", str(ROOT / "data"), "--output", str(out)])
    sub = pd.read_csv(out)
    test = pd.read_csv(ROOT / "data" / "test.csv")
    assert list(sub.columns) == ["id", "label"]
    assert sub["id"].tolist() == test["id"].tolist()
    assert set(sub["label"]) <= {"eng", "ru", "kaz"}
