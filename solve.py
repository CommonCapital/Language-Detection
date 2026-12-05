"""Language detection for short texts: English (eng), Russian (ru) or Kazakh (kaz).

Hybrid approach: high-confidence rules for Kazakh first, then a character
n-gram TF-IDF + Logistic Regression model for everything else.

Usage:
    python solve.py [--data-dir data] [--output solution.csv] [--cv]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42

# Kazakh-specific Cyrillic letters (absent from Russian).
KAZ_CHARS = "әіңғүұқөһӘІҢҒҮҰҚӨҺ"
KAZ_CHAR_RE = re.compile(f"[{KAZ_CHARS}]")
CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
LAT_RE = re.compile(r"[a-zA-Z]")

# Cyrillic words that only appear in Kazakh.
KAZ_CYR_WORDS = {"олар", "дал"}

# Common Kazakh words written in Latin script (transliterated).
KAZ_LATIN_WORDS = {
    "men", "sen", "ol", "biz", "siz", "olar", "bar", "joq", "zhok", "kel", "ket",
    "dep", "kerek", "qalay", "nege", "qanday", "kandaj", "durys", "otirik",
    "zhaqsy", "jaqsy", "ulken", "kishkene", "qazaq", "kazak", "alem", "alemdik",
    "mende", "bardym", "keldim", "ajtamyn", "aytamyn", "bolady", "gasyr",
    "mamandyq", "damu", "erekshelikteri", "memeleketerdin", "ajyrmkshylygy",
    "kokbauyr", "talak", "atajdy", "sizdin", "kemshilik", "kemshiliginiz",
    "zhauap", "ret", "zhiyntyk", "zhaksy", "birak", "beremin", "boldy",
    "sapasy", "bagany", "aktajdy", "sintetika", "kishkentaj", "bolsyn",
    "ajtady", "berdi", "tapsyrys", "zholy", "ote", "ekinshi",
    "zharyq", "liftini", "zharyktandyrady", "korip", "otyrsy", "kazir",
}


def fix_encoding(text: object) -> str:
    """Repair UTF-8 text that was wrongly decoded as GBK and re-saved.

    Text that isn't mangled this way is returned unchanged.
    """
    text = str(text)
    try:
        return text.encode("gbk").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def rule_based_detect(text: object) -> str | None:
    """Return 'kaz' when the text is unambiguously Kazakh, otherwise None."""
    text = str(text)

    if KAZ_CHAR_RE.search(text):
        return "kaz"

    if CYR_RE.search(text):
        words = set(re.findall(r"[а-яё]+", text.lower()))
        return "kaz" if words & KAZ_CYR_WORDS else None

    if LAT_RE.search(text):
        words = set(re.findall(r"[a-z]+", text.lower()))
        if len(words & KAZ_LATIN_WORDS) >= 2:
            return "kaz"

    return None


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4),
            max_features=100_000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=5, max_iter=1000)),
    ])


def predict(model: Pipeline, texts: pd.Series) -> list[str]:
    """Rules first, model as fallback."""
    ml_preds = model.predict(texts)
    return [rule_based_detect(t) or p for t, p in zip(texts, ml_preds, strict=True)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=here / "data",
                        help="folder with train.csv and test.csv")
    parser.add_argument("--output", type=Path, default=here / "solution.csv",
                        help="where to write predictions")
    parser.add_argument("--cv", action="store_true",
                        help="also report 5-fold cross-validated macro F1 of the ML model")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    train_text = train["text"].map(fix_encoding)
    test_text = test["text"].astype(str)

    if args.cv:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(make_pipeline(), train_text, train["label"],
                                 cv=cv, scoring="f1_macro")
        print(f"5-fold CV macro F1: {scores.mean():.4f} (+/- {scores.std():.4f})")

    model = make_pipeline().fit(train_text, train["label"])
    preds = predict(model, test_text)

    solution = pd.DataFrame({"id": test["id"], "label": preds})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    solution.to_csv(args.output, index=False)
    print("Label distribution:", solution["label"].value_counts().to_dict())
    print(f"Saved {len(solution)} predictions to {args.output}")


if __name__ == "__main__":
    main()
