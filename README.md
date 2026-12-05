# Language Detection

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Classify short texts as **English** (`eng`), **Russian** (`ru`), or **Kazakh** (`kaz`).  
Evaluated with **Macro F1-score**.

## Problem

Given `data/train.csv` (text + label) and `data/test.csv` (text only), predict the language of each test example.

## Dataset

| File | Description |
|------|-------------|
| `data/train.csv` | 3,863 labeled texts (`text`, `label`) |
| `data/test.csv` | 15,315 texts to classify (`id`, `text`) |
| `solution.csv` | Our predictions (output of `solve.py`) |

## Key Challenge: Encoding Bug

The training CSV had corrupted Cyrillic — UTF-8 text was misread as GBK and re-saved, producing garbled characters. Fixed by:

```python
text.encode('gbk').decode('utf-8')
```

Example:
- Corrupted: `孝爷褋褨屑写械 邪锌锌邪覜`
- Recovered: `Түсімде аппақ`

## Solution

**Hybrid: Rule-based detection + ML fallback**

### Step 1 — Rule-based (high confidence)
| Condition | Label |
|-----------|-------|
| Text contains `ә`, `і`, `ң`, `ғ`, `ү`, `ұ`, `қ`, `ө`, `һ` | `kaz` |
| Cyrillic text contains `олар` or `дал` | `kaz` |
| Latin text contains ≥2 Kazakh words (`men`, `kandaj`, `durys`…) | `kaz` |

### Step 2 — ML (ambiguous cases)
- **Features:** TF-IDF with character 2–4 grams (`char_wb`)
- **Model:** Logistic Regression (C=5)
- **CV Macro F1:** 0.997 (5-fold, ML model alone; reproduce with `python solve.py --cv`)

### Why character n-grams?
Language identification is one of the easiest NLP tasks for character n-grams — each language has distinct letter patterns, scripts, and character combinations. No word-level features needed.

## Results

| Metric | Value |
|--------|-------|
| CV Macro F1 | 0.997 |

> **Known limitation:** The high CV score does not carry over to the test set, which contains significantly more Latin-script Kazakh than the training data. The rule-based Kazakh word list partially compensated but is not exhaustive. A better solution would use a pre-trained multilingual language detector (e.g., `lingua`, `fasttext LID`).

## Project Structure

```
.
├── data/                 # train.csv, test.csv
├── solve.py              # encoding fix + rules + TF-IDF/LogReg + prediction
├── solution.csv          # predictions for data/test.csv
├── tests/                # pytest suite
├── requirements.txt      # runtime dependencies
└── requirements-dev.txt  # + pytest, ruff
```

## How to Run

Requires Python 3.10+.

```bash
git clone <this-repo-url>
cd language_detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python solve.py
```

Options:

```bash
python solve.py --cv                                   # also print 5-fold CV macro F1
python solve.py --data-dir path/to/data --output path/to/solution.csv
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Lessons Learned

1. **Always check encoding first** — garbled training data gives garbage models
2. **Kazakh has two scripts** — Cyrillic and Latin; train data had almost no Latin Kazakh
3. **Rule-based beats ML** when the rule is 100% reliable (Kazakh-specific Unicode chars)

## License

Everything in this repository, including the dataset in `data/`, is released under the
[MIT License](LICENSE).
# Language-Detection
