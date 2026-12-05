# Contributing

Thanks for your interest! Issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .
pytest
```

Both run automatically in CI on every pull request.

## Guidelines

- Keep changes focused: one idea per pull request.
- If you change the rules or the model, include the output of `python solve.py --cv` in the PR
  description and update the results table in `README.md`.
- Adding Kazakh words to `KAZ_LATIN_WORDS`? Make sure they aren't also common English words,
  and add a test case in `tests/test_solve.py`.
- Keep results reproducible: use a fixed `random_state` for anything stochastic.

## Ideas

- Better coverage of Latin-script Kazakh (the biggest known weakness)
- Compare against pre-trained language identifiers such as `lingua` or fastText LID
- Evaluate the full hybrid (rules + model), not only the model, in cross-validation
