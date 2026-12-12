# Contributing

Thank you for your interest in improving the **BMW Sales Prediction System**.

## Local Development Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Workflow

1. Create a feature branch from `main`.
2. Make focused changes with type hints and docstrings.
3. If training logic or model configurations changed, regenerate artifacts:
   ```bash
   python -m src.train
   ```
4. Verify linting, unit tests, and end-to-end health checks before opening a PR:
   ```bash
   ruff check .
   pytest -v
   python scripts/smoke_check.py
   ```
5. Keep committed artifacts under 25 MB per file and avoid committing `.env`, `.venv/`, or notebook outputs.
