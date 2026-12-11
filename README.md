# Red Sox Player Data Platform

Collects, cleans and loads the 2025 regular season (games involving the Red Sox) into PostgreSQL, then fits a
logistic-regression model of whiff probability per swing, P(whiff | swing).

## Layout

| Path | Contents | Language |
|---|---|---|
| `src/redsox_pipeline/` | Reusable pipeline code (`collect`, `clean`, `quality`, `load`) and the ML package (`ml/`) | English |
| `sql/schema.sql` | Database schema (`raw`, `core`, `mart`, `etl`, `ml`) | English |
| `notebooks/01_collect_clean_load.ipynb` | Phase 1: collect / clean / load | English |
| `notebooks/02_logistic_regression_whiff.ipynb` | Phase 2: whiff model, factor analysis, validation, persistence | English |
| `reports/` | HTML reports rendered from notebook 02: `02_logistic_regression_whiff.html` (with code) and `02_logistic_regression_whiff_report.html` (business version, no code) | English |
| `docs/en/` | Written documentation: `workflow.md` (phase 1) and `ml_logistic_regression.md` (phase 2, model card) | English |
| `docs/zh/` | Chinese originals of the same documentation (their decision logs are authoritative), the original task prompts (`prompts/`) and older Chinese report renderings (`legacy_reports/`, not tracked) | Chinese |
| `tests/` | Unit tests (pytest) | English |

Chinese text lives only under `docs/zh/`. Code, notebooks, figures and HTML reports are English-only, and no code path
loads or switches to Chinese labels.

## How to run

```bash
# Prerequisites: Python 3.11 environment in .venv-py311, PostgreSQL reachable via DATABASE_URL in .env
# (optional local database: docker compose up -d)

# Phase 1: collect, clean and load
.venv-py311/Scripts/jupyter nbconvert --to notebook --execute notebooks/01_collect_clean_load.ipynb --inplace

# Phase 2: fit and validate the model, write ml.* tables and the joblib bundle
.venv-py311/Scripts/jupyter nbconvert --to notebook --execute notebooks/02_logistic_regression_whiff.ipynb --inplace

# Render the two HTML reports
.venv-py311/Scripts/jupyter nbconvert --to html notebooks/02_logistic_regression_whiff.ipynb --output-dir reports --output 02_logistic_regression_whiff
.venv-py311/Scripts/jupyter nbconvert --to html --no-input notebooks/02_logistic_regression_whiff.ipynb --output-dir reports --output 02_logistic_regression_whiff_report

# Tests (database integration tests need REDSOX_TEST_DATABASE_URL)
.venv-py311/python -m pytest -q
```

See `docs/en/workflow.md` and `docs/en/ml_logistic_regression.md` for the full pipeline description, decisions and
model card.
