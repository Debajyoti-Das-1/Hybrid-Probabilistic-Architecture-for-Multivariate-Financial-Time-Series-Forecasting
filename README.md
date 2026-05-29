# Final Project 01

This repository contains a Python-based financial forecasting and evaluation project. It includes data preparation, model training, evaluation, and utilities for running tiered experiments.

## Repository Structure

- `configs/` — configuration files for experiments
- `data/raw/` — raw input datasets (CSV files)
- `outputs/` — generated artifacts, including model checkpoints, logs, figures, and results
- `scripts/` — helper scripts such as data download utilities
- `src/` — project source code, including data processing, models, training, evaluation, and explainability modules
- `tests/` — unit tests for preprocessing, encoders, fusion, and related components
- `project_env/` — local Python environment (ignored by Git)
- `requirements.txt` — Python package dependencies
- `run_*.py` — experiment entry points for tiered tasks, grid search, ablations, and walk-forward evaluation

## Getting Started

1. Clone this repository.
2. Create a fresh Python environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Run a task or training script.

```bash
python run_tier3.py
```

## Important Notes

- `project_env/` is a local environment directory and is excluded from version control.
- Generated outputs, checkpoints, logs, figures, and results are excluded by `.gitignore`.
- If you add large datasets, consider keeping them outside the repository or using a separate data storage system.

## Recommended GitHub Setup

- Initialize the repository with `git init`
- Add the `.gitignore` and `README.md`
- Commit initial project files
- Push to GitHub with a remote repository

```bash
git init
git add .
git commit -m "Initial project import"
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Contact

For questions or updates, use the repository issue tracker or contact the project owner.
