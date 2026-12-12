# Contributing

- Python 3.10+, standard library only. Please don't add dependencies.
- Run the tests before opening a PR: `python -m unittest discover -s tests -q` and `python -m unittest scripts.test_run_local`.
- **Changing any task prompt, hidden test, or test count requires bumping `suite.SUITE_VERSION`.** Results are filtered by it, so old and new scores never mix.
- Never commit `config.json`, `models.json`, API keys, or `results/`, `tune/`, `runs/`.
- Adding a task: define the prompt and hidden tests in `tasks.py` (or `realworld.py`), register it in `suite.py`, add a reference solution under `tests/`, bump the suite version, and update the task table in `docs/spec.md` and the README.

Licensed under GPL-3.0; contributions are accepted under the same license.