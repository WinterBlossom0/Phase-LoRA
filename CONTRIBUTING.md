# Contributing

Thanks for helping. The most useful contributions are:

- **Bug reports**: something crashes or gives a wrong result.
- **Reproduction reports**: you reran a result from the README. Tell me your numbers, whether they match, your GPU and your library versions.
- **Fixes** to code or documentation.

The experiments behind the paper are finished. A change that would alter the reported numbers needs a rerun, so please open an issue first.

## Set up

```bash
uv sync --extra dev          # exact library versions from uv.lock
source .venv/bin/activate
python -m pytest             # CPU tests, under a minute
```

## Pull requests

- One change per pull request, with a short reason.
- Tests pass (`python -m pytest`). Add a test for a fixed bug.
- Follow the style of the code around your change.
- If you change training or scoring code (`src/phase_lora/`, `scripts/train_compare.py`, `scripts/score_test.py`), say whether the stored runs stay valid. Every result records a hash of the code that made it, and `code_versions.json` lists older code versions that still count as valid.

By contributing, you agree that your work is released under the [MIT License](LICENSE) and that you follow the [Code of Conduct](CODE_OF_CONDUCT.md).
