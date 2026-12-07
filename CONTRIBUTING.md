# Contributing to Pingshui-GPT

Contributions are welcome — including prosody rule improvements, new Song Ci cipai specs, inference speedups, evaluation scripts, and documentation fixes.

## Development Setup

```bash
git clone https://github.com/saudademjj/pingshui-gpt.git
cd pingshui-gpt
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests & Checks

Before opening a pull request, verify syntax and run the full unit test suite:

```bash
python -m py_compile src/*.py scripts/*.py examples/*.py
python -m unittest discover -s tests -p "test_*.py" -v
```

If you modify `scripts/render_rough_charts.py`, regenerate the SVGs and inspect them visually before committing:

```bash
python scripts/render_rough_charts.py
```

## Project Conventions

- **Backward compatibility**: Changes to `ModelConfig` (`src/config.py`) and `MiniGPT` (`src/model.py`) must remain 100% compatible with existing `v5`–`v12` checkpoints. New architectural flags should default to off (`False` / `0`).
- **SafeTensors only for releases**: Never commit model weights (`.safetensors`, `.pt`, `.pth`) or large generated corpora to git. Checkpoints are distributed exclusively via GitHub Releases and Hugging Face Hub with SHA-256 checksums.
- **No fabricated metrics**: Benchmark numbers in documentation and charts must come directly from checked-in JSON reports under `docs/`.
- **Keep dependencies minimal**: Core inference should stay runnable with PyTorch + standard library without heavy framework lock-in.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
