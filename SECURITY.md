# Security Policy

## Safe Checkpoint Format

Pre-trained weights distributed on GitHub Releases and Hugging Face Hub ship in **SafeTensors** (`.safetensors`) format to eliminate pickle deserialization risks.

- `src/checkpoint.py` reads `.safetensors` files directly without invoking `pickle`.
- `scripts/download_weights.py` verifies SHA-256 checksums before placing downloaded checkpoints into `checkpoints/`.
- Legacy `.pt` files remain supported for local training checkpoints, but should only be loaded from trusted sources.

## Reporting a Vulnerability

Please open a private security advisory on GitHub or contact the repository maintainer before disclosing any vulnerability publicly.
