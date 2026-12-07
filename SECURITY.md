# Security Policy

## Safe Checkpoint Format

Pre-trained weights distributed on GitHub Releases and Hugging Face Hub ship in **SafeTensors** (`.safetensors`) format to eliminate pickle deserialization risks.

- `src/checkpoint.py` reads `.safetensors` files directly without invoking `pickle`.
- `scripts/download_weights.py` verifies SHA-256 checksums before placing downloaded checkpoints into `checkpoints/`.
- Legacy `.pt` files default to `torch.load(..., weights_only=True)`. Unsafe pickle fallback (`weights_only=False`) is disabled unless explicitly enabled via `PINGSHUI_ALLOW_UNSAFE_PICKLE=1` for trusted local files.

## Web Server Hardening

- History mutations (`POST /api/history/{id}/favorite`, `DELETE /api/history/{id}`) require a non-empty `client_id` matching the record owner.
- Cross-origin requests (`CORS`) are disabled by default; set `CORS_ALLOW_ORIGINS` (comma-separated) only when serving a separate frontend origin.
- `X-Forwarded-For` headers are ignored for rate limiting unless `TRUST_PROXY=1` is explicitly set behind a trusted reverse proxy (e.g. Nginx/Caddy).

## Reporting a Vulnerability

Please open a private security advisory on GitHub or contact the repository maintainer before disclosing any vulnerability publicly.
