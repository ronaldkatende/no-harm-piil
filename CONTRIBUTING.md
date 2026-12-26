# Contributing

This repository is research software. Contributions should preserve three principles:

1. **Reproducibility**: every experiment must expose a seed and write machine-readable tables.
2. **No-harm logic**: a candidate replaces the reference only with a certificate from `noharm_piil.audit`.
3. **Scientific-computing discipline**: report residuals, stability diagnostics, and failure modes.

Before opening a pull request, run:

```bash
python -m pytest -q
```
