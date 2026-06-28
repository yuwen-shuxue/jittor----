# Open-Source Release Checklist

- [x] Core source code included under `code/src`.
- [x] Minimal final training and inference configs included under `code/configs`.
- [x] Final checkpoint included as `checkpoints/seed2_ep87.pkl`.
- [x] Official datasets excluded.
- [x] Local caches, `experiment_runs`, generated submissions, and archives excluded by `.gitignore`.
- [ ] Add `report.pdf` exported from Overleaf to the repository root.
- [ ] Replace or update this README if the competition-provided README is more complete.
- [ ] Add a license if the competition requires a specific open-source license.

Before pushing, run:

```bash
git status --ignored
find . -type f -size +100M -print
```

No dataset directory, cache directory, generated submission zip, or experiment log should appear in staged files.
