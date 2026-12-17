# TODO: lift the torch <2.16 cap

**Cap set 2026-12-17** (database's ruling; #2780 into batch-3/public, #2781 into main).

- **Why:** torch 2.16.0 reached PyPI on 2026-12-17 at 15:30Z, and its CPU build the PyTorch index
  the same day. `curated_transformers` `models/output.py:9` uses `@torch.jit.script` at import,
  which 2.16 no longer has. So `spacy.load("en_core_web_sm")` fails through
  `spacy_curated_transformers`' entry point (#2779's `test-integration-fast`: 2 collection errors in
  `tests/integration/providers/test_speaker_flow_integration.py`).
- **Where the cap is:** both torch bounds in `pyproject.toml` (`[ml]`, `[search]`), and the
  explicit CPU installs in `.github/workflows/python-app.yml`, `.github/workflows/nightly.yml`,
  `docker/api/Dockerfile` and `docker/pipeline/Dockerfile` (`'torch<2.16'`).
- **When to lift it:** when a curated-transformers release imports under torch 2.16 (no
  `torch.jit.script` at import). Then raise every bound above in one change, and run
  `test-integration-fast` and a pipeline image build on it.
