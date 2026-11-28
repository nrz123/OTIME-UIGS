# Packaging verification

Executed locally in the available Linux CPU environment (Python 3.13.5; original direct dependency versions listed in `requirements-reproduction.txt`).

| Check | Observed result |
| --- | --- |
| Original Python files | 69/69 SHA-256 identical to source-only archive |
| Input reconstruction | 24/24 real-data CSVs byte-identical to the original archive, using authorized local copies of the three raw archives |
| Original automated tests | 28 passed (7.28 s in this environment) |
| Data-free synthetic smoke test | 200 warmup + 100 test; RMSE 0.9850481332; 100 exact checks; max weight error 3.89e-16; drift bound violation 0 |
| Real ML100K smoke test | 200 warmup + 100 test; RMSE 1.0990962099; 100 exact checks; max weight error 2.78e-16; drift bound violation 0 |
| Numerical plot generation | Both plots generated (PDF and PNG) from archived aggregate CSVs |

These are packaging checks, not a new formal experimental round. The shared environment has an unrelated pre-existing MoviePy/Pillow dependency conflict reported by `pip check`; neither library is required by the core code. A completely fresh dependency installation, Windows execution, GitHub Actions remote run and full paper-scale rerun have not been verified. The author must still confirm licensing, citation metadata, data-sharing terms and journal-specific requirements before publication.
