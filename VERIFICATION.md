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

These are packaging checks, not a new formal experimental round. The shared environment has an unrelated pre-existing MoviePy/Pillow dependency conflict reported by `pip check`; neither library is required by the core code. A completely fresh dependency installation, Windows execution, GitHub Actions remote run and full paper-scale rerun have not been verified. The author subsequently confirmed the MIT licensing choice, author metadata, applicable dataset terms and independent verification. The exact remote release and journal-specific requirements remain to be checked. This metadata-only update does not rerun experiments.

## One-command comparison update

The archive-only formatting check reconstructed all 177 displayed numeric cells of Tables 2–8 (including 54 timing-related cells) exactly from the archived aggregate CSVs. This validates the table mapping, not a new experimental round. Three added tests verify the archive mapping, deliberate changes to local metrics, missing-row rejection and explicit archive-only mode. The calendar and no-geometry dependency ordering was corrected, and every invocation uses a new isolated work directory. Original study/model Python files remain unchanged. Full execution of the 56-step suite and Windows operation have not been verified. CPU timing differences are descriptive only.

Observed in this update: **31/31 pytest tests passed** (7.82 s, Linux CPU). The isolated-workspace test verified all 24 actual prepared CSVs, restored metadata and validation tables, checked all three raw archive aliases, and confirmed that a stale result summary was not copied. The isolated copy also passed the three comparison tests. The full experiment chain was not rerun.
