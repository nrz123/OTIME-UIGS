# Packaging and reproducibility verification

## Public repository snapshot checked

- Repository: https://github.com/nrz123/OTIME-UIGS
- Public branch: `main`
- Latest public commit checked: `7a6a8a581f86fe2dd62a00d2349cc37e185bcb16` (28 November 2026)
- GitHub Actions CPU-test workflow: successful for the checked public commit. That workflow runs dependency installation, `pip check`, `pytest`, and the synthetic smoke test; it does not run the full paper experiment suite.
- The remote repository has no GitHub Release yet. The two obsolete template files and the empty About settings remain to be removed/applied by the maintainer.

## Local checks for the source snapshot accompanying this manuscript update

- Python: 3.13.5, Linux x86-64, CPU environment
- `python -m pytest -q`: 31 passed in 7.57 s
- `python smoke_test.py`: passed; 100 exact retrieval checks, RMSE 0.985048, MAE 0.755715, maximum weight error 3.89e-16, drift-bound violation 0
- `python run_all.py --dry-run --skip-prepare --jobs 1`: 55 planned steps listed
- Default full launcher: 56 steps including data reconstruction
- `python paper_compare.py --results-root paper_results --out local_test/archive_check --archive-check`: all 177 displayed numeric cells in Tables 2--8 mapped to the archived reference tables; 123 non-timing cells matched at displayed precision and 54 timing cells were classified as hardware-dependent. This is a format/mapping check, not a rerun.
- Original Python files: 69/69 SHA-256 identical to the archived source-only package
- Reconstructed input CSVs: 24/24 were previously verified byte-identical to the archived inputs; this was not repeated in the current audit because raw source archives were not mounted in this workspace
- Full 56-step experiment chain: not rerun in this audit
- Windows full experiment execution: not verified

These are packaging and functional checks, not a new experimental round. The archived aggregate values in `paper_results/` remain reference data. A local rerun must be compared against them; do not substitute reference values for missing results. CPU timing differences across machines are descriptive only.

## Repository synchronization still required

Apply the documentation patch supplied with the manuscript update, remove `CITATION.cff.template` and `LICENSE-MIT.template.txt`, set the About description/topics, and confirm that the post-update GitHub Actions run passes. Only then create a versioned Release. Do not add a version or DOI to `CITATION.cff` until it exists.
