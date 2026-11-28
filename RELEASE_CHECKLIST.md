# Before public release

This is a prepared public repository candidate, not a released or journal-approved artifact.

- Confirm software copyright and third-party notices; choose the license with the rights holders. The MIT template does not grant rights. Rename the completed template to `LICENSE` only after authorization.
- Complete author names and approved author order in `CITATION.cff.template`, rename to `CITATION.cff`, and check it. Add only confirmed version, repository URL and DOI; do not invent a DOI or publication record.
- Confirm whether the target journal requires anonymous review access. If required, do not expose identity or commit history prematurely.
- Verify dataset terms and whether the selected aggregate tables may be redistributed. No raw or row-level interaction data is needed in the public repo.
- Review the code and metadata for sensitive information and check `git status` before committing. Keep `raw_datasets`, `data`, `results`, generated study CSV/JSON and local environments out of Git.
- Run `python -m pytest -q`, `python smoke_test.py`, then reconstruct authorized real data and rerun the desired studies. Commit only the reviewed public files.
- Create a GitHub repository, initially private if review or ownership is unresolved. After approval, publish the appropriate version (e.g. tag `v1.0.0`) and optionally archive that release through Zenodo. Add the confirmed persistent link to the manuscript and supplementary material; do not alter research results.
- Review the final code availability and AI-assistance declarations. The GitHub workflow is supplied but has not yet run on GitHub.
