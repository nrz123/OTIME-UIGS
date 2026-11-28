# Release and submission checklist

## Confirmed by the author

- Sole author: RunZe Ning; repository: https://github.com/nrz123/OTIME-UIGS. The author confirms that the latest code is uploaded and accessible to reviewers.
- Rights to release the software and the MIT license choice are confirmed. See `LICENSE`. Dataset and third-party dependency terms remain separate.
- Applicable data use, ethics and consent requirements have been checked and satisfied by the author. No raw or row-level interaction data is included in this package.
- The author confirms independent verification of the implementation, experimental results, references and manuscript, and approves submission to KAIS.

## Remaining checks

- Apply the updated metadata and `LICENSE` to the remote repository; delete `LICENSE-MIT.template.txt`. This package does not itself push changes to GitHub.
- Verify reviewer access, the exact commit associated with the manuscript, and any journal-specific anonymous review requirements. Add a release tag or archival DOI only when actually issued. No ORCID was provided.
- Review aggregate result redistribution permissions, third-party notices, sensitive information and `git status` before committing. Keep `raw_datasets`, `data`, `results`, generated study CSV/JSON and local environments out of Git.
- Run `python -m pytest -q`, `python smoke_test.py`, and follow `REPRODUCIBILITY.md` for full reproduction. GitHub Actions and a new full experiment-chain run have not been independently verified in this update.
- Confirm current journal formatting, editable source requirements, and the actual submission date before uploading. No submission or acceptance is claimed.
