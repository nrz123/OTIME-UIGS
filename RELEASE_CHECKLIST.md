# Release and submission checklist

## Confirmed by the author

- Sole author: RunZe Ning; corresponding author: loveguohj@gmail.com.
- Independent researcher, Chizhou, Anhui, China; no institutional affiliation.
- No funding; no competing interests; no acknowledgments.
- The author confirms originality, no concurrent submission, approval of the final manuscript, responsibility for the work, code-release rights, MIT licensing choice, applicable dataset/ethics/consent checks, and independent verification.
- No ORCID was provided. No DOI or release version is claimed.

## Remote GitHub state observed on 28 November 2026

- Repository is public and accessible: https://github.com/nrz123/OTIME-UIGS.
- GitHub Actions CPU tests passed for commit `7a6a8a581f86fe2dd62a00d2349cc37e185bcb16`.
- About description and topics are not yet configured.
- The remote repository still contains obsolete `CITATION.cff.template` and `LICENSE-MIT.template.txt` files.
- No GitHub Release or Zenodo DOI has been issued.

## Actions before public v1.0.0 release

1. Apply the accompanying README, citation, verification, and reproducibility updates to the remote `main` branch; update the workflow to the current Node 24-compatible `actions/checkout@v7` and `actions/setup-python@v7`.
2. Delete the two obsolete template files.
3. Set the About description and topics using `GITHUB_ABOUT_SETTINGS.md`.
4. Confirm the post-update GitHub Actions workflow passes.
5. Run the full 56-step reproduction protocol or clearly retain the documented limitation that it has not been fully rerun.
6. Review all aggregate-result redistribution rights, third-party notices, sensitive information, and `git status` before committing.
7. Only then create `v1.0.0`, update `CITATION.cff` with the released version, and optionally archive the release on Zenodo.
8. Update the manuscript Code availability statement with a version-specific link or DOI only after the release actually exists.

No submission or acceptance is claimed. The actual submission date remains to be entered in the cover letter.
