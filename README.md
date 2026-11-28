# OTIME: A Unified Interaction Geometric Space for Streaming Recommendation

[![CPU tests](https://github.com/nrz123/OTIME-UIGS/actions/workflows/tests.yml/badge.svg)](https://github.com/nrz123/OTIME-UIGS/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** RunZe Ning (Independent Researcher, Chizhou, Anhui, China)  
**Repository:** https://github.com/nrz123/OTIME-UIGS  
**Manuscript status:** Author-approved submission candidate; not represented as submitted, accepted, or published.

OTIME represents each user--item interaction as a point in a Unified Interaction Geometric Space (UIGS). A three-source geometric objective combines user and item residual profiles with rating residuals. A coupled temporal kernel modulates supervision and retrieval without introducing a time coordinate. Sparse influence retrieval and selective coordinate refresh reuse historical coordinates while new feedback updates the model.

The main demonstrated benefits are geometric fidelity on the two MovieLens tails under the stated reliable-pair protocol, exact sparse retrieval on the current cache, and maintenance savings relative to full remapping of the same architecture. The sparse Amazon stream does not establish the same geometric advantage. The work does not claim universal improvements in accuracy or runtime. Recent-method comparisons are independent causal rating adaptations, not official reproductions.

## Quick start (CPU)

Use 64-bit Python 3.13 (the archived environment is Python 3.13.5). Run from this directory, not from inside `otime/`. On Windows/PyCharm, create a virtual environment and select its interpreter. Commands below work with the environment activated; alternatively use its Python executable directly.

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reproduction.txt
python -m pip check
python -m pytest -q
python smoke_test.py
```

`smoke_test.py` generates a synthetic stream locally, runs `experiment.py`, and checks retrieval exactness. It does not require external datasets. Its output is written to `local_test/synthetic/`. Neither this synthetic test nor the unit tests constitutes a rerun of the paper's experiments.

## One-command paper reproduction and verification

Obtain the three original archives lawfully and place them in `raw_datasets/` (see [DATA.md](DATA.md)). Install optional plotting dependencies and run from the repository root:

```bash
python -m pip install -r requirements-figures.txt
python run_all.py --jobs 1
```

The default launcher first reconstructs and verifies 24 input CSVs, then runs the scheduled study protocols in dependency order, computes statistics, generates figures, and exports manuscript-format tables. The full suite is computationally intensive. `--jobs` controls parallel processes, not model settings. Use `--jobs 1` for lower resource usage.

If the input CSVs have already been prepared, use:

```bash
python run_all.py --skip-prepare --jobs 1
```

The original raw archives are still required for legacy scale experiments. `--raw /absolute/path/to/raw_datasets` selects another raw directory. `--no-figures` omits plots, not comparisons. `--dry-run` prints the plan without running it. `--out /path/to/new/run` selects a new unused output directory; the default is `local_test/all_<timestamp>/`.

### Manuscript-format outputs

Each invocation creates a separate workspace so old results cannot contaminate a new run. Archived reference values remain unchanged.

| Output under run directory | Contents |
| --- | --- |
| `work/` | Fresh detailed experiment results and per-event predictions (private; do not upload) |
| `paper_comparison/reproduced/Table_02.csv` through `Table_08.csv` | Numerical tables with the manuscript's row order, headings, units, and displayed precision |
| `paper_comparison/reference/` | Values transcribed from the reorganized manuscript |
| `paper_comparison/delta/` | Same-shaped tables of local minus manuscript values |
| `paper_comparison/cell_comparison.csv` | Reference, reproduced value, difference, column index, and status for each numeric cell |
| `paper_comparison/tables.md` | Readable reproduced tables |
| `paper_comparison/summary.csv`, `README.md`, `report.json` | Summary and missing/extra aggregate-row diagnostics |
| `paper_comparison/aggregate_reproduced/` | Original-schema aggregate CSVs generated locally |
| `paper_comparison/aggregate_comparison.csv` | Unrounded archived/local values joined by experiment identifiers |
| `paper_comparison/Table_01_protocol_reference.csv` | Experimental design reference only |
| `figures/` | Locally generated numerical figures, if enabled |
| `*.log` | Individual command logs |

Tables 2--8 cover geometry fidelity, fixed-entity learning, maintenance, matched-tail rating/CPU results, unused real intervals, synthetic drift, and real-cache scale. CPU timing is hardware-dependent and is labelled `timing_only`; it is not a scientific pass/fail criterion. Matching rounded values is not statistical equivalence. Never publish the private `work/` directory or unreviewed generated outputs.

To regenerate the report from an already completed local run without retraining:

```bash
python paper_compare.py --results-root path/to/completed/work --out local_test/comparison_new
```

The report requires all primary table rows, rejects missing or duplicate required rows, and never substitutes archived values for missing local outputs. An explicitly labelled archive-format check tests table mapping only; it is not a rerun. Run it with `python paper_compare.py --results-root paper_results --out local_test/archive_check --archive-check`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `otime/` | Encoder, sparse influence, index, memory, prediction heads, and feedback training |
| `experiment.py`, `compare.py` | Single-model and study entry points |
| `run_all.py` | Isolated one-command reproduction and verification |
| `paper_compare.py`, `test_paper_compare.py` | Manuscript-format comparison and tests |
| `prepare_reproduction.py`, `protocol/` | Public-package reconstruction helper, input hashes, and archived aggregate validation settings |
| `*_study.py`, `*_study/` | Study implementations and statistical analysis |
| `test_otime.py`, `cross_study/test_recent.py` | Automated tests |
| `paper_results/` | Selected aggregate results and manuscript table references; not new experiments |

## Citation and licensing

The sole author is RunZe Ning. Use [CITATION.cff](CITATION.cff) for software citation and follow the dataset citation guidance in [DATA.md](DATA.md). The source code is distributed under the [MIT License](LICENSE). Dataset terms and third-party dependency licenses remain separate. As of 28 November 2026, no versioned GitHub Release or archival DOI has been issued; do not cite an unissued tag or DOI. The repository's About description and topics are provided separately in `GITHUB_ABOUT_SETTINGS.md` for the maintainer to apply in GitHub's web interface.
