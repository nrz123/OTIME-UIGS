# OTIME: A Unified Interaction Geometric Space for Streaming Recommendation

**Author:** RunZe Ning (Independent Researcher, Chizhou, Anhui, China)  
**Repository:** [https://github.com/nrz123/OTIME-UIGS](https://github.com/nrz123/OTIME-UIGS)  
**Manuscript status:** Author-approved submission candidate; not represented as submitted, accepted or published.

Research implementation accompanying the KAIS submission candidate. OTIME represents each user–item interaction as a point in a Unified Interaction Geometric Space (UIGS). A three-source geometric objective combines user and item residual profiles with rating residuals. A coupled temporal kernel modulates supervision and retrieval without introducing a time coordinate. Sparse influence retrieval and selective coordinate refresh reuse historical coordinates while new feedback updates the model.

The main demonstrated benefits are geometric fidelity on the two MovieLens tails under the stated reliable-pair protocol, exact sparse retrieval on the current cache, and maintenance savings relative to full remapping of the same architecture. The sparse Amazon stream does not establish the same geometric advantage. The work does not claim universal improvements in accuracy or runtime. Recent-method comparisons are independent causal rating adaptations, not official reproductions.

## Quick start (CPU)

Use 64-bit Python 3.13 (the archived environment is 3.13.5). Run from this directory, not from inside `otime/`. On Windows/PyCharm create a virtual environment and select its interpreter. Commands below work with the environment activated; alternatively use its Python executable directly.

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-reproduction.txt
python -m pip check
python -m pytest -q
python smoke_test.py
```

`smoke_test.py` generates a synthetic stream locally, runs the original `experiment.py`, and checks retrieval exactness. It does not require any external dataset. Outputs are written to `local_test/synthetic/`. Neither this synthetic test nor the unit tests constitute a rerun of the paper's experiments.

## One-command paper reproduction and verification

Install the CPU dependencies above and optional plotting dependencies. Obtain the three original archives legally and place them in `raw_datasets/` (see [DATA.md](DATA.md)). Run from the repository root:

```sh
python -m pip install -r requirements-figures.txt
python run_all.py --jobs 4
```

The launcher verifies the original code hashes, reconstructs and checks 24 input CSVs, runs tests and the original manuscript and archived supplementary study protocols in dependency order, computes statistics, plots the numerical figures, and exports manuscript-format tables. It stops on a failed command. The full suite is computationally intensive; `--jobs` controls parallel processes, not model settings. Use `--jobs 1` for lower resource usage. The original algorithms and study parameters remain unchanged.

If all three datasets have already been prepared using `prepare_reproduction.py`, use:

```sh
python run_all.py --skip-prepare --jobs 4
```

The raw archives are still needed for legacy scale experiments. `--skip-prepare` verifies and copies prepared CSVs and restores protocol metadata and validation settings into the new workspace. `--raw /absolute/path/to/raw_datasets` selects another raw directory. `--no-figures` omits plots, not comparisons. `--dry-run` prints the plan without running it. `--out /path/to/new/run` selects a new unused output directory (prefer short paths on Windows). The default is `local_test/all_<timestamp>/`.

### Manuscript-format outputs

Each invocation creates a separate workspace so old results cannot contaminate the new run. The archived references remain unchanged.

| Output under run directory | Contents |
| --- | --- |
| `work/` | Fresh detailed experiment results and per-event predictions (private) |
| `paper_comparison/reproduced/Table_02.csv` through `Table_08.csv` | Numerical tables with the manuscript's row order, headings, units and displayed precision |
| `paper_comparison/reference/` | Values transcribed from the reorganized KAIS manuscript |
| `paper_comparison/delta/` | Same-shaped tables of local minus manuscript values |
| `paper_comparison/cell_comparison.csv` | Reference, reproduced value, difference, column index and status for each numeric cell |
| `paper_comparison/tables.md` | Readable reproduced tables |
| `paper_comparison/summary.csv`, `README.md`, `report.json` | Summary and missing/extra aggregate row diagnostics |
| `paper_comparison/aggregate_reproduced/` | Original-schema aggregate CSVs generated locally |
| `paper_comparison/aggregate_comparison.csv` | Unrounded archived/local values joined by experiment identifiers |
| `paper_comparison/Table_01_protocol_reference.csv` | Experimental design (reference only) |
| `figures/` | Local numerical figures, if enabled |
| `*.log` | Individual command logs |

Tables 2–8 cover geometry fidelity, fixed-entity learning, maintenance, matched-tail rating/CPU results, unused real intervals, synthetic drift and real-cache scale. Manuscript comparisons use displayed precision; percent differences are percentage points. CPU timings and derived timing savings are labelled `timing_only`, not used as a scientific pass/fail criterion. Floating-point results can differ across operating systems and library versions. The unrounded aggregate comparison preserves differences. Matching rounded values is not statistical equivalence. Never publish the private `work/` directory or unreviewed generated outputs.

### Individual experiments and report-only mode

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for individual experiments. To regenerate the report from an already completed local experiment directory without retraining:

```sh
python paper_compare.py --results-root path/to/completed/work --out local_test/comparison_new
```

The report requires all primary table rows, refuses missing or duplicate required rows and never substitutes archived values for missing local outputs. An explicitly labelled archive-format check is available solely to test the mapping, not to claim new experimental results.

## Repository layout

| Path | Purpose |
| --- | --- |
| `otime/` | Encoder, sparse influence, index, memory, prediction heads, feedback training |
| `experiment.py`, `compare.py` | Single-model and study entry points |
| `run_all.py` | Isolated one-command reproduction and verification |
| `paper_compare.py`, `test_paper_compare.py` | Manuscript-format comparison and tests |
| `prepare_data.py`, `prepare_temporal.py` | Original preprocessing |
| `prepare_reproduction.py`, `protocol/` | Public-package reconstruction helper, input hashes, aggregate archived validation settings |
| `*_study.py`, `*_study/` | Original study implementations and statistical analysis |
| `test_otime.py`, `cross_study/test_recent.py` | Original automated tests |
| `paper_results/` | Archived aggregate and manuscript table references (not newly generated) |
| `plot_results.py` | Regenerate the two numerical plots from aggregate tables |
| `requirements-reproduction.txt` | Direct dependency versions recorded in the archived CPU environment |
| `requirements.txt` | Original minimum dependency ranges |

## Citation and licensing

The author is RunZe Ning. Use [CITATION.cff](CITATION.cff) for software citation. The author confirms that the latest code has been uploaded and is accessible to reviewers. The software is licensed under the [MIT License](LICENSE). Dataset terms and third-party dependency licenses remain separate. No release tag or archival DOI has been confirmed. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for remaining release and submission checks.
