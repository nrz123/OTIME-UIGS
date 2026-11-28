# OTIME: A Unified Interaction Geometric Space for Streaming Recommendation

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

## Reproduce the experiments

1. Obtain the datasets legally from their original providers (see [DATA.md](DATA.md)). No raw dataset, real interaction CSV, per-event predictions or checkpoints are included in this repository.
2. Put the three original archives in a local directory, e.g. `raw_datasets/`. Run:

```sh
python prepare_reproduction.py --raw raw_datasets
```

The preparation utility verifies the original archive hashes, reconstructs the 24 archived real-data input CSVs with their original selection protocols/offsets, checks their SHA-256 hashes, and restores only the aggregate validation tables required by the historical comparison scripts. It refuses mismatched inputs. Use `--name ML100K` to prepare only the first dataset.

3. Run a small real-data verification (after ML100K preparation):

```sh
python smoke_test.py --real
```

4. Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the primary comparisons, longitudinal experiments, statistical summaries and additional pilots. `python compare.py --help` lists the original entry points. Use a separate working copy for experiments; original scripts write results to fixed paths.

## Repository layout

| Path | Purpose |
| --- | --- |
| `otime/` | Encoder, sparse influence, index, memory, prediction heads, feedback training |
| `experiment.py`, `compare.py` | Single-model and study entry points |
| `prepare_data.py`, `prepare_temporal.py` | Original preprocessing |
| `prepare_reproduction.py`, `protocol/` | Public-package reconstruction helper, input hashes, aggregate archived validation settings |
| `*_study.py`, `*_study/` | Original study implementations and statistical analysis |
| `test_otime.py`, `cross_study/test_recent.py` | Original automated tests |
| `paper_results/` | Selected archived aggregate tables (not newly generated) |
| `plot_results.py` | Regenerate the two numerical plots from aggregate tables |
| `requirements-reproduction.txt` | Direct dependency versions recorded in the archived CPU environment |
| `requirements.txt` | Original minimum dependency ranges |

## Citation and licensing

The manuscript is a submission candidate, not an accepted or published article. Author names, the repository URL, software version tag, and any archive DOI must be confirmed by the authors before public release. `CITATION.cff.template` is a draft, not a completed citation. `LICENSE-MIT.template.txt` is a suggested license only; no new licensing grant is made by this package. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md). Dataset terms remain separate from any software license.
