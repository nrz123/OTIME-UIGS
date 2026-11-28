# Dataset acquisition and provenance

Obtain the original files from the providers and review their terms before downloading, using, or sharing them. Do not commit original archives, derived rating records, or per-event predictions to this repository.

| Dataset | Provider | Expected local filename |
| --- | --- | --- |
| MovieLens-100K | [GroupLens dataset page](https://grouplens.org/datasets/movielens/100k/) | `ml-100k.zip` |
| MovieLens-1M | [GroupLens dataset page](https://grouplens.org/datasets/movielens/1m/) | `ml-1m.zip` |
| Amazon Reviews 2023, All Beauty | [McAuley Lab project](https://amazon-reviews-2023.github.io/) / [Hugging Face dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) | `All_Beauty.jsonl.gz` |

Use the original compressed review file for All Beauty, not a different export or metadata-only archive. Exact SHA-256 and archived row counts are in `protocol/data_manifest.json`. Different archive containers may have different hashes; do not bypass verification for a claimed exact reproduction. The original archive filenames with numeric suffixes are also accepted by the preparation utility.

```sh
python prepare_reproduction.py --raw /absolute/path/to/raw_datasets
```

The helper reconstructs the archived chronological/sampled inputs from the raw records and validates exact CSV bytes (LF line endings). The manifest contains only hashes and row counts. The metadata contains sampling parameters, offsets, source hashes and aggregate counts; no row-level user or item records. The archived validation tables contain method parameters and aggregate scores, not predictions.

Older original launchers using `--raw` expect specific local aliases: `ml-100k(1).zip`, `ml-100k(2).zip`, `ml-1m.zip`, `ml-1m(1).zip`, `All_Beauty.jsonl.gz`, `All_Beauty.jsonl(1).gz`. Create local copies/aliases only if running those legacy preprocessors or `scale`; the new helper needs just one copy of each archive. Since `compare.py` switches the working directory to the child script, pass absolute raw-data paths to its subcommands.

Custom data for `experiment.py`: CSV header `user_id,item_id,rating,timestamp`, integer ratings 1–5. Use Unix seconds, numeric days or a parseable date as supported by `otime/data.py`. The loader sorts chronologically; the warmup must be shorter than the stream. Custom results are not paper results.

## Dataset citation

The Amazon Reviews 2023 project currently lists the 2024 arXiv preprint below as its recommended citation. The manuscript cites the peer-reviewed ACL 2026 publication (with DOI) together with the official dataset repository. Please cite the dataset source when using the All Beauty category:

> Hou Y, Li J, He Z, Yan A, Chen X, McAuley J (2024). Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952. https://arxiv.org/abs/2403.03952

> Hou Y, Li J, Fu X, He Z, Yan A, Chen X, McAuley J (2026). Bridging Language and Items for Retrieval and Recommendation: Benchmarking LLMs as Semantic Encoders. Proceedings of ACL 2026, pp. 3251–3265. https://doi.org/10.18653/v1/2026.acl-long.147

See the [official Amazon Reviews 2023 citation instructions](https://amazon-reviews-2023.github.io/).
