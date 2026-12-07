# DSAN 6000 Final Project: Banking77 fraud-intent alerts

Individual project, product-oriented. A small end-to-end pipeline that replays the Banking77 messages as a
simulated 14-day stream. It stores labeled and unlabeled messages in a Parquet "lake", flags fraud-related
messages with an MLlib model, and retrains the model only when the new version is not worse.

The big data steps use PySpark only. pandas is used only for small aggregated tables (≤ 14 rows) and plots.

- Results, numbers, runtimes and figures: **[RESULTS.md](RESULTS.md)**
- Earlier reports (not changed): [reports/eda_report.md](reports/eda_report.md), [reports/spark_progress_report.md](reports/spark_progress_report.md)

## How to run

Requirements: Java 17+, [uv](https://docs.astral.sh/uv/), and AWS credentials that can read
`s3://dsan6000-final/banking77/` (from `~/.aws/credentials`, environment variables or an instance role).
The `hadoop-aws` jar is downloaded by Spark on the first run.

```bash
uv sync           # installs pyspark 4.3.0, pandas, pyarrow, matplotlib into .venv
bash run_all.sh   # runs steps 1-4 in order (about 15 minutes on 2 vCPU / 7 GB)
```

`run_all.sh` deletes `out/` first, so each run starts from a fresh stream. It writes the step runtimes to
`results/runtimes.csv`. Spark runs in local mode with 4 GB driver memory (set in `src/common.py`).

## Files

| File | What it does |
|---|---|
| `src/common.py` | Spark session, fraud intent list, model pipeline, scoring and evaluation helpers |
| `src/01_make_stream.py` | Builds the simulated stream: timestamps, 70% hidden labels, one JSON file per day in `out/landing/` |
| `src/02_stream.py` | Structured Streaming job: lake writes, fraud scoring, daily retrain + model gate |
| `src/03_olap.py` | Spark SQL daily summary → `results/daily_summary.csv` |
| `src/04_figures.py` | Figures → `results/fig*.png` |
| `src/spark_run.py` | Earlier batch script from the progress report (CSV → Parquet → OLAP → classifier) |
| `src/eda.py`, `src/eda2.py` | pandas EDA from the EDA report |

`out/` (all Parquet, JSON and checkpoints) is git-ignored. Only code and the small `results/` tables and figures
are committed.
