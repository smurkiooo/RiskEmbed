# RiskEmbed — credit default prediction from AmEx statements

[Русская версия](README.ru.md) · [ASD-STE100 Simplified Technical English](README.ste.md)

Do statement embeddings improve a LightGBM model that already has customer-level aggregates? RiskEmbed tests this on the American Express Default Prediction dataset, with 5,531,451 monthly statements, 458,913 customers and 188 features per statement.

## What the experiment found

| Model | Test Gini | AmEx metric |
| --- | ---: | ---: |
| LightGBM on customer aggregates | 0.92295 | 0.79114 |
| LightGBM on aggregates and CoLES/VICReg embeddings | 0.92363 | 0.79316 |
| Pretrained Transformer fine-tuned on default labels | 0.91749 | 0.77666 |

Adding embeddings produced a small Gini gain (+0.00068). The paired bootstrap interval across test customers was +0.00017 to +0.00115. Training used a single random seed. The full report includes the Transformer trained from scratch, embedding-only models and ablations. [Experiment tables](reports/EXPERIMENT.md)

The experiment splits customers from the official training set into training, validation and test groups (approximately 60/20/20). Vocabulary construction and pretraining use only training customers. Validation determines the model checkpoint. Earlier experiments used the same test customers, and evaluation on a future period requires later data. The competition sampled the negative class, so portfolio default probabilities require separate calibration.

## Run locally

From the repository root, use uv to install the project on macOS or Linux. Python 3.11–3.13 is supported. The tests use small artificial examples and can run before you download the dataset.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest
```

For the experiment, place the official `train_labels.csv` and raddar's integer-coded `train.parquet` in `data/raw/amex/`. The adapter expects the integer category codes and missing-value convention from that Parquet dataset. [Competition labels](https://www.kaggle.com/competitions/amex-default-prediction/data) · [Integer-coded statements](https://www.kaggle.com/datasets/raddar/amex-data-integer-dtypes-parquet-format)

```bash
.venv/bin/python scripts/run_experiment.py --quick --force
```

The quick run audits the full input, trains on a customer sample and writes `reports/EXPERIMENT_quick.md`. Remove `--quick` to run the full experiment and generate `reports/EXPERIMENT.md`.

## Documentation

The detailed guides and reports are in Russian.

| Topic | Where to look |
| --- | --- |
| Installation, Airflow and inference | [Setup guide](docs/SETUP.md) |
| Statement schema, missing values and provenance | [Dataset audit](docs/DATASET.md) |
| DuckDB aggregates, causal Transformer and embedding analysis | [Architecture](docs/ARCHITECTURE.md) |
| Metric interpretation and validation limits | [Results](docs/RESULTS.md) · [Leakage audit](docs/LEAKAGE_AUDIT.md) |
| Learning curves and interactive comparisons | [Offline HTML report](project_overview.html) — download and open in a browser |
