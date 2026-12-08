# RiskEmbed — ASD-STE100 Simplified Technical English

[English](README.md) · [Русский](README.ru.md)

## Purpose

RiskEmbed compares models that estimate credit default risk. The models use monthly statements from American Express. The data contains 5,531,451 statements for 458,913 customers. Each statement has 188 features.

The baseline model uses a set of summary values for each customer. A Transformer converts the customer's statements into a vector of numbers. This vector is an embedding. The experiment measures the change in model performance when LightGBM uses the embedding with the summary values.

## Results

| Model | Test Gini | AmEx metric |
| --- | ---: | ---: |
| LightGBM with summary values | 0.92295 | 0.79114 |
| LightGBM with summary values and CoLES/VICReg embeddings | 0.92363 | 0.79316 |
| Transformer after pretraining and supervised training | 0.91749 | 0.77666 |

The embeddings increased the test Gini by 0.00068. The paired bootstrap interval for this increase was +0.00017 to +0.00115. The experiment used one random seed. [Full results](reports/EXPERIMENT.md)

Each customer belongs to one group. The training group contains approximately 60% of the customers. The validation and test groups each contain approximately 20%. The experiment uses the validation group to select the model checkpoint. Previous experiments used the same test group. An evaluation of future performance requires data from a later period.

The source data contains only a sample of the customers who did not default. A bank must calibrate the scores before it can use them as default probabilities.

## Installation

Use macOS or Linux with uv. The project supports Python versions 3.11 through 3.13.

1. Open a terminal in the project directory.
2. Create the Python environment.

   ```bash
   uv venv --python 3.13 .venv
   ```

3. Install the project and the test tools.

   ```bash
   uv pip install --python .venv/bin/python -e ".[dev]"
   ```

4. Run the tests. The tests use artificial data.

   ```bash
   .venv/bin/python -m pytest
   ```

## Experiment

1. Get `train_labels.csv` from the competition data. [American Express data](https://www.kaggle.com/competitions/amex-default-prediction/data)
2. Get `train.parquet` from the dataset with integer codes. [Dataset from raddar](https://www.kaggle.com/datasets/raddar/amex-data-integer-dtypes-parquet-format)
3. Put the two files in `data/raw/amex/`.
4. Run the command for a small experiment.

   ```bash
   .venv/bin/python scripts/run_experiment.py --quick --force
   ```

5. Read `reports/EXPERIMENT_quick.md`.

The data check reads all statements. The small experiment uses a sample of customers for model training. For the full experiment, remove `--quick` from the command. The full experiment writes the results to `reports/EXPERIMENT.md`.

## Reference documents

These documents are in Russian.

- [Installation, Airflow and prediction](docs/SETUP.md)
- [Data source and file format](docs/DATASET.md)
- [Models and experiment stages](docs/ARCHITECTURE.md)
- [Results](docs/RESULTS.md)
- [Data leakage checks](docs/LEAKAGE_AUDIT.md)
- [Report with charts](project_overview.html). Open the local file in a browser.
