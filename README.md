# Geneva building-permit classification

Every building-permit application in Geneva is listed in a public register (SITG) with a short French
description, such as "construction d'une villa". This project classifies these descriptions into the
register's eight types of operation, using only the text.

It compares a majority baseline, TF-IDF with a linear SVM, and the French transformer CamemBERTav2.
All choices were made on the validation years, and the 2013 test set was scored only once at the end.
A planned extension will test whether labels proposed by a large language model can make the
unlabelled recent records useful for training.

## Quick start

```sh
uv sync
uv run permits data fetch
uv run permits data preprocess
uv run permits train majority
uv run permits train linearsvc A
uv run permits train linearsvc B
uv run permits train curves
uv run permits train camembert pilot
uv run permits train camembert main
uv run permits train camembert curves
uv run permits evaluate test
```

To classify a new description:

```sh
uv run permits predict "construction d'une villa individuelle avec garage"
```

To browse all stored runs:

```sh
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Data

![Usable descriptions per filing year, by label status](results/figures/label_availability_over_time.png)

Most descriptions filed up to 2013 have a label, later ones mostly do not. The data are therefore split
by filing year:

| Partition | Years | Records |
|---|---|---|
| Training | up to 2010 | 30,782 |
| Validation | 2011 and 2012 | 2,794 |
| Test | 2013 | 1,320 |

Records from 2014 onwards are kept for the extension. No dossier appears in two partitions, and no
description from the training set appears again in validation or test. The full data audit is in
`notebooks/01_data_exploration.ipynb`.

## Results

![Validation macro-F1 against training size](results/figures/learning_curves.png)

On validation, CamemBERTav2 is 3 to 4 points of macro-F1 ahead of the SVM at every training size,
with 0.703 against 0.661 on the full training set.

![Validation macro-F1 per epoch of the nine main CamemBERTav2 runs](results/figures/camembert_epochs.png)

Each CamemBERTav2 run trains for ten epochs and keeps its best epoch (the dots). Without class
weighting, the runs peak at epochs 1, 3 and 5. With weighting, they peak later and lower. No
weighting gave the highest validation score and was selected.

![Test scores with 95% bootstrap intervals](results/figures/test_intervals.png)

On the 2013 test set, CamemBERTav2 reaches a macro-F1 of 0.672 against 0.617 for the selected SVM.
The difference is 5.5 points, with a 95% interval from 2.6 to 8.3 points. Lemmatisation and class
weighting made no measurable difference to the SVM. Both models find changes of use (AFF, only 12
test records) hardest, and they share the same largest errors: minor constructions confused with
renovations and with public works. The details are in `notebooks/03_validation_results.ipynb` and
`notebooks/04_test_results.ipynb`.

## Settings and sources

| Setting | Value | Source |
|---|---|---|
| LinearSVC C grid | 2^-5, 2^-3, …, 2^15 | Hsu, Chang & Lin (2003), *A Practical Guide to Support Vector Classification*, §3.2 |
| Epochs | 10, keeping the best validation epoch | He, Gao & Chen (2023), DeBERTaV3, Table 11 |
| AdamW | betas (0.9, 0.999), epsilon 1e-6, weight decay 0.01, gradient clipping 1.0 | DeBERTaV3, Table 11 |
| Batch size | 32 | Antoun et al. (2024), CamemBERT 2.0, Table 7 |
| Warmup | 10% of the steps, then linear decay | CamemBERT 2.0, Table 7 |
| Pilot learning rates | 3e-5, 5e-5, 7e-5, of which 3e-5 was kept | CamemBERT 2.0, Table 7 |
| Bootstrap | 2,000 resamples drawn by dossier, 95% percentile intervals | Efron & Tibshirani (1993), *An Introduction to the Bootstrap* |
| Paired bootstrap | both models scored on the same resamples | Berg-Kirkpatrick, Burkett & Klein (2012) |
| Class weights | none, medium (square root of full), full (every class the same total weight) | King & Zeng (2001), Mahajan et al. (2018) |

## Good to know

- Every setting is in `config.yaml` and was fixed before the test. A few keys are reserved for the
  extension and are not read by the code yet.
- All runs are stored in `mlruns/`. Each CamemBERTav2 run records a fingerprint of its settings, the
  model version and its data, and a step is only skipped when a finished run with the same
  fingerprint exists. The 18 CamemBERTav2 runs of the selection and learning curves are older than
  the fingerprint, which was added to them on 7 November 2026 from the unchanged settings and data.
- `permits predict` uses the unweighted seed-13 model, the run with the highest validation macro-F1
  (0.714).
- `permits data verify` checks the downloaded archive against its stored checksum.
- CamemBERTav2 ran on one NVIDIA GeForce RTX 2070 (8 GB), about 18 minutes per run and four hours in
  total. The SVM grids take about half an hour on a CPU.

## Checks

The same checks run in CI and in the pre-push hook (`git config core.hooksPath .githooks`):

```sh
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

## Data source

Source : Portail des données SITG (État de Genève), téléchargé en date du 27.09.2026.
Use of the data is subject to SITG's conditions of use, which ship inside the archive under
`DOC/`.
