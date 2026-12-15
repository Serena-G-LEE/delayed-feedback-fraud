# delayed-feedback-fraud

**Do delayed-label corrections still work when fraud drifts?**

Fraud labels arrive late: a chargeback is confirmed days or weeks after the transaction.
A model trained today therefore sees recent frauds as legitimate transactions — *fake
negatives* — and those are exactly the cases it is supposed to catch. This repository is a
controlled benchmark of that problem. It puts a simulated confirmation delay on real,
time-stamped fraud data, evaluates every model on the *next* window with labels that are
eventually known, and scores six label treatments against the delay-free upper bound.

```
event time ─────────────────────────────────────────────────────────────▶
                   │ cutoff τ (train here)        │ test window (score here)
  positive, delay 0 ─── label visible at τ ✓
  positive, delay 5 d ─── still labelled 0 at τ  ✗  ← fake negative
  positive, never ────── always labelled 0       ✗  ← permanent label noise
```

## What is compared

| Method | Labels used | What it tests |
| --- | --- | --- |
| `oracle` | ground truth | delay-free upper bound (not deployable) |
| `naive` | observed labels as-is | the status quo: fake negatives treated as negatives |
| `waiting_window` | observed labels of rows older than `W` days | label completeness bought with recency |
| `importance_weighted` | observed labels, positives weighted `1/s(age)` | inverse-probability-of-observation weighting |
| `fake_negative_reweighted` | observed labels, negatives weighted `1−q(age)` | model-free fake-negative correction from the delay curve |
| `soft_label_em` | observed labels, EM soft targets | Chapelle-style iterative delayed-feedback correction |

`s(age) = P(delay ≤ age)` is the label maturity curve, `q` the posterior probability that an
observed negative is a hidden positive. The two corrections estimate the curve from
confirmed positives in the training window (`delay_cdf: empirical`) or use the simulated
one (`delay_cdf: oracle`). Models: LightGBM, XGBoost, and optionally logistic regression.
Metrics: PR-AUC, ROC-AUC, recall at 1 % / 5 % FPR, Brier, ECE, and per-feature PSI drift.

## Datasets

Both are downloaded without an account, and their digests, row counts and class balances
are verified on every load (`docs/DATA.md` has the measured facts and licences).

| Dataset | Rows | Positives | Time span | Licence |
| --- | --- | --- | --- | --- |
| `paysim` — mobile-money transactions | 6,362,620 | 8,213 (0.129 %) | 743 hourly steps ≈ 31 days | CC BY-SA 4.0 |
| `ulb_creditcard` — European card fraud | 283,726 (after de-dup) | 473 (0.167 %) | 48 hours | public (OpenML 1597) |

Feedzai BAF and the Sparkov/Kaggle dataset would fit better (months of drift) but need a
Kaggle login — BAF is also CC BY-NC-SA — so they are documented as optional manual
datasets and no result depends on them.

## Results (details in [`docs/RESULTS.md`](docs/RESULTS.md))

ULB credit card, 4 temporal cutoffs, mean over cutoffs:

| method | PR-AUC (LightGBM) | PR-AUC (XGBoost) | oracle gap recovered (XGBoost) |
| --- | --- | --- | --- |
| `oracle` | 0.788 | 0.800 | 100 % (bound) |
| `naive` | 0.764 | 0.755 | — |
| `waiting_window` | 0.753 | 0.753 | −6 % |
| `importance_weighted` | 0.763 | **0.775** | **+43 %** |
| `fake_negative_reweighted` | **0.767** | 0.773 | **+38 %** |
| `soft_label_em` | 0.760 | 0.756 | +2 % |

The simulated delay freezes 12–26 % of training positives as `0`. On real card data the
delay costs 0.024–0.045 PR-AUC, and the delay-curve corrections recover 12–43 % of that
gap while a plain waiting window loses recency and lands below naive. On PaySim the task
is saturated (PR-AUC ≈ 0.999 for every method, because fraud is recoverable from balance
deltas), and there the delay shows up in **calibration** instead: naive ECE is 3.6× the
oracle's, and `waiting_window`/`soft_label_em` reduce it. Windows hold 50–400 positives, so
differences below ~0.04 PR-AUC are within one standard deviation across cutoffs — the
repository reports the standard deviation for that reason.

## Quick start

Windows PowerShell:

```powershell
git clone https://github.com/Serena-G-LEE/delayed-feedback-fraud.git
cd delayed-feedback-fraud
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts\download_data.py --data-dir data\raw      # ~640 MB, SHA-256 verified
python run_experiment.py --config configs\smoke.yaml     # ~1 min end-to-end check
python run_experiment.py --config configs\ulb.yaml --models lightgbm
python -m pytest
```

Linux / macOS is the same with `source .venv/bin/activate` and forward slashes. `pytest`
works from the clone without installing the package (`pythonpath = ["src"]` in
`pyproject.toml`); `pip install -e ".[dev]"` is optional and gives you the
`delayed-feedback-fraud` command.

If LightGBM fails to import on Linux with `OSError: libgomp.so.1`, install the GNU OpenMP
runtime (`sudo apt-get install libgomp1` or the equivalent for your distribution). Windows
and macOS wheels bundle it.

The memory hint between cutoffs (`malloc_trim`) is a glibc call. It is attempted only where
it can exist and skipped on Windows, where the module would otherwise hit
`ctypes.CDLL(None)` and raise `TypeError`; `release_memory()` never raises, so the hint can
not end a run on any platform.

Useful flags:

```text
--config configs/paysim.yaml     experiment definition
--models lightgbm,xgboost        restrict backends
--methods oracle,naive           restrict methods (must be enabled in the config)
--cutoffs 2                      override the number of cutoffs
--data-dir data/raw              where the datasets live
--output-dir results             where the CSVs are written
--download                       fetch missing datasets first
--check-data                     verify the downloaded files and exit
--set split.n_cutoffs=2          override any config value (repeatable)
--quiet                          print only the final summary
```

Results land in `results/<dataset>/`: `summary_metrics.csv` (one row per cutoff × model ×
method), `aggregate.csv` (mean ± sd over cutoffs), `label_observation.csv` (fake-negative
rate and label maturity per cutoff), `drift.csv` (fraud rate and PSI per feature),
`run_metadata.json` (resolved config, dataset digest, package versions, git commit).

If a machine cannot finish the matrix in one go, split it and merge:

```bash
python run_experiment.py --config configs/paysim.yaml --models lightgbm --output-dir results/chunks/a
python run_experiment.py --config configs/paysim.yaml --models xgboost  --output-dir results/chunks/b
python scripts/merge_results.py --dataset paysim --inputs results/chunks/a results/chunks/b --out results
```

## Repository layout

```
run_experiment.py              entry point (works without installing the package)
configs/                       base.yaml + paysim.yaml, ulb.yaml, smoke.yaml
docs/DESIGN.md                 protocol, formal setup, methods, what to expect
docs/DATA.md                   measured dataset facts, licences, optional datasets
docs/RESULTS.md                the numbers, tables and their interpretation
scripts/download_data.py       download + SHA-256 verification
scripts/merge_results.py       merge split runs
src/delayed_feedback_fraud/
  data/       registry, download, loaders (frame + streaming matrix), schema, temporal split
  simulation/ delay distribution and survival curves, observed labels at a cutoff
  methods/    the six label treatments
  models/     LightGBM / XGBoost / logistic regression adapters (hard and soft targets)
  evaluation/ metrics, PSI drift, CSV writers
  pipeline.py experiment loop        cli.py  argparse front end
tests/        127 tests, synthetic fixtures in the real dataset schemas + real-data tests
```

## Testing and verification

* `pytest` runs 127 tests: schema guards (renamed column, unsorted time, leaky column,
  NaT labels, non-finite features), delay sampling and survival curves, cutoff construction,
  every method's label/weight arithmetic, metrics against hand-computed values, model
  backends (including soft targets), determinism, the platform gate of the memory hint
  (Windows without `malloc_trim`, a failing `ctypes.CDLL`), and a full pipeline run on
  synthetic data in both datasets' real schemas.
* Tests marked `real_data` run only when the datasets are present, in their own subprocess,
  and assert the actual counts (6,362,620 rows / 8,213 frauds; 283,726 / 473), the 48-hour
  span, the fraud-type restriction, and that the evaluation horizon stops before PaySim's
  simulator-termination artefact (272 rows, all fraudulent).
* The published run was verified from a **fresh clone** of `main`: install, `pytest`,
  download, `configs/smoke.yaml` end-to-end, CSVs produced.

## Limitations

* The delay process is simulated, calibrated to plausible chargeback timelines rather than
  estimated from a provider; the claim is about method behaviour under a known delay
  regime, not about a particular bank.
* The 5 % "never confirmed" atom is permanent label noise no correction can remove, so the
  oracle gap is not expected to close.
* PaySim saturates (see above). ULB is 48 hours, so its drift is hour-of-day, not monthly.
* Negatives are subsampled per cutoff (`run.negatives_per_cutoff`, all positives kept) to
  bound memory; this is identical for every method, but absolute PR-AUC is not a full-data
  estimate.
* On a machine with a small data limit, set `--set dataset.max_rows=3000000` (stride
  sampling while reading) or run the matrix in chunks.

## Licence

Code MIT (`LICENSE`). Data are downloaded, never redistributed; their licences are in
[`docs/DATA.md`](docs/DATA.md). If you use the datasets, cite their papers:

* PaySim — E. A. Lopez-Rojas, A. Elmi, S. Axelsson, *PaySim: A financial mobile money
  simulator for fraud detection*, EMSS 2016.
* ULB — A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, *Calibrating Probability with
  Undersampling for Unbalanced Classification*, IEEE CIDM 2015.
