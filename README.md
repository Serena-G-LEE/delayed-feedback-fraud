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

Both datasets were run end to end at full size on **2026-12-15** with the code at `main`
(`2eae2c0`): PaySim on all **6,362,620 rows / 8,213 frauds**, ULB on all **283,726 rows /
473 frauds**, four temporal cutoffs × two backends × six methods = 48 cells per dataset.
The small summary files (aggregate, per-cutoff metrics, label observation, drift, run
metadata — about 70 KB) are committed under [`results/`](results), and the figures below are
drawn from exactly those CSVs by [`scripts/make_figures.py`](scripts/make_figures.py).

### ULB credit card — the delay costs 0.02–0.05 PR-AUC

Mean ± sd over the four cutoffs; "oracle gap recovered" is
`(PR-AUC_method − PR-AUC_naive) / (PR-AUC_oracle − PR-AUC_naive)`.

| method | PR-AUC (LightGBM) | PR-AUC (XGBoost) | oracle gap recovered (LightGBM / XGBoost) |
| --- | --- | --- | --- |
| `oracle` | **0.7881** ± 0.0199 | **0.8055** ± 0.0209 | 100 % (bound) |
| `naive` | 0.7643 ± 0.0493 | 0.7550 ± 0.0412 | — |
| `waiting_window` | 0.7527 ± 0.0976 | 0.7526 ± 0.0710 | −49 % / −5 % |
| `importance_weighted` | 0.7626 ± 0.0526 | 0.7633 ± 0.0262 | −7 % / **+17 %** |
| `fake_negative_reweighted` | **0.7672** ± 0.0465 | 0.7521 ± 0.0386 | **+12 %** / −6 % |
| `soft_label_em` | 0.7603 ± 0.0537 | 0.7520 ± 0.0445 | −17 % / −6 % |

![ULB PR-AUC per method](figures/fig1_ulb_pr_auc.png)

A simulated delay freezes 14–26 % of the training positives as `0`. That costs **0.024
PR-AUC on LightGBM and 0.050 on XGBoost**, and only two of the four corrections recover a
part of it — `fake_negative_reweighted` on LightGBM (+12 %) and `importance_weighted` on
XGBoost (+17 %). A plain waiting window loses (it drops exactly the recency that 48-hour
drift rewards, and has the largest spread across cutoffs), and `soft_label_em` is within
noise of naive. The standard deviation across cutoffs (0.02–0.10) is the same order as
every difference, so no single cell is significant on its own.

### PaySim — ranking saturates, calibration does not

| method | PR-AUC (LightGBM) | ECE ×1e-4 (LightGBM) | PR-AUC (XGBoost) | ECE ×1e-4 (XGBoost) |
| --- | --- | --- | --- | --- |
| `oracle` | **0.999997** | **0.26** | **0.999929** | **0.71** |
| `naive` | 0.999785 | 3.58 | 0.999059 | 4.10 |
| `waiting_window` | 0.999940 | 4.02 | 0.997254 | 8.69 |
| `importance_weighted` | 0.999780 | 3.44 | 0.999139 | 3.95 |
| `fake_negative_reweighted` | 0.999796 | 3.50 | 0.998726 | 3.99 |
| `soft_label_em` | 0.999953 | **1.37** | 0.999797 | **1.17** |

![PaySim calibration and PR-AUC](figures/fig2_paysim_calibration.png)

* **Ranking is at the ceiling** on all 6.36 M rows: every method stays above 0.997 PR-AUC and
the whole oracle gap is ≤ 0.0009, because PaySim's fraud rule — source drained, destination
untouched — is recoverable from the balance columns.
* **Calibration still feels the delay.** `naive` ECE is 13.5× the oracle's on LightGBM and
5.7× on XGBoost, and only `soft_label_em` brings it back down (−62 % and −72 % of naive,
with Brier cut by 59 % and 48 %). The two delay-curve reweightings are indistinguishable
from naive in ECE.
* **The waiting window flips sign against the earlier 2.12 M-row sample.** Its mean ECE is
now *above* naive (4.02 vs 3.58 ×1e-4 on LightGBM), because the mean hides a sharp cutoff
effect: at the shortest-history cutoff its ECE is 1.1e-3 against naive's 5.8e-5, while at
cutoffs 2–3 it is the best non-oracle method (4–7 ×1e-5).

![Fake negatives and drift by cutoff](figures/fig3_delay_and_drift.png)

The delay leaves 12–17 % of PaySim's training positives frozen as `0` and 14–26 % of ULB's,
falling as the expanding window collects matured labels. The drift is the mirror image on the
two datasets: PaySim's features are almost stationary (max PSI 0.002–0.029, none above 0.2)
while its evaluation windows' fraud rate climbs from 0.13 % to 1.03 %, and ULB's fraud rate
stays near 0.2 % (0.17–0.22 % in training, 0.10–0.18 % in the test windows) while its 5–6 h
test windows move the features hard (max PSI 6.2–11.4, 2–14 of 31 features above 0.2).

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
python scripts\make_figures.py                            # optional: redraw figures/ (needs matplotlib)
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
figures/                       the three plots used in README.md and docs/RESULTS.md
results/                       committed summary CSVs of the published runs (not the raw data)
scripts/download_data.py       download + SHA-256 verification
scripts/merge_results.py       merge split runs
scripts/make_figures.py        redraw figures/ from results/ (optional matplotlib extra)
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
* The code was verified from a **fresh clone** of `main`: install, `pytest`, download,
  `configs/smoke.yaml` end-to-end, CSVs produced. The full run behind `results/` is the same
  commit (`2eae2c0`) on a Windows 11 machine, and `python -m pytest` passes there too.
* The published figures are not drawn by hand: `scripts/make_figures.py` regenerates all
  three from the committed `results/` CSVs, so a change in the numbers shows up in the
  plots or nowhere.

## Limitations

* The delay process is simulated, calibrated to plausible chargeback timelines rather than
  estimated from a provider; the claim is about method behaviour under a known delay
  regime, not about a particular bank.
* The 5 % "never confirmed" atom is permanent label noise no correction can remove, so the
  oracle gap is not expected to close.
* PaySim saturates (see above). ULB is 48 hours, so its drift is hour-of-day, not monthly.
* Both published runs read the complete files (6,362,620 and 283,726 rows), but training
  keeps at most `run.negatives_per_cutoff` negatives per cutoff — 300,000 for PaySim, no
  limit for ULB — while every positive is kept. The treatment is identical for every method,
  yet the fitted prior is about 1:87 rather than the true 1:775, which is part of why the
  absolute probabilities are small but not exactly the true rate. Test windows are never
  subsampled: PR-AUC is computed on every test row.
* Four cutoffs per dataset, so every number is a mean over four windows, and ULB's windows
  hold only 37–78 test positives (PaySim: 828–984). That bounds what any single cell can show.
* The published run used LightGBM 4.6.0 and XGBoost 3.0.0; the earlier 2.12 M-row sample used
  4.7.0 / 3.4.1 and moved the ULB XGBoost columns (see `docs/RESULTS.md`). Nothing was
  re-tuned between the two runs.
* On a machine with a small data limit, set `--set dataset.max_rows=3000000` (stride
  sampling while reading) or run the matrix in chunks.

## Licence

Code MIT (`LICENSE`). Data are downloaded, never redistributed; their licences are in
[`docs/DATA.md`](docs/DATA.md). If you use the datasets, cite their papers:

* PaySim — E. A. Lopez-Rojas, A. Elmi, S. Axelsson, *PaySim: A financial mobile money
  simulator for fraud detection*, EMSS 2016.
* ULB — A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, *Calibrating Probability with
  Undersampling for Unbalanced Classification*, IEEE CIDM 2015.
