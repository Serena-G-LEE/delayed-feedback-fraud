# Design — Label delay and concept drift in fraud detection

Document status: step 1 (design + dataset verification). Measured facts below were produced on
**2026-12-13** by downloading and loading the actual files; commands are reproducible with
`python scripts/download_data.py` and `python -m delayed_feedback_fraud.cli --check-data`.

---

## 1. The question this repository answers

A fraud model is trained at time `τ` on transactions whose *chargeback / fraud confirmation*
may not have arrived yet. A fraud that happened 2 days ago and is confirmed 30 days later is,
at training time, indistinguishable from a legitimate transaction: it is recorded as `0`.
These **fake negatives** are not missing values and not noise in the usual sense — they are
systematically young, and they are exactly the cases a fraud model is supposed to catch. The
same transactions can even be scored by the model that will later be trained on their real
label, so the benchmark is about *when* a label becomes usable, not about model capacity.

At the same time fraud is non-stationary: the fraud rate and the feature distribution drift
across the observation period. Every correction for delayed labels buys label quality by
giving up recency. The repository measures that trade-off directly:

> Given a temporal stream with a known delay process and measured drift, which delayed-feedback
> correction recovers the most of the oracle (delay-free) ranking quality, at which cost in
> recency, and where does it break?

The contribution is a **controlled benchmark**: the delay process is simulated on top of real,
time-stamped fraud datasets, so every method is scored against labels that are eventually known,
and the amount of label delay is a knob rather than an accident of the data.

## 2. Formal setup

For transaction *i*:

| symbol | meaning |
| --- | --- |
| `e_i` | event time (when the transaction happened) |
| `x_i` | features known at `e_i` |
| `y_i ∈ {0,1}` | ground-truth label (fraud = 1), known only in evaluation |
| `d_i ≥ 0` or `d_i = ∞` | confirmation delay: `y_i` becomes visible at `e_i + d_i`; `∞` = never confirmed in the study horizon |
| `z_i(τ)` | **observed** label at training cutoff `τ`: `1` if `y_i = 1` and `e_i + d_i ≤ τ`, else `0` |
| `a_i = τ − e_i` | label age of record *i* at cutoff `τ` |

Delay survival and maturity:

```
π(a) = P(d > a)          # probability a positive of age a is still unconfirmed  (fake-negative risk)
s(a) = 1 − π(a) = P(d ≤ a)  # label maturity
```

Consequences used throughout:

* `P(z = 1 | x, a) = P(y = 1 | x) · s(a)` — a model fit on observed labels estimates the
  *observed* fraud rate, which is strictly below the real one for young records.
* An observed negative of age `a` is a hidden positive with posterior probability
  `q = p·π(a) / (1 − p·s(a))`, where `p = P(y=1 | x)`. This is the quantity every correction
  below estimates one way or another.

**Evaluation protocol.** At cutoff `τ` a model is trained on `{i : e_i < τ}` with the observed
labels `z_i(τ)` and scored on the *next* window `{i : τ ≤ e_i < τ_next}`. The window's labels
are evaluated against ground truth `y_i` — legitimate, because the window lies in the past of
the full dataset and its delays have all expired by the end of the study period. Ranking metrics
therefore measure the model that would have been deployed, not a model that saw the future.

## 3. Datasets — what was actually verified

Both datasets are downloaded without credentials (no login, no API key, no DUA) and their
schema, size, class balance and time coverage were measured from the downloaded bytes. Full
details, licences and citations: [`DATA.md`](DATA.md).

| Dataset | Domain | Rows (measured) | Positives | Time coverage | Granularity | Licence | Auto-download |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `paysim` | mobile-money transfers | 6,362,620 | 8,213 (0.129 %) | 743 hourly steps ≈ 31 days | `step` (1 h) | CC BY-SA 4.0 | yes — 493.5 MB CSV mirror |
| `ulb_creditcard` | card transactions (PCA) | 284,807 (283,726 after de-dup) | 492 (0.172 % measured on raw file) | 48.0 hours | second | public (OpenML id 1597) | yes — 150.8 MB ARFF |

Why these two and not the obvious candidates:

* **Feedzai BAF (NeurIPS 2022)** — the ideal dataset on paper (8 monthly snapshots, built for
  drift), but it is Kaggle-only: `GET /api/v1/datasets/download/...` returns **HTTP 403** without
  Kaggle credentials, and its licence is **CC BY-NC-SA 4.0** (non-commercial). It is listed in
  `DATA.md` as an optional manual dataset and is **not** part of the automated pipeline.
* **IEEE-CIS Fraud Detection** — Kaggle competition data; requires accepting competition rules
  with an account, and redistribution terms are not open. Excluded.
* **Sparkov / "Credit Card Transactions Fraud Detection" (CC0)** — the best drift coverage
  (2019-01-01 … 2020-12-31), but the CSVs exist only behind Kaggle login. Public HuggingFace
  re-uploads exist, but the one inspected is a derived "demo" version whose `counterparty`
  column carries a `fraud_…` prefix — a direct label leak — so it is not used. Listed as an
  optional manual dataset.
* **ULB `creditcard`** was kept although it spans only two days: it is the canonical
  imbalanced-fraud benchmark, it is tiny and fast, and a 48-hour span still gives 8 six-hour
  evaluation windows with genuine hour-of-day drift. It plays the role of a *different domain
  and a much shorter delay regime*, not a second copy of PaySim.

Measured hazards that the code handles explicitly (each has a regression test):

| Hazard | Where | Handling |
| --- | --- | --- |
| `isFlaggedFraud` in PaySim is a rule derived from the label (16 rows, all fraud) | `paysim` | dropped in the loader, listed in `LEAKY_COLUMNS` and asserted absent by the schema validator |
| PaySim's last hours are a simulation-termination artefact: steps 721–743 hold 272 rows, **all** fraudulent, so any evaluation window ending at the end of the file would report a fake 100 % fraud rate | `paysim` | the cutoff grid stops at `end_frac = 0.85`; the artefact is documented and test-covered |
| PaySim fraud occurs only in `CASH_OUT` and `TRANSFER` (4,116 / 4,097) | `paysim` | kept as a feature (`type`), documented — it is a property of the simulator, not a leak |
| PaySim has no timestamp column, only `step` | `paysim` | `event_time = 2019-01-01 + step hours` (synthetic epoch; only differences matter) |
| `Time` in ULB is seconds from the first transaction, not a date | `ulb_creditcard` | `event_time = 2013-09-01 + Time seconds`; `hour_of_day` sin/cos derived for the model |
| ULB contains 1,081 exactly duplicated rows | `ulb_creditcard` | dropped (documented; 283,726 rows remain) |
| ULB `Class` is an ARFF nominal (`'0'`/`'1'` with quotes) | `ulb_creditcard` | parsed and remapped to int8 in the loader |
| PaySim `nameOrig` has ~6.3 M unique values and blows up `nunique` on a 2 GB machine | `paysim` | `nameOrig` never loaded; `nameDest` is reduced to a boolean `is_merchant` flag at load time |

## 4. Splits and cutoffs

All splits are **temporal**; there is no random split anywhere.

* `cutoffs` are placed at evenly spaced fractions of the observed time span:
  `τ_k = t_min + f_k (t_max − t_min)`, `f_k ∈ [start_frac, end_frac]` (config: `split.cutoffs`).
* Training set at `τ_k` is **expanding**: every record with `e_i < τ_k`.
* Test window at `τ_k` is `[τ_k, τ_{k+1})`; the last window ends at
  `eval_end_frac` of the span, **not** at the end of the file. PaySim's final 23 hours
  are a simulator-termination artefact (272 rows, all fraudulent); scoring them would
  report a meaningless 100 % fraud rate, so the evaluation horizon stops at 0.95 of
  the span and a real-data test asserts that the horizon is before the artefact.
* The loader sorts by `(event_time, row index)` and the schema validator proves the ordering.

Defaults (chosen so that every window contains enough positives — verified on the real data in
`docs/RESULTS.md`):

| Dataset | `start_frac` | `end_frac` | cutoffs | window length |
| --- | --- | --- | --- | --- |
| `paysim` | 0.50 (≈ day 15) | 0.85 (≈ day 25) | 4 | ≈ 3.1 days, ≈ 600 k rows, ≈ 800 positives |
| `ulb_creditcard` | 0.40 (≈ 19 h) | 0.85 (≈ 41 h) | 4 | ≈ 5.5 h, ≈ 35 k rows, ≈ 50 positives |

Memory and runtime are bounded by `run.negatives_per_cutoff` (all positives are always kept,
negatives are subsampled with a fixed seed). This is a documented design choice, not a
preprocessing afterthought: with 6.36 M rows × 8 features the full expanding window does not fit
comfortably in a 2 GB container.

## 5. Delay simulation

The delay process is a mixture distribution over days, sampled once per dataset with a fixed
seed and **shared by all methods**, so differences between methods are not differences in the
simulated labels.

```
components:
  - {name: instant, prob: 0.45, days: 0}                    # confirmed same day
  - {name: short,   prob: 0.35, days: {uniform: [1, 4]}}     # chargeback review
  - {name: long,    prob: 0.15, days: 7}                     # slow confirmation
  - {name: never,   prob: 0.05, days: null}                  # never confirmed in horizon
```

| Dataset | instant | short | long | never | maturity `W` (`s(W)≈0.99`) |
| --- | --- | --- | --- | --- | --- |
| `paysim` | 0.45 @ 0 d | 0.35 @ U(1, 4) d | 0.15 @ 7 d | 0.05 | 7 days |
| `ulb_creditcard` | 0.50 @ 0 d | 0.30 @ U(0.1, 0.25) d | 0.15 @ 1 d | 0.05 | 1 day |

Negatives are observed immediately (`d = 0`). The `never` component is deliberate: it creates
*permanent* label noise that no correction can remove, which is why even a perfect correction
should not be expected to close the whole gap to `oracle` — this is stated in the results.

## 6. Methods compared

All methods share the same model builder, the same training rows (except `waiting_window`, which
by definition drops immature rows) and the same test window. Only the labels and sample weights
differ.

| Method | Labels used | Sample weights | What it tests |
| --- | --- | --- | --- |
| `oracle` | `y` (ground truth) | 1 | delay-free upper bound; not deployable |
| `naive` | `z(τ)` | 1 | the status quo: fake negatives treated as negatives |
| `waiting_window` | `z(τ)` on rows with `a_i ≥ W` | 1 | label completeness bought with recency; expected to lose most on drift |
| `importance_weighted` | `z(τ)` | observed positive `1/s(a_i)` (capped at `max_weight`), negative 1 | inverse-probability-of-observation weighting: recent positives represent the positives still missing |
| `fake_negative_reweighted` | `z(τ)` | negative `1 − q_i` with `q_i = p̄·π(a_i)/(1 − p̄·s(a_i))`, positive 1 | model-free fake-negative correction; only the delay CDF and a prior are needed |
| `soft_label_em` | `z(τ)` | 1 | model-based EM (Chapelle-style): E-step computes `q_i` from the current model, M-step refits on soft targets with a cross-entropy objective; `n_iter` iterations |

`p̄` (prior used by `fake_negative_reweighted`) is estimated from rows whose labels are mature
(`a_i ≥ W`) inside the *training* window only. `s(·)` and `π(·)` come from
`delay_cdf: empirical|oracle`:

* `empirical` (default) — a step CDF built from the delays of confirmed positives in the
  training window whose labels are mature. Realistic: only observed confirations are used.
* `oracle` — the simulator's own survival curve; an upper bound on how well a correction can do
  with a perfectly known delay distribution.

`soft_label_em` is only defined for the gradient-boosting backends (soft targets need
`cross_entropy` / `reg:logistic`); requesting it with `logreg` is a configuration error with an
explicit message rather than a silent fallback.

## 7. Models

One hyper-parameter set per backend for every method, so a difference between cells is the
correction and not the capacity.

| Backend | Default configuration | Notes |
| --- | --- | --- |
| `lightgbm` | `n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0` | `lightgbm>=4.0` API; **no `fobj`** anywhere; soft targets via `objective="cross_entropy"` |
| `xgboost` | `n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist"` | soft targets via `objective="reg:logistic"` |
| `logreg` | `StandardScaler` + `LogisticRegression(C=1.0, max_iter=1000)` | hard labels only |

`logreg` exists to show the correction is not a booster artefact. It is optional
(`run.models`), not part of the default matrix.

## 8. Metrics and output files

Per (dataset, cutoff, model, method):

* **Ranking** — PR-AUC (average precision), ROC-AUC
* **Operating points** — recall at FPR ≤ 1 % and ≤ 5 %
* **Probability quality** — Brier score, ECE (15 equal-width bins)
* **Context** — `n_train`, `n_test`, `n_pos_test`, `true_pos_rate_train`, `observed_pos_rate_train`,
  `fake_negative_rate` (share of true positives in the training window whose label is still
  unconfirmed), and `fallback` flags

Outputs (all under `results/`, git-ignored):

```
results/<dataset>/summary_metrics.csv     one row per (cutoff, model, method)
results/<dataset>/aggregate.csv           mean ± std over cutoffs
results/<dataset>/label_observation.csv   label maturity per cutoff (fake negatives, observed vs true rate)
results/<dataset>/drift.csv               per-window fraud rate + PSI of every model feature vs the training window
results/<dataset>/run_metadata.json       resolved config, dataset checksums, package versions, git commit
```

## 9. Repository layout

```
delayed-feedback-fraud/
├── run_experiment.py                  thin CLI entry point (python run_experiment.py --config ...)
├── pyproject.toml / requirements.txt  single source of dependency ranges (Python 3.10–3.12)
├── Makefile                           install / test / download / smoke / run shortcuts
├── configs/
│   ├── base.yaml                      delay, split, methods, models, evaluation defaults
│   ├── paysim.yaml                    dataset-specific overrides
│   ├── ulb.yaml
│   └── smoke.yaml                     60-second end-to-end check on a subsample
├── docs/
│   ├── DESIGN.md                      this document
│   ├── DATA.md                        licences, citations, measured schemas, download instructions
│   └── RESULTS.md                     produced by the real runs (numbers, tables)
├── scripts/
│   └── download_data.py               dataset download + checksum verification
├── src/delayed_feedback_fraud/
│   ├── config.py                      YAML loading, deep-merge overrides, typed validation
│   ├── data/
│   │   ├── registry.py                DatasetSpec: URLs, checksums, licences, time/label columns, feature roles
│   │   ├── download.py                resumable download, SHA-256 verification, clear errors
│   │   ├── loaders.py                 per-dataset loader → standard frame (event_time, label, features)
│   │   ├── schema.py                  validation: columns, dtypes, NaN, time ordering, duplicates, leaky columns
│   │   └── split.py                   cutoff grid, expanding train / next-window test, positive sub-sampling
│   ├── simulation/
│   │   ├── delay.py                   mixture sampler, survival/cdf, empirical estimation from confirmed labels
│   │   └── stream.py                  delay assignment and observed-label construction at a cutoff
│   ├── methods/                       oracle, naive, waiting_window, importance_weighted,
│   │                                  fake_negative_reweighted, soft_label_em (shared base class)
│   ├── models/wrappers.py             LightGBM / XGBoost / LogisticRegression adapters (hard + soft targets)
│   ├── evaluation/
│   │   ├── metrics.py                 PR-AUC, ROC-AUC, recall@FPR, Brier, ECE
│   │   ├── drift.py                   PSI per feature
│   │   └── report.py                  CSV writers + console summary table
│   ├── pipeline.py                    orchestrates dataset → cutoffs → methods → metrics → files
│   └── cli.py                         argparse front end (--config, --set, --smoke, --download, --models ...)
└── tests/
    ├── conftest.py                    synthetic fixtures in each dataset's real schema
    ├── test_schema.py, test_split.py, test_delay.py, test_methods.py,
    ├── test_metrics.py, test_models.py, test_pipeline.py
    └── test_real_data.py              marked `real_data`, skipped when data/raw is empty
```

## 10. Dependencies, compatibility and reproducibility

* Python **3.10–3.12**; `numpy`, `pandas`, `scikit-learn`, `lightgbm>=4.0`, `xgboost>=2.0`,
  `PyYAML`, `requests`, `pytest` (dev). Version ranges live in `pyproject.toml` **and**
  `requirements.txt` (kept identical by a test).
* Everything is pathlib-based, no shell calls, no POSIX-only code, no symlinks — the same
  commands run in PowerShell.
* The known traps from earlier projects are addressed by construction: `lightgbm` 4.x takes
  custom objectives through `params` and never `fobj`; the split code has no group-splitting
  step at all (temporal only); download URLs and checksums are pinned in the registry and
  verified, and a checksum mismatch is a hard error; the column names of both datasets are
  asserted by the schema validator before any feature code runs.
* Seeds: `seed` in the config drives delay sampling, negative subsampling and all model seeds.
  No global `np.random.seed` is relied upon.

## 11. Verification plan (no step skipped)

1. **Unit tests** for schema validation, delay sampling/CDF, cutoff construction, every method's
   label/weight arithmetic, metrics on hand-computed examples, model wrappers (including the
   `lightgbm` 4.x call signature) and the CSV writers.
2. **Integration test** of the full pipeline on synthetic data in the *real* schema of both
   datasets (`tests/conftest.py`), asserting the exact output file set and columns.
3. **Real-data smoke** — `python run_experiment.py --config configs/smoke.yaml` on the
   downloaded files: every method × model, one cutoff, ends with CSVs and no warning-as-error.
4. **Full run** — `python run_experiment.py --config configs/paysim.yaml` and `configs/ulb.yaml`;
   numbers go into `docs/RESULTS.md`.
5. **Fresh clone** — `git clone` of `origin/main` into a new directory, `pip install -r
   requirements.txt`, `pytest`, download, and a smoke run, all from a clean state.

## 11a. Memory: the streaming design-matrix path

PaySim is 6.36 M rows. Holding the standard frame (~730 MB) and the 14-column float32
feature matrix (~340 MB) at the same time, plus the 40–50 MB temporaries that a vectorised
step needs, failed on a 2 GB data-segment limit — three times during development, at three
different allocations. The loader therefore has two paths:

* `load_dataset()` returns the standard frame (used by the tests and by ULB).
* `load_design_matrix()` streams the CSV: it counts lines, preallocates the float32 matrix,
  fills it chunk by chunk, samples delays on the positives only, builds the confirmation
  times in one int64 buffer, and draws the negative subsample with a streaming reservoir.
  `dataset.max_rows` is applied as a stride *while reading*, so a small machine bounds the
  work instead of failing.

`_memory.release_memory()` (gc + glibc `malloc_trim`) runs after each chunk and each fitted
cell so freed blocks go back to the OS. On a machine without those limits the same code
simply runs faster; nothing depends on the tuning.

## 11b. What to expect (and why a saturated dataset is still reported)

PaySim's fraud rule is a simulator rule: the source account is drained and the
destination balance is not updated. Features that any analyst would build from the
balance columns (the deltas, amount over balance) separate fraud almost perfectly,
so PR-AUC on PaySim sits near 1.0 for every method once the model is trained. That
is a property of the data, not a bug, and it is reported as such: on PaySim the
benchmark's signal is **calibration and score level** (a naive model trained on
frozen labels under-predicts the true fraud rate by the delay mass), not ranking.
ULB — real card data — is where ranking differences between corrections are
visible. Both are reported; neither is silently dropped.

## 12. Known limitations (stated up front)

* The delay process is **simulated**; it is calibrated to plausible chargeback timelines, not
  estimated from a provider's data. The benchmark's claim is about method behaviour under a
  known delay regime, not about a particular bank.
* The `never` component is permanent label noise; no method can recover those labels, so the
  oracle gap is not expected to close completely.
* PaySim's fraud only occurs in two transaction types and its final hours are a simulator
  artefact; both are documented and excluded from the evaluation grid.
* `empirical` delay-CDF estimation is length-biased by construction (long delays are observed
  less often inside the training window); the `oracle` CDF variant bounds the effect.
* Negatives are subsampled per cutoff to bound memory; the same seed and rate are used for all
  methods, so the comparison is fair, but absolute PR-AUC is not a full-data estimate.
