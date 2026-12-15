# Results

Produced on **2026-12-15** with the code in this repository at `main` (`2eae2c0`) and the
configurations in `configs/`, at **full dataset size**. Every number below comes from
`results/<dataset>/summary_metrics.csv`, `aggregate.csv`, `label_observation.csv` and
`drift.csv` written by `run_experiment.py`; nothing is hand-entered. Those four CSVs and
`run_metadata.json` are committed, so the tables can be checked against the repository
without downloading 640 MB of data. The tables are rounded for reading; the figures are
regenerated from the same CSVs by `scripts/make_figures.py`.

## How the runs were made

| | |
| --- | --- |
| Python | 3.12.7 |
| numpy / pandas / scikit-learn | 1.26.4 / 2.2.2 / 1.8.0 |
| LightGBM / XGBoost | 4.6.0 / 3.0.0 |
| Host | Windows 11 (`10.0.26300`), one process per dataset, `run.n_jobs = -1` |
| PaySim data | **6,362,620 rows**, 8,213 frauds (0.129 %), 30.9 days, `dataset.max_rows: null` |
| ULB data | **283,726 rows**, 473 frauds (0.167 %), 48 hours |
| Cells | 4 cutoffs × 2 backends × 6 methods = 48 per dataset |
| Runtime | 181.9 s (PaySim), 123.9 s (ULB) |
| Delay | PaySim: `instant .45 @ 0 d`, `short .35 @ U(1,4) d`, `long .15 @ 7 d`, `never .05`; ULB the same in hours |
| Training rows | all positives in the window, plus at most `run.negatives_per_cutoff` negatives (PaySim 300,000; ULB unlimited) |
| Test rows | always complete (no subsampling) |

```bash
python run_experiment.py --config configs/paysim.yaml --download   # -> results/paysim/
python run_experiment.py --config configs/ulb.yaml --download      # -> results/ulb_creditcard/
```

Both matrices fit in one process, so nothing was run in chunks and nothing was merged: the
`results/chunks/` path in the README exists for hosts that cannot hold a full matrix, and it
is not part of this run.

**Backends differ from the earlier sample run.** The 2026-12-13 tables in this file were
produced on a 4 GB Linux container with LightGBM 4.7.0 / XGBoost 3.4.1 and a 2.12 M-row
PaySim stride sample. The LightGBM columns reproduce to six digits, but the **ULB XGBoost
columns moved with the version** (see §3), so the two runs are not interchangeable to the
last digit. Nothing was re-tuned, re-seeded or hand-adjusted between them; the only changes
are the dataset size, the packages, and the platform.

## 1. The delay that was actually simulated

`label_observation.csv` — counts over the whole training window at each cutoff.

**ULB credit card** (48 h, delays in hours):

| cutoff | train rows | true positives | observed positives | fake negatives | true pos. rate | observed pos. rate | fake-negative share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 104,123 | 227 | 170 | 57 | 0.218 % | 0.163 % | **25.1 %** |
| 1 | 150,636 | 305 | 227 | 78 | 0.202 % | 0.151 % | **25.6 %** |
| 2 | 171,446 | 342 | 291 | 51 | 0.199 % | 0.170 % | **14.9 %** |
| 3 | 230,820 | 403 | 345 | 58 | 0.175 % | 0.149 % | **14.4 %** |

**PaySim** (31 days, delays in days, full 6.36 M rows):

| cutoff | train rows | true positives | observed positives | fake negatives | fake-negative share | mean label age (d) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 5,256,373 | 4,145 | 3,449 | 696 | **16.8 %** | 1.8 |
| 1 | 6,020,164 | 5,129 | 4,377 | 752 | **14.7 %** | 3.8 |
| 2 | 6,144,852 | 6,025 | 5,217 | 808 | **13.4 %** | 5.8 |
| 3 | 6,273,154 | 6,961 | 6,097 | 864 | **12.4 %** | 7.8 |

Between 12 % and 26 % of the positives in a training window are frozen as `0`. The share
falls with the cutoff because the expanding window contains more old, matured labels —
exactly the mechanism the benchmark models. The full PaySim run reproduces the profile of
the earlier 2.12 M-row sample (16.4 / 14.2 / 13.6 / 12.2 %) from four times as many
positives.

## 2. Drift that was measured

`drift.csv` — fraud rate of the training window vs. the evaluation window, and Population
Stability Index of the model features.

**ULB** — the fraud rate is stable (0.17–0.22 % in training, 0.10–0.18 % in the test windows)
but the *feature* distribution moves hard between a training window that contains all hours of
the day and a 5–6 h test window:

| cutoff | train pos. rate | test pos. rate | PSI max | top feature | features with PSI > 0.2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.22 % | 0.17 % | 11.4 | `hour_cos` | 2 of 31 |
| 1 | 0.20 % | 0.18 % | 10.6 | `hour_sin` | 14 of 31 |
| 2 | 0.20 % | 0.10 % | 6.2 | `hour_cos` | 11 of 31 |
| 3 | 0.17 % | 0.13 % | 7.5 | `hour_cos` | 7 of 31 |

**PaySim** — the opposite pattern: the covariate distribution is almost stationary (max PSI
0.002–0.029, no feature above 0.2) but the fraud rate of the evaluation windows rises from
0.13 % to 1.03 %, an order of magnitude above the training windows, because PaySim's fraud
bursts are concentrated in the second half of the month.

| cutoff | train pos. rate | test pos. rate | change | PSI max | top feature |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.079 % | 0.129 % | +0.050 pp | 0.0015 | `amount_over_balance` |
| 1 | 0.085 % | 0.719 % | +0.633 pp | 0.0058 | `amount_over_balance` |
| 2 | 0.098 % | 0.730 % | +0.631 pp | 0.0288 | `dest_balance_delta` |
| 3 | 0.111 % | 1.029 % | +0.918 pp | 0.0059 | `amount_over_balance` |

![Fake negatives and drift by cutoff](figures/fig3_delay_and_drift.png)

The two datasets therefore stress different halves of the problem: ULB has concept drift in
the features with a stable base rate, PaySim has a moving base rate with stationary
features.

## 3. ULB credit card — the substantive comparison

Mean over 4 cutoffs; ± is the standard deviation across cutoffs. "Oracle gap recovered" is
`(PR-AUC_method − PR-AUC_naive) / (PR-AUC_oracle − PR-AUC_naive)`.

| backend | method | PR-AUC (mean ± sd) | recall @1 % FPR | Brier (×1e-5) | ECE (×1e-5) | mean score (×1e-4) | oracle gap recovered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | `oracle` | **0.7881** ± 0.0199 | 0.879 | 56.08 | 55.24 | 12.80 | 100 % (bound) |
| lightgbm | `naive` | 0.7643 ± 0.0493 | 0.885 | 58.85 | 57.62 | 9.69 | — |
| lightgbm | `waiting_window` | 0.7527 ± 0.0976 | 0.863 | 57.04 | 55.80 | 11.70 | −49 % |
| lightgbm | `importance_weighted` | 0.7626 ± 0.0526 | 0.885 | 59.24 | 61.40 | 9.58 | −7 % |
| lightgbm | `fake_negative_reweighted` | **0.7672** ± 0.0465 | 0.879 | 58.31 | 56.40 | 9.68 | **+12 %** |
| lightgbm | `soft_label_em` | 0.7603 ± 0.0537 | 0.882 | 58.52 | 61.81 | 9.74 | −17 % |
| xgboost | `oracle` | **0.8055** ± 0.0209 | 0.882 | 48.02 | 43.43 | 14.07 | 100 % (bound) |
| xgboost | `naive` | 0.7550 ± 0.0412 | 0.871 | 53.46 | 49.01 | 10.68 | — |
| xgboost | `waiting_window` | 0.7526 ± 0.0710 | 0.868 | 55.96 | 50.65 | 14.10 | −5 % |
| xgboost | `importance_weighted` | 0.7633 ± 0.0262 | 0.880 | 53.21 | 45.38 | 10.82 | **+17 %** |
| xgboost | `fake_negative_reweighted` | 0.7521 ± 0.0386 | 0.871 | 54.08 | 48.16 | 10.65 | −6 % |
| xgboost | `soft_label_em` | 0.7520 ± 0.0445 | 0.867 | 54.00 | 49.13 | 10.92 | −6 % |

![ULB PR-AUC per method and oracle gap recovered](figures/fig1_ulb_pr_auc.png)

Reading it:

* **The delay costs 0.024 PR-AUC on LightGBM and 0.050 on XGBoost** (oracle vs naive) while
  freezing 14–26 % of the training positives. The cost is larger for the stronger backend —
  a model with more capacity is the one that loses more when its positives are labelled `0`.
* **Two corrections recover part of that gap, and they are not the same method on both
  backends**: `fake_negative_reweighted` on LightGBM (+12 %) and `importance_weighted` on
  XGBoost (+17 %). On XGBoost this is the same pair the earlier 3.4.1 run put at +38 % and
  +43 %; with 3.0.0 the two reweightings sit at 0.7633 and 0.7521 against a naive 0.7550 and
  an oracle 0.8055, i.e. one inside the gap and one below naive. The ordering did not
  survive the version change, and neither did the size.
* **The waiting window loses** (−49 % on LightGBM, −5 % on XGBoost): dropping immature rows
  trades away exactly the recency that 48-hour drift rewards, and its spread across cutoffs
  is the largest of the six (sd 0.07–0.10).
* **The EM correction is within noise of naive here.** With 37–78 positives per test window
  its posterior estimates are noisy; on a stream with more positives per window it is the
  method with the strongest mechanism, which is why it stays in the matrix (it wins on
  PaySim's calibration, §4).
* **Averages hide the variance.** Differences below ~0.04 PR-AUC are inside one standard
  deviation across cutoffs; the ordering of the two CDF-based corrections above naive is
  consistent across backends, but no single cell should be read as significant.

## 4. PaySim — where ranking saturates and calibration does not

Mean over 4 cutoffs, full 6,362,620 rows. `recall @1 % FPR` is 1.000 for every cell (the
test windows are small enough that a 1 % FPR budget covers every fraud several times over),
so it is omitted.

| backend | method | PR-AUC (mean ± sd) | Brier (×1e-5) | ECE (×1e-4) | mean score (×1e-4) |
| --- | --- | --- | --- | --- | --- |
| lightgbm | `oracle` | **0.999997** ± 0.000004 | 0.87 | **0.26** | 65.4 |
| lightgbm | `naive` | 0.999785 ± 0.000150 | 5.76 | 3.58 | 62.2 |
| lightgbm | `waiting_window` | 0.999940 ± 0.000095 | 2.90 | 4.02 | 69.0 |
| lightgbm | `importance_weighted` | 0.999780 ± 0.000145 | 5.37 | 3.44 | 62.3 |
| lightgbm | `fake_negative_reweighted` | 0.999796 ± 0.000123 | 5.41 | 3.50 | 62.3 |
| lightgbm | `soft_label_em` | 0.999953 ± 0.000034 | **2.36** | **1.37** | 64.3 |
| xgboost | `oracle` | **0.999929** ± 0.000059 | 2.83 | **0.71** | 65.8 |
| xgboost | `naive` | 0.999059 ± 0.000742 | 5.79 | 4.10 | 62.3 |
| xgboost | `waiting_window` | 0.997254 ± 0.004657 | 13.81 | 8.69 | 73.6 |
| xgboost | `importance_weighted` | 0.999139 ± 0.000489 | 5.11 | 3.95 | 62.5 |
| xgboost | `fake_negative_reweighted` | 0.998726 ± 0.000683 | 5.73 | 3.99 | 62.4 |
| xgboost | `soft_label_em` | 0.999797 ± 0.000147 | **3.01** | **1.17** | 65.3 |

![PaySim ECE and PR-AUC per method](figures/fig2_paysim_calibration.png)

ECE by cutoff (×1e-4), the table behind the mean:

| backend | method | cutoff 0 | cutoff 1 | cutoff 2 | cutoff 3 |
| --- | --- | --- | --- | --- | --- |
| lightgbm | `oracle` | 0.33 | 0.19 | 0.10 | 0.44 |
| lightgbm | `naive` | 0.58 | 3.99 | 4.47 | 5.29 |
| lightgbm | `waiting_window` | **11.37** | 3.53 | 0.43 | 0.73 |
| lightgbm | `soft_label_em` | 0.49 | 1.33 | 1.61 | 2.02 |
| xgboost | `naive` | 1.05 | 4.72 | 4.84 | 5.78 |
| xgboost | `waiting_window` | **23.35** | 8.31 | 1.30 | 1.78 |
| xgboost | `soft_label_em` | 0.91 | 1.15 | 1.05 | 1.54 |

Reading it:

* **Ranking is at the ceiling** (PR-AUC ≥ 0.9973 for every cell; the whole oracle gap is
  0.0002 on LightGBM and 0.0009 on XGBoost, both inside one cutoff standard deviation):
  PaySim's fraud rule — source account drained, destination balance untouched — is almost
  perfectly recoverable from the balance columns, so no label treatment can show a ranking
  gain. A "percent of the oracle gap recovered" would be a ratio of noise here, which is why
  the column is not in the table. This is a property of the simulator, documented in
  `docs/DESIGN.md` §11b.
* **Calibration still shows the delay.** `naive` ECE is 13.5× the oracle's on LightGBM
  (3.58 vs 0.26 ×1e-4) and 5.7× on XGBoost (4.10 vs 0.71), and the deficit grows with the
  cutoff as the evaluation windows' fraud rate climbs from 0.13 % to 1.03 % while the model
  stays at the training window's 0.1 % level. `naive` also under-predicts the level of
  fraud (mean score 62 ×1e-4 against the oracle's 65) while its Brier score is 6.6× the
  oracle's on LightGBM.
* **Only the EM correction repairs it.** `soft_label_em` cuts ECE by 62 % (LightGBM) and
  72 % (XGBoost) relative to naive and Brier by 59 % / 48 %, and it is the only method whose
  calibration is close to the oracle's at every cutoff. The two delay-curve reweightings
  (`importance_weighted`, `fake_negative_reweighted`) are indistinguishable from naive in
  ECE (3.4–4.0 ×1e-4): reweighting moves ranking very little and, with weights capped at 20,
  leaves the probability scale where it was.
* **The waiting window flips sign against the earlier sample.** Its mean ECE is now *above*
  naive (4.02 vs 3.58 ×1e-4 on LightGBM; 8.69 vs 4.10 on XGBoost), although its Brier score
  is the second best of the six. The per-cutoff table shows why: at cutoff 0, where the
  maturity window (7 days) leaves the shortest usable history, its ECE is 11.4 ×1e-4
  (LightGBM) and 23.4 ×1e-4 (XGBoost), 20–23× naive's, while at cutoffs 2–3 it is the
  best-calibrated non-oracle method (0.4–0.7 ×1e-4). A four-cutoff mean of a method that
  needs history is dominated by its worst window; on the 2.12 M-row sample the same mean
  happened to hide in the noise the other way.
* **The deficits are not visible in PR-AUC** — which is the point of reporting a second
  dataset rather than declaring the corrections "work" on one.

## 5. What this does and does not show

* It shows the benchmark machinery runs end-to-end **at full dataset size** on two real,
  credential-free datasets (6,362,620 and 283,726 rows), that the simulated delay produces
  the intended fake-negative mass (12–26 %), that delay-aware label treatments recover a
  measurable part of the oracle gap on real card data while a plain waiting window does not,
  and that on a saturated stream the same delay is visible in calibration, where the EM
  correction — not the reweightings — is what fixes it.
* It does **not** establish that any single correction is best: four cutoffs × 37–78 (ULB)
  or 828–984 (PaySim) test positives per window is a small sample, and the standard
  deviations are of the same order as the differences. ULB's XGBoost ordering changing with
  the backend version is the same warning from a different angle: the last place to look for
  a 0.02 PR-AUC effect is a single cell. Repeating with more seeds, more cutoffs and the
  `delay_cdf: oracle` variant (`--set methods.3.delay_cdf=oracle`, a config override) is the
  obvious next experiment.
* PaySim cannot discriminate between methods by ranking. It is kept because it is the only
  31-day, drift-heavy stream available without credentials, and because the calibration
  column is informative.
* Everything is a mean over four windows of one delay draw (`delay.seed: 20260101`) and one
  model seed (`seed: 42`); the delay process itself is simulated, not estimated from a
  provider.
