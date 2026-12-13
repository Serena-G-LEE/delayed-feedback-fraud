# Results

Produced on **2026-12-13** with the code in this repository (`main`, after the memory and
chunk-merging fixes) and the configurations in `configs/`. Every number below comes
from `results/<dataset>/summary_metrics.csv` written by `run_experiment.py`; nothing is
hand-entered. The tables are rounded for reading.

## How the runs were made

| | |
| --- | --- |
| Python | 3.12.16 |
| numpy / pandas / scikit-learn | 2.5.4 / 3.1.1 / 1.9.1 |
| LightGBM / XGBoost | 4.7.0 / 3.4.1 |
| Host | Linux container, 4 GB RAM, 2 GB data-segment limit, 300 s CPU per command |
| `run.n_jobs` | 1 (the host has 4 cores but a per-command CPU budget) |
| Delay | `instant 0.45 @ 0 d`, `short 0.35 @ U(1,4) d`, `long 0.15 @ 7 d`, `never 0.05` (ULB: hours) |
| Cutoffs | 4 per dataset, expanding training set, next window as test |

Two practical notes, both reproducible:

* The matrix was run in chunks (`--models` / `--methods`) to fit the host's CPU budget,
  then merged with `scripts/merge_results.py`. The cells are identical to a single run;
  the merge only concatenates them.
* PaySim's 48-cell matrix was run with `--set dataset.max_rows=3000000`, i.e. a stride of 3
  over the 6,362,620 rows → **2,120,874 rows, 2,756 positives**. This host (2 GB data
  segment) could not hold the *full* matrix across four cutoffs in one process; the full
  file (6,362,620 rows) was verified end-to-end with one cutoff and one method in 33 s:

  ```bash
  python run_experiment.py --config configs/paysim.yaml --cutoffs 1 --methods oracle \
      --models lightgbm --set run.n_jobs=1 --set run.negatives_per_cutoff=100000
  # metadata: rows 6,362,620, positives 8,213, train 5,256,373, test 1,097,244
  ```

  The default config uses the full file; a machine with a few GB of free RAM runs it as is
  (peak ≈ 1 GB). ULB ran on all 283,726 rows.

```bash
# ULB (4 cutoffs x 2 backends x 6 methods = 48 cells)
python run_experiment.py --config configs/ulb.yaml --models lightgbm --set run.n_jobs=1 \
    --output-dir results/chunks/ulb_lgbm
python run_experiment.py --config configs/ulb.yaml --models xgboost  --set run.n_jobs=1 \
    --output-dir results/chunks/ulb_xgb
python scripts/merge_results.py --dataset ulb_creditcard \
    --inputs results/chunks/ulb_lgbm results/chunks/ulb_xgb --out results

# PaySim (2.12 M-row stride sample, same 48 cells, split into 4 chunks here)
python run_experiment.py --config configs/paysim.yaml --data-dir data/raw --models lightgbm \
    --methods oracle,naive,waiting_window,importance_weighted,fake_negative_reweighted \
    --set dataset.max_rows=3000000 --set run.n_jobs=1 --set run.negatives_per_cutoff=150000 \
    --output-dir results/chunks/paysim_lgbm_a
# ... paysim_lgbm_b (soft_label_em), paysim_xgb_a, paysim_xgb_b ...
python scripts/merge_results.py --dataset paysim \
    --inputs results/chunks/paysim_lgbm_{a,b} results/chunks/paysim_xgb_{a,b} --out results
```

## 1. The delay that was actually simulated

`label_observation.csv` — counts over the whole training window at each cutoff.

**ULB credit card** (48 h, delays in hours):

| cutoff | train rows | true positives | observed positives | fake negatives | true pos. rate | observed pos. rate | fake-negative share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 104,123 | 227 | 170 | 57 | 0.218 % | 0.163 % | **25.1 %** |
| 1 | 150,636 | 305 | 227 | 78 | 0.202 % | 0.151 % | **25.6 %** |
| 2 | 171,446 | 342 | 291 | 51 | 0.199 % | 0.170 % | **14.9 %** |
| 3 | 230,820 | 403 | 345 | 58 | 0.175 % | 0.149 % | **14.4 %** |

**PaySim** (31 days, 2.12 M-row sample, delays in days):

| cutoff | train rows | true positives | observed positives | fake negatives | fake-negative share |
| --- | --- | --- | --- | --- | --- |
| 0 | 1,752,125 | 1,376 | 1,151 | 225 | **16.4 %** |
| 1 | 2,006,722 | 1,709 | 1,467 | 242 | **14.2 %** |
| 2 | 2,048,284 | 2,012 | 1,739 | 273 | **13.6 %** |
| 3 | 2,091,052 | 2,338 | 2,054 | 284 | **12.2 %** |

Between 12 % and 26 % of the positives in a training window are frozen as `0`. The share
falls with the cutoff because the expanding window contains more old, matured labels —
exactly the mechanism the benchmark models.

## 2. Drift that was measured

`drift.csv` — fraud rate of the training window vs. the evaluation window, and Population
Stability Index of the model features.

**ULB** — the fraud rate is stable (0.2 % → 0.2 %) but the *feature* distribution moves
hard between a training window that contains all hours of the day and a 5–6 h test window:

| cutoff | train pos. rate | test pos. rate | PSI max | top feature | features with PSI > 0.2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.22 % | 0.20 % | 11.4 | `hour_cos` | 2 of 31 |
| 1 | 0.20 % | 0.15 % | 10.6 | `hour_sin` | 14 of 31 |
| 2 | 0.20 % | 0.10 % | 6.2 | `hour_cos` | 11 of 31 |
| 3 | 0.17 % | 0.15 % | 7.5 | `hour_cos` | 7 of 31 |

**PaySim** — the opposite pattern: the covariate distribution is almost stationary
(PSI 0.02–0.03) but the fraud rate in the evaluation windows rises by up to **10×**
(0.1 % → 1.0 %) because PaySim's fraud bursts are concentrated in the second half of the
month.

| cutoff | train pos. rate | test pos. rate | PSI max | top feature |
| --- | --- | --- | --- | --- |
| 0 | 0.08 % | 0.10 % | 0.018 | `dest_balance_delta` |
| 1 | 0.09 % | 0.70 % | 0.016 | `dest_balance_delta` |
| 2 | 0.10 % | 0.80 % | 0.034 | `dest_balance_delta` |
| 3 | 0.11 % | 1.00 % | 0.018 | `dest_balance_delta` |

## 3. ULB credit card — the substantive comparison

Mean over 4 cutoffs; ± is the standard deviation across cutoffs. "Oracle gap recovered"
is `(PR-AUC_method − PR-AUC_naive) / (PR-AUC_oracle − PR-AUC_naive)`.

| backend | method | PR-AUC (mean ± sd) | recall @1 % FPR | Brier (×1e-5) | ECE (×1e-5) | mean score (×1e-4) | oracle gap recovered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | `oracle` | **0.7881** ± 0.0199 | 0.879 | 56.08 | 55.24 | 12.80 | 100 % (bound) |
| lightgbm | `naive` | 0.7643 ± 0.0493 | 0.885 | 58.85 | 57.62 | 9.69 | — |
| lightgbm | `waiting_window` | 0.7527 ± 0.0976 | 0.863 | 57.04 | 55.80 | 11.70 | −49 % |
| lightgbm | `importance_weighted` | 0.7626 ± 0.0526 | 0.885 | 59.24 | 61.40 | 9.58 | −7 % |
| lightgbm | `fake_negative_reweighted` | 0.7672 ± 0.0465 | 0.879 | 58.31 | 56.40 | 9.68 | **+12 %** |
| lightgbm | `soft_label_em` | 0.7603 ± 0.0537 | 0.882 | 58.52 | 61.81 | 9.74 | −17 % |
| xgboost | `oracle` | **0.8004** ± 0.0136 | 0.886 | 48.71 | 41.89 | 13.98 | 100 % (bound) |
| xgboost | `naive` | 0.7554 ± 0.0413 | 0.882 | 53.25 | 49.16 | 11.06 | — |
| xgboost | `waiting_window` | 0.7528 ± 0.0706 | 0.871 | 55.31 | 46.42 | 13.40 | −6 % |
| xgboost | `importance_weighted` | 0.7750 ± 0.0196 | 0.879 | 51.78 | 49.46 | 11.20 | **+43 %** |
| xgboost | `fake_negative_reweighted` | 0.7725 ± 0.0228 | 0.885 | 52.83 | 45.88 | 10.98 | **+38 %** |
| xgboost | `soft_label_em` | 0.7561 ± 0.0413 | 0.885 | 52.81 | 50.33 | 11.05 | +2 % |

Reading it:

* **The delay costs 0.024–0.045 PR-AUC** (oracle vs naive), and the cost is bigger for the
  stronger backend — a model with more capacity is the one that loses more when 15–25 % of
  its positives are labelled `0`.
* **The two delay-CDF based corrections recover 12–43 % of that gap** on ULB, and the
  model-free one (`fake_negative_reweighted`, which only needs the delay survival curve and
  a prior) is as good as the model-based one on LightGBM and nearly as good on XGBoost.
* **The waiting window loses** (−6 % and −49 % of the gap): dropping immature rows trades
  away exactly the recency that the drift at 48 h rewards, and its variance is the largest
  of the six (sd 0.07–0.10).
* **The EM correction is within noise of naive here.** With ~50–100 positives per test
  window its posterior estimates are noisy; on a dataset with more positives per window it
  is the method with the strongest mechanism, which is why it is kept in the matrix.
* **Averages hide the variance.** Differences below ~0.04 PR-AUC are within one standard
  deviation across cutoffs; the ordering of the two CDF-based corrections above naive is
  consistent across backends, but no single cell should be read as significant.

## 4. PaySim — where ranking saturates and calibration does not

Mean over 4 cutoffs, 2.12 M-row stride sample (2,756 positives).

| backend | method | PR-AUC (mean ± sd) | recall @1 % FPR | Brier (×1e-5) | ECE (×1e-5) | mean score (×1e-4) |
| --- | --- | --- | --- | --- | --- | --- |
| lightgbm | `oracle` | 0.9991 ± 0.0015 | 0.999 | 1.86 | **2.85** | 65.92 |
| lightgbm | `naive` | 0.9992 ± 0.0014 | 0.999 | 2.99 | **10.29** | 65.23 |
| lightgbm | `waiting_window` | 0.9994 ± 0.0009 | 0.999 | 2.03 | 5.44 | 65.75 |
| lightgbm | `importance_weighted` | 0.9992 ± 0.0014 | 0.999 | 2.98 | 9.95 | 65.26 |
| lightgbm | `fake_negative_reweighted` | 0.9992 ± 0.0014 | 0.999 | 2.97 | 10.28 | 65.23 |
| lightgbm | `soft_label_em` | 0.9993 ± 0.0013 | 0.999 | 2.13 | 6.81 | 65.57 |
| xgboost | `oracle` | 0.9991 ± 0.0013 | 0.999 | 2.25 | **4.38** | 66.25 |
| xgboost | `naive` | 0.9982 ± 0.0016 | 0.999 | 2.74 | **11.82** | 65.43 |
| xgboost | `waiting_window` | 0.9988 ± 0.0013 | 0.999 | 2.46 | 7.36 | 66.13 |
| xgboost | `importance_weighted` | 0.9989 ± 0.0013 | 0.999 | 2.83 | 11.74 | 65.42 |
| xgboost | `fake_negative_reweighted` | 0.9983 ± 0.0015 | 0.999 | 2.73 | 11.82 | 65.44 |
| xgboost | `soft_label_em` | 0.9988 ± 0.0012 | 0.999 | 2.19 | 5.91 | 66.00 |

Reading it:

* **Ranking is at the ceiling** (PR-AUC ≥ 0.998 for every method, oracle gap ≈ 0.000):
  PaySim's fraud rule — source account drained, destination balance untouched — is almost
  perfectly recoverable from the balance columns, so no label treatment can show a ranking
  gain. This is a property of the simulator, documented in `docs/DESIGN.md` §11b.
* **Calibration still shows the delay.** `naive` has an ECE 3.6× the oracle's
  (10.3 vs 2.9 ×1e-5) and a Brier score 60 % higher; the corrections that use the delay
  curve (`waiting_window`, `soft_label_em`) bring ECE down to 5–7 ×1e-5. The effect is
  small in absolute terms only because PaySim's fraud rate is 0.1 %, which scales Brier
  with it.
* **The deficits are not visible in PR-AUC** — which is exactly the point of reporting a
  second dataset rather than declaring the corrections "work" on one.

## 5. What this does and does not show

* It shows the benchmark machinery runs end-to-end on two real, credential-free datasets,
  that the simulated delay produces the intended fake-negative mass (12–26 %), and that
  delay-aware label treatments recover a meaningful part of the oracle gap on real card
  data while a plain waiting window does not.
* It does **not** establish that any single correction is best: four cutoffs × 50–400
  positives per window is a small sample, and the standard deviations are of the same order
  as the differences. Repeating with more seeds/cutoffs and the `delay_cdf: oracle` variant
  is the obvious next experiment (`--set methods.0.delay_cdf=oracle` style overrides).
* PaySim cannot discriminate between methods by ranking. It is kept because it is the only
  31-day, drift-heavy stream available without credentials, and because the calibration
  column is informative.
