# Datasets

Everything below was **measured on 2026-12-13** from the files this repository downloads, not
copied from a dataset description page. Byte sizes and SHA-256 digests are pinned in
`src/delayed_feedback_fraud/data/registry.py` and checked on every download, so a silently
replaced mirror fails loudly instead of producing different numbers.

Two datasets are part of the automated pipeline. Two more (Feedzai BAF, Sparkov) are listed at
the bottom as **optional manual** datasets: they are good fits for this benchmark but cannot be
fetched without an account, so no result in this repository depends on them.

---

## 1. `paysim` — PaySim synthetic mobile-money transactions

| | |
| --- | --- |
| Paper | E. A. Lopez-Rojas, A. Elmi, S. Axelsson. *PaySim: A financial mobile money simulator for fraud detection.* 28th European Modeling and Simulation Symposium (EMSS), 2016. |
| Primary source | Kaggle `ealaxi/paysim1` (requires a Kaggle account) |
| Mirror used here | `https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv` (no credentials) |
| File | `data/raw/paysim.csv`, 493,534,783 bytes |
| SHA-256 | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |
| Licence | CC BY-SA 4.0 (the licence of the dataset as published by its authors; the HuggingFace mirror's own tag is not relied on) |
| Domain | mobile-money `PAYMENT` / `TRANSFER` / `CASH_OUT` / `CASH_IN` / `DEBIT` |

Measured:

* **6,362,620 rows** (header excluded), **11 columns**:
  `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud`.
* `step` runs **1 … 743**, contiguous (743 distinct values, no gaps) — one step is one simulated
  hour, so the file covers **≈ 31 days**.
* **8,213 frauds = 0.1291 %** of rows.
* Fraud appears **only** in `CASH_OUT` (4,116 frauds of 2,237,500 rows) and `TRANSFER`
  (4,097 of 532,909); `PAYMENT`, `CASH_IN` and `DEBIT` contain none. This is a property of the
  simulator (fraud is generated on cash-out/transfer flows) and is used as a feature, not a leak.
* `isFlaggedFraud` is set on **16 rows, all fraudulent** — a rule derived from the label.
  **Dropped** by the loader, because it is a label proxy.
* No missing values; no negative amounts; `amount` ranges 0 … 92,445,516, median 74,871.9.
* Daily row volume ≈ 205 k rows/day and ≈ 264 frauds/day, but the distribution is far from flat:
  daily fraud rate swings from **0.046 %** to **4.53 %** across the month, and the short "gap
  days" (e.g. steps 49–71) hold a few thousand rows each with rates between 1 % and 4.5 %.
  This is the drift the benchmark measures.
* **Termination artefact:** the final 23 steps (721–743) contain 272 rows and **all 272 are
  fraudulent** (the simulator stops generating legitimate traffic first). Any evaluation window
  reaching the end of the file would report a meaningless 100 % fraud rate, so the cutoff grid
  stops at `end_frac = 0.85` of the time span and a unit test asserts the artefact's exclusion.
* `nameOrig` has ~6.3 M distinct values; it is never loaded (it also breaks `nunique()` inside a
  2 GB container). `nameDest` is reduced to a boolean `is_merchant` flag (`nameDest` starting
  with `M`, 33.8 % of rows) at load time.

Features used by the model (all known at transaction time):

```
type (one-hot over the 5 known values), log1p(amount), oldbalanceOrg, newbalanceOrig,
oldbalanceDest, newbalanceDest, orig_balance_delta (= oldbalanceOrg − amount − newbalanceOrig),
dest_balance_delta, is_merchant, amount_over_balance
```

## 2. `ulb_creditcard` — ULB credit-card fraud

| | |
| --- | --- |
| Paper | A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI/CIDM, 2015. |
| Primary source | Kaggle `mlg-ulb/creditcardfraud`; OpenML data id **1597** (`creditcard`) |
| Download used here | `https://www.openml.org/data/v1/download/1673544/creditcard.arff` (ARFF, no credentials) |
| File | `data/raw/creditcard.arff`, 150,829,308 bytes |
| SHA-256 | `fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a` |
| Licence | OpenML metadata: *public*. The data are the well-known ULB/Worldline release used in the 2015 paper. |
| Domain | European cardholder transactions, September 2013, PCA-anonymised (`V1…V28`) |

Measured:

* **284,807 rows**, **31 attributes**: `Time, V1…V28, Amount, Class`.
* `Class` is an ARFF nominal written as `'0'` / `'1'`; **492 frauds = 0.1727 %**.
* `Time` = seconds since the first transaction, max **172,792 s = 47.998 h**, so the file covers
  **exactly two days** (hour-of-day drift is real, calendar drift is not).
* **1,081 exactly duplicated rows**; the loader drops them (`283,726` rows remain, **473 frauds**
  — de-duplication removes 19 frauds). Documented and test-covered.
* No missing values, no negative amounts.
* Fraud counts per 6-hour block: 55, 91, 71, 64, 69, 27, 63, 52 — every evaluation window in the
  cutoff grid holds ≥ ~25 positives.

Features used by the model: `V1…V28`, `log1p(Amount)`, `hour_sin`, `hour_cos` (from `Time`).
`Time` itself is **not** a feature: its absolute value does not extrapolate past the training
window and it would let a tree memorise the split point.

## 3. Optional datasets (documented, not automated)

Both are excellent fits for label-delay + drift work and are **not** downloaded by this
repository. Results in `docs/RESULTS.md` never touch them.

### Feedzai Bank Account Fraud (BAF), NeurIPS 2022

* Dataset suite: *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*
  (NeurIPS 2022 Datasets & Benchmarks), repository `feedzai/bank-account-fraud`.
* 1 M rows per variant, `month` ∈ 0…7, six variants (Base + I…V) with different fraud rates and
  drift. Ideal for this benchmark.
* **Why it is not automated:** the data live only on Kaggle
  (`sgpjesus/bank-account-fraud-dataset-neurips-2022`); `GET https://www.kaggle.com/api/v1/datasets/download/feedzai/bank-account-fraud`
  returns **HTTP 403** without Kaggle credentials (verified 2026-12-13), and the licence is
  **CC BY-NC-SA 4.0** (non-commercial), which would restrict reuse of anything derived from it.
* To use it manually: download the CSVs from Kaggle, place them under `data/raw/baf/`, and note
  that a loader would need the `month` column as event time and `fraud_bool` as label.
  It is not implemented here on purpose: an untested loader is worse than none.

### Sparkov "Credit Card Transactions Fraud Detection" (CC0)

* Generated with `namebrandon/Sparkov_Data_Generation`; distributed by Kaggle user
  `kartik2112` as `fraudTrain.csv` / `fraudTest.csv` (2019-01-01 … 2020-12-31, ~1.85 M rows,
  ~0.5 % fraud, real timestamps — the best drift coverage of any open fraud dataset).
* **Why it is not automated:** Kaggle login is required. A public HuggingFace re-upload was
  inspected (`tripathyShaswata/ledgerfm-demo-sparkov`, 24 MB parquet) and **rejected**: its
  `counterparty` column carries a `fraud_…` prefix for fraudulent rows, i.e. a direct label
  leak, and it is a re-formatted demo rather than the released files.
* To use it manually: place the two CSVs in `data/raw/sparkov/` and map
  `trans_date_trans_time → event_time`, `is_fraud → label`.

## 4. Downloading

```bash
python scripts/download_data.py --data-dir data/raw            # both automated datasets
python scripts/download_data.py --dataset paysim --data-dir data/raw
```

The script is resumable, prints progress, verifies the SHA-256 digest from `registry.py`, writes
`data/raw/<dataset>.<ext>`, and exits non-zero with an explanatory message on a mismatch. It
never overwrites a file whose digest already matches. Downloads are plain HTTPS `GET`s to
huggingface.co / openml.org — no credentials, no cookies, no scraping.

## 5. Licence summary for this repository

* Code: MIT (see `LICENSE`).
* `paysim` data: CC BY-SA 4.0 → attribution + share-alike apply to redistributed data. This
  repository **does not redistribute** the data; it downloads it and `.gitignore`s `data/`.
* `ulb_creditcard` data: public (OpenML), distributed with the original paper; also not
  redistributed here.
* Any table or figure derived from the data (e.g. `docs/RESULTS.md`) cites the dataset and its
  licence next to the table.
