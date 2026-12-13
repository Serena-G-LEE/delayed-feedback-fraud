# delayed-feedback-fraud

**Do delayed-label corrections still work when fraud drifts?**

Fraud labels arrive late. A chargeback is confirmed days or weeks after the transaction, so a
model trained today sees recent frauds as legitimate transactions — *fake negatives* — and those
are exactly the cases it should catch. This repository is a controlled benchmark of that
problem: real, time-stamped fraud data with a simulated confirmation delay, a temporal
evaluation protocol, and six label treatments scored against the delay-free upper bound.

| | |
| --- | --- |
| Status | design complete, implementation in progress |
| Datasets | `paysim` (6.36 M rows, 31 days), `ulb_creditcard` (284 k rows, 48 h) — both credential-free downloads |
| Methods | `oracle`, `naive`, `waiting_window`, `importance_weighted`, `fake_negative_reweighted`, `soft_label_em` |
| Models | LightGBM, XGBoost, (optional) logistic regression |
| Metrics | PR-AUC, ROC-AUC, recall @ FPR 1 % / 5 %, Brier, ECE, per-window drift |

* Design, protocol and formal setup: [`docs/DESIGN.md`](docs/DESIGN.md)
* Dataset facts, licences and measured schemas: [`docs/DATA.md`](docs/DATA.md)

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py --data-dir data/raw
python run_experiment.py --config configs/smoke.yaml
python run_experiment.py --config configs/paysim.yaml --models lightgbm,xgboost
pytest
```

Outputs land in `results/<dataset>/` as CSV (`summary_metrics.csv`, `aggregate.csv`,
`label_observation.csv`, `drift.csv`) plus `run_metadata.json`.

## Licence

Code MIT (`LICENSE`). Data are downloaded, never redistributed; their licences are listed in
[`docs/DATA.md`](docs/DATA.md).
