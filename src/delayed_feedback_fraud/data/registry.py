"""Dataset registry: the single place where download URLs, digests, licences and
column roles live.

Every value here was verified against the file that is actually downloaded (see
``docs/DATA.md``). The SHA-256 digest is checked after every download, so a mirror
that silently changes its bytes fails loudly instead of silently changing results.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DATA_RAW_DIR = Path("data") / "raw"


class DatasetError(ValueError):
    """Raised when a dataset is unknown, missing, or does not match its spec."""


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    domain: str
    license: str
    citation: str
    primary_source: str
    download_url: str
    filename: str
    sha256: str
    size_bytes: int
    time_column: str
    time_unit: str  # "hours" | "seconds"
    epoch: str  # ISO date used as t=0 (synthetic where the dataset has no dates)
    label_column: str
    required_columns: tuple[str, ...]
    leaky_columns: tuple[str, ...] = ()
    drop_duplicate_rows: bool = False
    note: str = ""

    @property
    def format(self) -> str:
        return Path(self.filename).suffix.lstrip(".").lower()

    def path_in(self, data_dir: str | Path) -> Path:
        return Path(data_dir) / self.filename


REGISTRY: dict[str, DatasetSpec] = {
    "paysim": DatasetSpec(
        name="paysim",
        display_name="PaySim synthetic mobile-money transactions",
        domain="mobile money (PAYMENT / TRANSFER / CASH_OUT / CASH_IN / DEBIT)",
        license="CC BY-SA 4.0",
        citation=(
            "E. A. Lopez-Rojas, A. Elmi, S. Axelsson. PaySim: A financial mobile money simulator "
            "for fraud detection. 28th European Modeling and Simulation Symposium (EMSS), 2016."
        ),
        primary_source="Kaggle ealaxi/paysim1 (account required)",
        download_url="https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv",
        filename="paysim.csv",
        sha256="16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b",
        size_bytes=493_534_783,
        time_column="step",
        time_unit="hours",
        epoch="2019-01-01",
        label_column="isFraud",
        required_columns=(
            "step",
            "type",
            "amount",
            "nameOrig",
            "oldbalanceOrg",
            "newbalanceOrig",
            "nameDest",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
            "isFlaggedFraud",
        ),
        leaky_columns=("isFlaggedFraud",),
        drop_duplicate_rows=False,
        note=(
            "One step = one simulated hour (743 steps, 31 days). Fraud only occurs in CASH_OUT and "
            "TRANSFER. Steps 721-743 are a simulator-termination artefact (272 rows, all fraud) and are "
            "excluded from the evaluation grid by split.end_frac=0.85."
        ),
    ),
    "ulb_creditcard": DatasetSpec(
        name="ulb_creditcard",
        display_name="ULB credit-card fraud (PCA-anonymised)",
        domain="card transactions (European cardholders, September 2013)",
        license="public (OpenML data id 1597)",
        citation=(
            "A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating Probability with "
            "Undersampling for Unbalanced Classification. IEEE SSCI/CIDM, 2015."
        ),
        primary_source="OpenML data id 1597 / Kaggle mlg-ulb/creditcardfraud",
        download_url="https://www.openml.org/data/v1/download/1673544/creditcard.arff",
        filename="creditcard.arff",
        sha256="fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a",
        size_bytes=150_829_308,
        time_column="Time",
        time_unit="seconds",
        epoch="2013-09-01",
        label_column="Class",
        required_columns=(
            "Time",
            *(f"V{i}" for i in range(1, 29)),
            "Amount",
            "Class",
        ),
        leaky_columns=(),
        drop_duplicate_rows=True,
        note=(
            "Time is seconds since the first transaction (0-172,792 s = 48 h). The raw file holds 1,081 "
            "exactly duplicated rows; they are dropped at load time (283,726 rows, 473 frauds remain)."
        ),
    ),
}


# Datasets that fit this benchmark but need a Kaggle account, documented in docs/DATA.md.
# Kept here so the exclusion is visible in code as well as in prose.
OPTIONAL_DATASETS: dict[str, dict[str, str]] = {
    "baf": {
        "display_name": "Feedzai Bank Account Fraud (NeurIPS 2022)",
        "status": "not automated",
        "reason": (
            "Kaggle-only download (HTTP 403 without credentials) and CC BY-NC-SA 4.0 (non-commercial). "
            "Would be the strongest drift dataset (month 0-7, six variants)."
        ),
    },
    "sparkov": {
        "display_name": "Sparkov credit-card transactions (CC0)",
        "status": "not automated",
        "reason": (
            "fraudTrain.csv / fraudTest.csv exist only behind a Kaggle login. The public HuggingFace "
            "re-upload inspected on 2026-12-13 leaks the label through a 'fraud_' prefix in "
            "'counterparty', so it is not used."
        ),
    },
}


def get_spec(name: str) -> DatasetSpec:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(REGISTRY))
        raise DatasetError(f"unknown dataset '{name}'; known datasets: {known}") from exc


def dataset_names() -> list[str]:
    return sorted(REGISTRY)
