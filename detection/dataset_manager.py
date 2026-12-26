"""Dataset loading, schema auto-detection, and synthetic demonstration dataset generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config import RANDOM_SEED


@dataclass
class DatasetSchema:
    """Detected or user-configured schema mapping for a financial fraud dataset."""

    dataset_type: str  # "ieee_cis", "paysim", "generic", "synthetic_demo"
    dataset_source: str  # "real_uploaded" | "synthetic_demonstration"
    tx_id_col: Optional[str]
    target_col: str
    amount_col: Optional[str]
    timestamp_col: Optional[str]
    orig_account_col: Optional[str]
    dest_account_col: Optional[str]
    tx_type_col: Optional[str]
    orig_old_bal_col: Optional[str] = None
    orig_new_bal_col: Optional[str] = None
    dest_old_bal_col: Optional[str] = None
    dest_new_bal_col: Optional[str] = None
    device_col: Optional[str] = None
    email_col: Optional[str] = None
    card_col: Optional[str] = None
    addr_col: Optional[str] = None
    ip_col: Optional[str] = None
    leaky_cols: List[str] = field(default_factory=list)


def detect_schema(df: pd.DataFrame, dataset_source: str = "real_uploaded") -> DatasetSchema:
    """Auto-detect common fraud dataset schemas (IEEE-CIS, PaySim, or generic)."""
    cols = set(df.columns)
    lower_map = {c.lower(): c for c in df.columns}

    # 1. PaySim detection
    if {"step", "type", "amount", "nameorig", "namedest", "isfraud"}.issubset(
        {c.lower() for c in df.columns}
    ):
        leaky = [lower_map["isflaggedfraud"]] if "isflaggedfraud" in lower_map else []
        return DatasetSchema(
            dataset_type="paysim",
            dataset_source=dataset_source,
            tx_id_col=lower_map.get("transactionid") or lower_map.get("tx_id"),
            target_col=lower_map["isfraud"],
            amount_col=lower_map["amount"],
            timestamp_col=lower_map["step"],
            orig_account_col=lower_map["nameorig"],
            dest_account_col=lower_map["namedest"],
            tx_type_col=lower_map["type"],
            orig_old_bal_col=lower_map.get("oldbalanceorg"),
            orig_new_bal_col=lower_map.get("newbalanceorig"),
            dest_old_bal_col=lower_map.get("oldbalancedest"),
            dest_new_bal_col=lower_map.get("newbalancedest"),
            device_col=lower_map.get("device_id") or lower_map.get("device"),
            ip_col=lower_map.get("ip_address") or lower_map.get("ip"),
            leaky_cols=leaky,
        )

    # 2. IEEE-CIS detection
    if {"transactionid", "isfraud", "transactionamt"}.issubset({c.lower() for c in df.columns}):
        return DatasetSchema(
            dataset_type="ieee_cis",
            dataset_source=dataset_source,
            tx_id_col=lower_map["transactionid"],
            target_col=lower_map["isfraud"],
            amount_col=lower_map["transactionamt"],
            timestamp_col=lower_map.get("transactiondt"),
            orig_account_col=lower_map.get("card1") or lower_map.get("p_emaildomain"),
            dest_account_col=lower_map.get("addr1") or lower_map.get("r_emaildomain"),
            tx_type_col=lower_map.get("productcd"),
            device_col=lower_map.get("deviceinfo") or lower_map.get("devicetype"),
            email_col=lower_map.get("p_emaildomain"),
            card_col=lower_map.get("card1"),
            addr_col=lower_map.get("addr1"),
            leaky_cols=[],
        )

    # 3. Generic fallback heuristics
    target_candidates = ["isfraud", "is_fraud", "fraud", "class", "label", "target"]
    target_col = next((lower_map[c] for c in target_candidates if c in lower_map), df.columns[-1])

    id_candidates = ["transactionid", "transaction_id", "tx_id", "id", "trans_id"]
    tx_id_col = next((lower_map[c] for c in id_candidates if c in lower_map), None)

    amt_candidates = ["amount", "transactionamt", "amt", "tx_amount", "value"]
    amount_col = next((lower_map[c] for c in amt_candidates if c in lower_map), None)

    time_candidates = ["step", "transactiondt", "timestamp", "time", "datetime", "date"]
    timestamp_col = next((lower_map[c] for c in time_candidates if c in lower_map), None)

    orig_candidates = ["nameorig", "sender", "from_account", "source_account", "account_id", "user_id", "card1"]
    orig_col = next((lower_map[c] for c in orig_candidates if c in lower_map), None)

    dest_candidates = ["namedest", "receiver", "to_account", "dest_account", "merchant", "recipient"]
    dest_col = next((lower_map[c] for c in dest_candidates if c in lower_map), None)

    type_candidates = ["type", "tx_type", "productcd", "category", "channel"]
    tx_type_col = next((lower_map[c] for c in type_candidates if c in lower_map), None)

    leaky = [lower_map["isflaggedfraud"]] if "isflaggedfraud" in lower_map else []

    return DatasetSchema(
        dataset_type="generic",
        dataset_source=dataset_source,
        tx_id_col=tx_id_col,
        target_col=target_col,
        amount_col=amount_col,
        timestamp_col=timestamp_col,
        orig_account_col=orig_col,
        dest_account_col=dest_col,
        tx_type_col=tx_type_col,
        device_col=lower_map.get("device_id") or lower_map.get("deviceinfo"),
        email_col=lower_map.get("email") or lower_map.get("p_emaildomain"),
        ip_col=lower_map.get("ip_address") or lower_map.get("ip"),
        leaky_cols=leaky,
    )


def ensure_transaction_id(df: pd.DataFrame, schema: DatasetSchema) -> Tuple[pd.DataFrame, DatasetSchema]:
    """Ensure a deterministic transaction ID column exists without modifying original source semantics."""
    df = df.copy()
    if schema.tx_id_col is None or schema.tx_id_col not in df.columns:
        df.insert(0, "generated_tx_id", [f"TX_{i:06d}" for i in range(len(df))])
        schema.tx_id_col = "generated_tx_id"
    else:
        df[schema.tx_id_col] = df[schema.tx_id_col].astype(str)
    return df, schema


def generate_synthetic_demo_dataset(
    n_rows: int = 2500, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, DatasetSchema]:
    """Generate a clearly labelled synthetic demonstration dataset.

    Models realistic PaySim-style transfers plus device/IP/structuring/layering/pass-through
    typologies so all downstream investigation agents can be demonstrated when no CSV is uploaded.
    NEVER label this as real experimental data.
    """
    rng = np.random.default_rng(seed)
    n_accounts = 240
    accounts = [f"C{1000 + i}" for i in range(n_accounts)]
    merchants = [f"M{2000 + i}" for i in range(45)]
    devices = [f"DEV_{i:03d}" for i in range(90)]
    ips = [f"10.0.{i // 25}.{i % 25 + 1}" for i in range(80)]

    # Base legitimate traffic
    steps = np.sort(rng.integers(1, 120, size=n_rows))
    tx_types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n_rows, p=[0.35, 0.25, 0.20, 0.10, 0.10])
    name_orig = rng.choice(accounts, size=n_rows)
    name_dest = np.where(
        tx_types == "PAYMENT",
        rng.choice(merchants, size=n_rows),
        rng.choice(accounts, size=n_rows),
    )
    amounts = np.round(rng.lognormal(mean=6.8, sigma=1.1, size=n_rows), 2)
    old_bal_orig = np.round(amounts + rng.uniform(500.0, 25000.0, size=n_rows), 2)
    new_bal_orig = np.round(np.maximum(0.0, old_bal_orig - amounts), 2)
    old_bal_dest = np.round(rng.uniform(0.0, 15000.0, size=n_rows), 2)
    new_bal_dest = np.round(old_bal_dest + amounts, 2)
    device_col = np.array([devices[int(a[1:]) % len(devices)] for a in name_orig])
    ip_col = np.array([ips[int(a[1:]) % len(ips)] for a in name_orig])
    is_fraud = np.zeros(n_rows, dtype=int)

    df = pd.DataFrame(
        {
            "TransactionID": [f"DEMO_TX_{i:05d}" for i in range(n_rows)],
            "step": steps,
            "type": tx_types,
            "amount": amounts,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_bal_orig,
            "newbalanceOrig": new_bal_orig,
            "nameDest": name_dest,
            "oldbalanceDest": old_bal_dest,
            "newbalanceDest": new_bal_dest,
            "device_id": device_col,
            "ip_address": ip_col,
            "isFraud": is_fraud,
        }
    )

    # Inject structured fraud typologies into ~6% of dataset (realistic temporal/graph patterns)
    injected_rows: List[Dict] = []
    tx_counter = n_rows

    # Pattern 1: Rapid Pass-through & Mule Layering chains (A -> M1 -> M2 -> CashOut)
    for k in range(18):
        base_step = int(rng.integers(15, 110))
        src = f"C{1000 + (k * 3) % n_accounts}"
        mule1 = f"C{1000 + (k * 3 + 1) % n_accounts}"
        mule2 = f"C{1000 + (k * 3 + 2) % n_accounts}"
        amt = float(np.round(rng.uniform(9200.0, 18500.0), 2))
        for hop_idx, (u, v, t_type, dt, hop_amt) in enumerate(
            [
                (src, mule1, "TRANSFER", 0, amt),
                (mule1, mule2, "TRANSFER", 1, round(amt * 0.96, 2)),
                (mule2, f"C{1000 + (k * 3 + 5) % n_accounts}", "CASH_OUT", 1, round(amt * 0.93, 2)),
            ]
        ):
            bal = round(hop_amt + rng.uniform(0.0, 120.0), 2)
            injected_rows.append(
                {
                    "TransactionID": f"DEMO_TX_{tx_counter:05d}",
                    "step": base_step + dt + hop_idx,
                    "type": t_type,
                    "amount": hop_amt,
                    "nameOrig": u,
                    "oldbalanceOrg": bal,
                    "newbalanceOrig": round(max(0.0, bal - hop_amt), 2),
                    "nameDest": v,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": hop_amt,
                    "device_id": f"DEV_ANOM_{k % 6:02d}",
                    "ip_address": f"198.51.100.{k % 12 + 1}",
                    "isFraud": 1,
                }
            )
            tx_counter += 1

    # Pattern 2: Structuring / Smurfing (multiple just-below-10000 splits in short window)
    for k in range(12):
        base_step = int(rng.integers(20, 105))
        src = f"C{1120 + k}"
        dest = f"C{1180 + k}"
        for s in range(4):
            amt = float(np.round(rng.uniform(8800.0, 9850.0), 2))
            bal = round(amt * 1.15, 2)
            injected_rows.append(
                {
                    "TransactionID": f"DEMO_TX_{tx_counter:05d}",
                    "step": base_step + (s // 2),
                    "type": "TRANSFER",
                    "amount": amt,
                    "nameOrig": src,
                    "oldbalanceOrg": bal,
                    "newbalanceOrig": round(bal - amt, 2),
                    "nameDest": dest,
                    "oldbalanceDest": round(s * amt, 2),
                    "newbalanceDest": round((s + 1) * amt, 2),
                    "device_id": f"DEV_{int(src[1:]) % len(devices):03d}",
                    "ip_address": f"10.0.{(int(src[1:]) // 25)}.{int(src[1:]) % 25 + 1}",
                    "isFraud": 1,
                }
            )
            tx_counter += 1

    # Pattern 3: Account Takeover (sudden new device + new IP + near-full balance drain)
    for k in range(25):
        base_step = int(rng.integers(30, 118))
        src = f"C{1050 + k}"
        dest = f"C{1200 + (k % 30)}"
        bal = float(np.round(rng.uniform(12000.0, 48000.0), 2))
        amt = float(np.round(bal * rng.uniform(0.95, 1.0), 2))
        injected_rows.append(
            {
                "TransactionID": f"DEMO_TX_{tx_counter:05d}",
                "step": base_step,
                "type": "CASH_OUT",
                "amount": amt,
                "nameOrig": src,
                "oldbalanceOrg": bal,
                "newbalanceOrig": round(max(0.0, bal - amt), 2),
                "nameDest": dest,
                "oldbalanceDest": 0.0,
                "newbalanceDest": amt,
                "device_id": f"DEV_ATO_{k:02d}",
                "ip_address": f"203.0.113.{k + 1}",
                "isFraud": 1,
            }
        )
        tx_counter += 1

    df_full = pd.concat([df, pd.DataFrame(injected_rows)], ignore_index=True)
    df_full = df_full.sort_values("step", kind="mergesort").reset_index(drop=True)

    schema = detect_schema(df_full, dataset_source="synthetic_demonstration")
    schema.dataset_type = "synthetic_demo"
    schema.tx_id_col = "TransactionID"
    return df_full, schema


def load_csv_from_path(file_path: str) -> Tuple[pd.DataFrame, DatasetSchema]:
    """Load and schema-validate a fraud dataset CSV from a local filesystem path.

    Avoids Streamlit browser upload size bottlenecks for large datasets (e.g. PaySim).
    """
    cleaned = file_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Please provide a non-empty path to a CSV file.")

    path = Path(cleaned)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at path: {path}")
    if not path.is_file():
        raise ValueError(f"Provided path is not a file: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.name}")

    df = pd.read_csv(path)
    if df.empty or df.shape[1] < 2:
        raise ValueError(
            f"CSV file '{path.name}' is empty or has fewer than 2 columns ({df.shape})."
        )

    schema = detect_schema(df, dataset_source="real_uploaded")
    if schema.target_col not in df.columns:
        raise ValueError(f"Detected target column '{schema.target_col}' is missing from CSV.")

    # Validate binary target values when schema/target was auto-detected
    y_num = pd.to_numeric(df[schema.target_col], errors="coerce")
    if schema.dataset_type in ("paysim", "ieee_cis") or schema.target_col.lower() in {
        "isfraud",
        "is_fraud",
        "fraud",
        "class",
        "label",
        "target",
    }:
        if y_num.dropna().empty:
            raise ValueError(
                f"Target column '{schema.target_col}' contains no numeric binary labels."
            )
        unique_vals = set(y_num.dropna().unique().tolist())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"Target column '{schema.target_col}' must be binary (0/1); found values {sorted(list(unique_vals))[:5]}."
            )

    df, schema = ensure_transaction_id(df, schema)
    return df, schema


def get_dataset_summary(df: pd.DataFrame, schema: DatasetSchema) -> Dict:
    """Compute core descriptive statistics for Dataset Overview."""
    total = int(len(df))
    y = pd.to_numeric(df[schema.target_col], errors="coerce").fillna(0).astype(int)
    fraud_count = int((y == 1).sum())
    legit_count = int((y == 0).sum())
    fraud_pct = (fraud_count / total * 100.0) if total > 0 else 0.0
    return {
        "total_records": total,
        "fraud_records": fraud_count,
        "legitimate_records": legit_count,
        "fraud_percentage": round(fraud_pct, 4),
        "raw_columns": int(df.shape[1]),
        "dataset_type": schema.dataset_type,
        "dataset_source": schema.dataset_source,
    }
