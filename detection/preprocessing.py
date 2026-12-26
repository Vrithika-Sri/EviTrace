"""Configurable, leakage-free preprocessing for fraud detection datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from config import RANDOM_SEED
from detection.dataset_manager import DatasetSchema


@dataclass
class PreparedDataset:
    """Holds leakage-free train/test arrays plus metadata and original test records."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    numeric_features: List[str]
    categorical_features: List[str]
    excluded_columns: List[str]
    split_strategy: str  # "time_aware" | "stratified"
    train_indices: np.ndarray
    test_indices: np.ndarray
    df_full: pd.DataFrame
    df_test_unlabeled: pd.DataFrame
    scale_pos_weight: float
    random_seed: int
    original_row_count: int = 0
    sampled_row_count: int = 0
    sampling_strategy: str = "none"
    time_range: Optional[Dict[str, Any]] = None


def _allocate_proportional_counts(group_counts: pd.Series, target_total: int) -> Dict[Any, int]:
    """Allocate integer sample counts proportionally across groups using largest remainder."""
    total = int(group_counts.sum())
    if total == 0 or target_total <= 0:
        return {k: 0 for k in group_counts.index}
    if target_total >= total:
        return {k: int(v) for k, v in group_counts.items()}

    exact = (group_counts / total) * target_total
    floors = np.floor(exact).astype(int)
    remainders = exact - floors
    shortfall = int(target_total - floors.sum())
    if shortfall > 0:
        order = remainders.sort_values(ascending=False).index.tolist()
        for k in order[:shortfall]:
            floors[k] += 1
    return {k: int(floors[k]) for k in group_counts.index}


def _sample_temporal_representative(
    df: pd.DataFrame,
    ts_series: pd.Series,
    target_col: str,
    max_rows: int,
    random_seed: int,
) -> pd.DataFrame:
    """Sample max_rows while preserving time-range coverage and class prevalence."""
    rng = np.random.default_rng(random_seed)
    n_total = len(df)
    y = df[target_col].values

    n_unique_ts = int(ts_series.nunique(dropna=True))
    n_bins = min(20, max(2, n_unique_ts))
    bins = pd.qcut(ts_series.rank(method="first"), q=n_bins, labels=False, duplicates="drop")

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    n_pos_target = min(n_pos, max(min(4, n_pos), int(round(max_rows * (n_pos / n_total)))))
    n_neg_target = min(n_neg, max_rows - n_pos_target)

    chosen_idx: List[int] = []
    for cls_val, cls_target in [(1, n_pos_target), (0, n_neg_target)]:
        cls_mask = y == cls_val
        if cls_target <= 0 or not cls_mask.any():
            continue
        cls_bins = bins[cls_mask]
        bin_counts = cls_bins.value_counts().sort_index()
        alloc = _allocate_proportional_counts(bin_counts, cls_target)
        for b_id, take_n in alloc.items():
            if take_n <= 0:
                continue
            pool = df.index[cls_mask & (bins == b_id)].to_numpy()
            if take_n >= len(pool):
                chosen_idx.extend(pool.tolist())
            else:
                picked = rng.choice(pool, size=take_n, replace=False)
                chosen_idx.extend(picked.tolist())

    sampled = df.loc[sorted(chosen_idx)].copy()
    # Re-sort chronologically by timestamp
    sampled = (
        sampled.assign(_sort_ts=ts_series.loc[sampled.index])
        .sort_values("_sort_ts", kind="mergesort")
        .drop(columns=["_sort_ts"])
        .reset_index(drop=True)
    )
    return sampled


def _engineer_safe_features(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Create non-leaky domain features strictly from transaction attributes (never labels)."""
    out = df.copy()
    if schema.orig_old_bal_col and schema.orig_new_bal_col and schema.amount_col:
        if all(
            c in out.columns
            for c in [schema.orig_old_bal_col, schema.orig_new_bal_col, schema.amount_col]
        ):
            old_b = pd.to_numeric(out[schema.orig_old_bal_col], errors="coerce").fillna(0.0)
            new_b = pd.to_numeric(out[schema.orig_new_bal_col], errors="coerce").fillna(0.0)
            amt = pd.to_numeric(out[schema.amount_col], errors="coerce").fillna(0.0)
            out["orig_balance_diff"] = old_b - new_b
            out["orig_drain_ratio"] = np.where(old_b > 0, amt / (old_b + 1e-6), 0.0)
            out["orig_balance_error"] = old_b - amt - new_b

    if schema.dest_old_bal_col and schema.dest_new_bal_col and schema.amount_col:
        if all(
            c in out.columns
            for c in [schema.dest_old_bal_col, schema.dest_new_bal_col, schema.amount_col]
        ):
            d_old = pd.to_numeric(out[schema.dest_old_bal_col], errors="coerce").fillna(0.0)
            d_new = pd.to_numeric(out[schema.dest_new_bal_col], errors="coerce").fillna(0.0)
            amt = pd.to_numeric(out[schema.amount_col], errors="coerce").fillna(0.0)
            out["dest_balance_diff"] = d_new - d_old
            out["dest_balance_error"] = d_old + amt - d_new

    return out


def preprocess_dataset(
    df: pd.DataFrame,
    schema: DatasetSchema,
    test_size: float = 0.25,
    random_seed: int = RANDOM_SEED,
    drop_high_cardinality_ids: bool = True,
    max_rows_for_speed: Optional[int] = None,
) -> PreparedDataset:
    """Preprocess fraud dataset with strict target-leakage prevention and reproducible split.

    - Removes target column, transaction ID, and known leaky columns from model features.
    - Optionally removes raw high-cardinality account identifiers from ML features (while keeping
      them in df_full/df_test_unlabeled for downstream Retriever/Graph agents).
    - Uses time-aware split when timestamp_col is numeric/parseable and monotonic/sortable;
      falls back to stratified split otherwise.
    - Fits imputers, scalers, and encoders ONLY on X_train to eliminate data leakage.
    """
    work_df = df.copy()

    # Coerce target to binary 0/1
    work_df[schema.target_col] = (
        pd.to_numeric(work_df[schema.target_col], errors="coerce").fillna(0).astype(int)
    )
    work_df[schema.target_col] = (work_df[schema.target_col] > 0).astype(int)

    original_row_count = int(len(work_df))
    sampling_strategy = "none"
    orig_ts_min = None
    orig_ts_max = None
    has_valid_ts = False
    if schema.timestamp_col and schema.timestamp_col in work_df.columns:
        ts_full = pd.to_numeric(work_df[schema.timestamp_col], errors="coerce")
        if ts_full.notna().sum() >= int(0.9 * len(work_df)) and ts_full.nunique() > 5:
            has_valid_ts = True
            orig_ts_min = float(ts_full.min())
            orig_ts_max = float(ts_full.max())

    if max_rows_for_speed and len(work_df) > max_rows_for_speed:
        if has_valid_ts:
            ts_full = pd.to_numeric(work_df[schema.timestamp_col], errors="coerce")
            work_df = _sample_temporal_representative(
                work_df,
                ts_series=ts_full,
                target_col=schema.target_col,
                max_rows=int(max_rows_for_speed),
                random_seed=random_seed,
            )
            sampling_strategy = "time_bucketed_stratified"
        else:
            work_df, _ = train_test_split(
                work_df,
                train_size=max_rows_for_speed,
                stratify=work_df[schema.target_col],
                random_state=random_seed,
            )
            work_df = work_df.reset_index(drop=True)
            sampling_strategy = "stratified"

    sampled_row_count = int(len(work_df))

    work_df = _engineer_safe_features(work_df, schema)

    # Identify columns to exclude from model features to prevent target leakage / ID memorization
    excluded: List[str] = [schema.target_col]
    if schema.tx_id_col and schema.tx_id_col in work_df.columns:
        excluded.append(schema.tx_id_col)
    for col in schema.leaky_cols:
        if col in work_df.columns and col not in excluded:
            excluded.append(col)

    if drop_high_cardinality_ids:
        for id_like in [
            schema.orig_account_col,
            schema.dest_account_col,
            schema.ip_col,
            schema.device_col,
        ]:
            if id_like and id_like in work_df.columns and id_like not in excluded:
                # Only drop if high cardinality (> 30 unique values) so low-cardinality device types remain
                if work_df[id_like].nunique(dropna=True) > 30:
                    excluded.append(id_like)

    # Determine split strategy: time-aware vs stratified
    split_strategy = "stratified"
    if schema.timestamp_col and schema.timestamp_col in work_df.columns:
        ts_num = pd.to_numeric(work_df[schema.timestamp_col], errors="coerce")
        if ts_num.notna().sum() >= int(0.9 * len(work_df)) and ts_num.nunique() > 5:
            work_df = work_df.assign(_sort_ts=ts_num).sort_values(
                "_sort_ts", kind="mergesort"
            ).drop(columns=["_sort_ts"]).reset_index(drop=True)
            split_idx = int((1.0 - test_size) * len(work_df))
            # Ensure both splits contain at least one positive class; otherwise fall back to stratified
            y_all = work_df[schema.target_col].values
            if y_all[:split_idx].sum() >= 2 and y_all[split_idx:].sum() >= 2:
                split_strategy = "time_aware"
                train_idx = np.arange(0, split_idx)
                test_idx = np.arange(split_idx, len(work_df))

    if split_strategy == "stratified":
        indices = np.arange(len(work_df))
        y_all = work_df[schema.target_col].values
        strat = y_all if len(np.unique(y_all)) > 1 and min(np.bincount(y_all)) >= 2 else None
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_seed,
            stratify=strat,
        )
        train_idx = np.sort(train_idx)
        test_idx = np.sort(test_idx)

    feature_cols = [c for c in work_df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No valid feature columns remain after excluding ID and target columns.")

    X_df = work_df[feature_cols].copy()
    y_all = work_df[schema.target_col].values

    numeric_features: List[str] = []
    categorical_features: List[str] = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(X_df[col]):
            numeric_features.append(col)
        else:
            # Try numeric coercion if most values are numeric
            coerced = pd.to_numeric(X_df[col], errors="coerce")
            if coerced.notna().sum() > 0.85 * len(X_df):
                X_df[col] = coerced
                numeric_features.append(col)
            else:
                X_df[col] = X_df[col].astype(str)
                categorical_features.append(col)

    transformers = []
    if numeric_features:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_features))

    if categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    X_train_df = X_df.iloc[train_idx]
    X_test_df = X_df.iloc[test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # Fit ONLY on training data
    X_train = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_df), dtype=np.float32)
    feature_names = numeric_features + categorical_features

    pos_count = max(1, int((y_train == 1).sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    scale_pos_weight = float(neg_count / pos_count)

    # Create unlabeled copy of test rows for downstream investigation agents (NEVER pass target!)
    df_test_unlabeled = work_df.iloc[test_idx].drop(columns=[schema.target_col]).copy()
    if schema.leaky_cols:
        df_test_unlabeled = df_test_unlabeled.drop(
            columns=[c for c in schema.leaky_cols if c in df_test_unlabeled.columns]
        )

    time_range_meta: Optional[Dict[str, Any]] = None
    if has_valid_ts:
        ts_after = pd.to_numeric(work_df[schema.timestamp_col], errors="coerce")
        time_range_meta = {
            "column": schema.timestamp_col,
            "original_min": orig_ts_min,
            "original_max": orig_ts_max,
            "sampled_min": float(ts_after.min()),
            "sampled_max": float(ts_after.max()),
            "train_min": float(ts_after.iloc[train_idx].min()),
            "train_max": float(ts_after.iloc[train_idx].max()),
            "test_min": float(ts_after.iloc[test_idx].min()),
            "test_max": float(ts_after.iloc[test_idx].max()),
        }

    return PreparedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        excluded_columns=excluded,
        split_strategy=split_strategy,
        train_indices=train_idx,
        test_indices=test_idx,
        df_full=work_df,
        df_test_unlabeled=df_test_unlabeled,
        scale_pos_weight=scale_pos_weight,
        random_seed=random_seed,
        original_row_count=original_row_count,
        sampled_row_count=sampled_row_count,
        sampling_strategy=sampling_strategy,
        time_range=time_range_meta,
    )
