# src/splitting.py
import os
import json
import logging
from typing import Dict, Tuple
import pandas as pd

logger = logging.getLogger(__name__)


def refs_from_date(
    date_ref: str | pd.Timestamp,
    num_months_train: int,
    num_months_test: int,
    use_microsecond_eod: bool = False
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Computes the start/end timestamps for train and test windows given a reference date.
    Returns: (train_ini, train_end, test_ini, test_end)
    """
    time_ref = pd.to_datetime(date_ref)
    test_date_ini = time_ref - pd.DateOffset(months=num_months_test)
    train_date_ini = test_date_ini - pd.DateOffset(months=num_months_train)

    if use_microsecond_eod:
        test_date_end = time_ref.normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        train_date_end = test_date_ini - pd.Timedelta(microseconds=1)
    else:
        test_date_end = time_ref.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        train_date_end = test_date_ini - pd.Timedelta(seconds=1)

    return train_date_ini, train_date_end, test_date_ini, test_date_end


def refs_from_date_train_val_test(
    date_ref: str | pd.Timestamp,
    num_months_train: int,
    num_months_val: int,
    num_months_test: int,
    use_microsecond_eod: bool = False
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Computes the start/end timestamps for train/val/test windows given a reference date.

    Layout (temporal, strict):
        [train ...][val ...][test ...]  -> date_ref is the end of test

    Returns
    -------
    (train_ini, train_end, val_ini, val_end, test_ini, test_end)
    """
    time_ref = pd.to_datetime(date_ref)

    test_ini = time_ref - pd.DateOffset(months=num_months_test)
    val_ini = test_ini - pd.DateOffset(months=num_months_val)
    train_ini = val_ini - pd.DateOffset(months=num_months_train)

    if use_microsecond_eod:
        test_end = time_ref.normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        val_end = test_ini - pd.Timedelta(microseconds=1)
        train_end = val_ini - pd.Timedelta(microseconds=1)
    else:
        test_end = time_ref.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        val_end = test_ini - pd.Timedelta(seconds=1)
        train_end = val_ini - pd.Timedelta(seconds=1)

    return train_ini, train_end, val_ini, val_end, test_ini, test_end


def get_or_create_split(df: pd.DataFrame, cfg: dict) -> Dict[str, list]:
    """
    Generates or loads temporal splits.

    Backward compatible behavior:
    - If cfg["data"].get("months_val") is missing or 0:
        returns {"train0": [...], "test0": [...]}
        and uses the historical filename pattern split_idx_train_test_...

    New behavior (optional):
    - If months_val > 0:
        returns {"train0": [...], "val0": [...], "test0": [...]}
        and uses split_idx_train_val_test_... filename pattern.

    Notes
    -----
    - The DataFrame is explicitly sorted by timestamp before any split logic.
      This guarantees deterministic splits regardless of prior processing order.
    - When loading a cached split, we validate:
        * required keys exist
        * indices are in-range for the current df
        * partitions are disjoint
      We do NOT require max_idx == len(df)-1 because temporal windows may not
      cover the entire dataset.
    """
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]["contextual"]
    timestamp_col = data_cfg["timestamp_col"]
    labels = data_cfg["labels"]

    if timestamp_col not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_col}' not found in df.")

    # ------------------------------------------------------------------
    # Deterministic ordering (critical for reproducibility)
    # ------------------------------------------------------------------
    df = df.sort_values(by=timestamp_col).reset_index(drop=True)

    months_train = int(data_cfg["months_train"])
    months_test = int(data_cfg["months_test"])
    months_val = int(data_cfg.get("months_val", 0) or 0)

    # Problem short name (e.g., "esc", "rep", "esc_rep")
    problem_name = "_".join([lbl[:3] for lbl in labels]) if len(labels) > 1 else labels[0][:3]

    # Context tag (same logic as encoding.py)
    if not prep_cfg.get("enabled", False):
        context_tag = "_no_context"
    else:
        parts = []
        if prep_cfg.get("tramitador_stats", {}).get("enabled", False):
            parts.append("tram")
        if prep_cfg.get("proyecto_stats", {}).get("enabled", False):
            parts.append("proj")
        if prep_cfg.get("soc_stats", {}).get("enabled", False):
            parts.append("soc")
        if not parts:
            parts.append("empty")

        window_td = pd.Timedelta(prep_cfg.get("window", "2h"))
        total_minutes = int(window_td.total_seconds() / 60)
        window_prefix = f"{total_minutes // 60}h" if total_minutes >= 60 else f"{total_minutes}min"
        context_tag = f"_{window_prefix}_{'+'.join(parts)}"

    logger.info(f"Tag de contexto para split: {context_tag}")

    dataset_name = os.path.basename(cfg["paths"]["data_raw"]).split(".")[0]

    split_dir = os.path.join(paths_cfg["model_root"], "split_idx")
    os.makedirs(split_dir, exist_ok=True)

    # Choose filename pattern based on whether we have validation
    if months_val > 0:
        split_file = os.path.join(
            split_dir,
            f"split_idx_train_val_test_{problem_name}_{dataset_name}{context_tag}.json"
        )
    else:
        split_file = os.path.join(
            split_dir,
            f"split_idx_train_test_{problem_name}_{dataset_name}{context_tag}.json"
        )

    # ------------------------------------------------------------------
    # Helper: validate loaded split
    # ------------------------------------------------------------------
    def _validate_split(split_idx: dict) -> None:
        required_keys = ["train0", "test0"] if months_val <= 0 else ["train0", "val0", "test0"]
        for k in required_keys:
            if k not in split_idx:
                raise ValueError(f"Archivo de split inválido: falta la clave '{k}' en {split_file}")

        # Flatten indices and basic range checks
        all_idx = []
        for k in required_keys:
            if not isinstance(split_idx[k], list):
                raise ValueError(f"Archivo de split inválido: '{k}' no es una lista en {split_file}")
            all_idx.extend(split_idx[k])

        if len(all_idx) == 0:
            raise ValueError(f"Archivo de split inválido: particiones vacías en {split_file}")

        min_idx = min(all_idx)
        max_idx = max(all_idx)
        if min_idx < 0 or max_idx >= len(df):
            raise ValueError(
                f"Archivo de split inválido: índices fuera de rango para df actual (len={len(df)}). "
                f"Min={min_idx}, Max={max_idx}"
            )

        # Disjointness (no overlaps)
        sets = {k: set(split_idx[k]) for k in required_keys}
        overlaps = []
        for i, k1 in enumerate(required_keys):
            for k2 in required_keys[i + 1:]:
                inter = sets[k1].intersection(sets[k2])
                if inter:
                    overlaps.append((k1, k2, len(inter)))
        if overlaps:
            raise ValueError(f"Archivo de split inválido: solapamientos entre particiones: {overlaps}")

    # ------------------------------------------------------------------
    # 1) Load existing split if present
    # ------------------------------------------------------------------
    if os.path.exists(split_file):
        logger.info(f"Cargando split existente desde: {split_file}")
        with open(split_file, "r") as f:
            split_idx = json.load(f)

        _validate_split(split_idx)

        if months_val > 0:
            logger.info(
                f"Split cargado → Train: {len(split_idx['train0']):,} | "
                f"Val: {len(split_idx['val0']):,} | Test: {len(split_idx['test0']):,} alarmas"
            )
        else:
            logger.info(
                f"Split cargado → Train: {len(split_idx['train0']):,} | "
                f"Test: {len(split_idx['test0']):,} alarmas"
            )

        return split_idx

    # ------------------------------------------------------------------
    # 2) Generate new temporal split
    # ------------------------------------------------------------------
    logger.info("Generando nueva división temporal")
    date_ref = data_cfg.get("date_ref", "last")
    if date_ref == "last":
        # With sorted df, this is guaranteed to be the latest timestamp
        date_ref = df[timestamp_col].iloc[-1]
        logger.info(f"Fecha de referencia (último timestamp): {pd.to_datetime(date_ref).date()}")

    if months_val > 0:
        train_ini, train_end, val_ini, val_end, test_ini, test_end = refs_from_date_train_val_test(
            date_ref=date_ref,
            num_months_train=months_train,
            num_months_val=months_val,
            num_months_test=months_test,
            use_microsecond_eod=False
        )

        mask_train = (df[timestamp_col] >= train_ini) & (df[timestamp_col] <= train_end)
        mask_val = (df[timestamp_col] >= val_ini) & (df[timestamp_col] <= val_end)
        mask_test = (df[timestamp_col] >= test_ini) & (df[timestamp_col] <= test_end)

        # Sanity: ensure non-empty partitions
        if mask_train.sum() == 0 or mask_val.sum() == 0 or mask_test.sum() == 0:
            raise ValueError(
                "Alguna partición (train/val/test) ha quedado vacía. "
                "Revisa months_train/months_val/months_test/date_ref."
            )

        logger.info(
            f"Período de entrenamiento: {df[mask_train][timestamp_col].iloc[0].date()} → "
            f"{df[mask_train][timestamp_col].iloc[-1].date()}"
        )
        logger.info(
            f"Período de validación:    {df[mask_val][timestamp_col].iloc[0].date()} → "
            f"{df[mask_val][timestamp_col].iloc[-1].date()}"
        )
        logger.info(
            f"Período de test:          {df[mask_test][timestamp_col].iloc[0].date()} → "
            f"{df[mask_test][timestamp_col].iloc[-1].date()}"
        )

        split_idx = {
            "train0": df[mask_train].index.tolist(),
            "val0": df[mask_val].index.tolist(),
            "test0": df[mask_test].index.tolist()
        }

        logger.info(
            f"Nuevo split → Train: {len(split_idx['train0']):,} | "
            f"Val: {len(split_idx['val0']):,} | Test: {len(split_idx['test0']):,} alarmas"
        )

    else:
        # Old behavior: only train/test
        train_ini, train_end, test_ini, test_end = refs_from_date(
            date_ref=date_ref,
            num_months_train=months_train,
            num_months_test=months_test,
            use_microsecond_eod=False
        )

        mask_train = (df[timestamp_col] >= train_ini) & (df[timestamp_col] <= train_end)
        mask_test = (df[timestamp_col] >= test_ini) & (df[timestamp_col] <= test_end)

        if mask_train.sum() == 0 or mask_test.sum() == 0:
            raise ValueError(
                "Alguna partición (train/test) ha quedado vacía. "
                "Revisa months_train/months_test/date_ref."
            )

        logger.info(
            f"Período de entrenamiento: {df[mask_train][timestamp_col].iloc[0].date()} → "
            f"{df[mask_train][timestamp_col].iloc[-1].date()}"
        )
        logger.info(
            f"Período de test:          {df[mask_test][timestamp_col].iloc[0].date()} → "
            f"{df[mask_test][timestamp_col].iloc[-1].date()}"
        )

        split_idx = {
            "train0": df[mask_train].index.tolist(),
            "test0": df[mask_test].index.tolist()
        }

        logger.info(
            f"Nuevo split → Train: {len(split_idx['train0']):,} | Test: {len(split_idx['test0']):,} alarmas"
        )

    # ------------------------------------------------------------------
    # 3) Save split for reproducibility
    # ------------------------------------------------------------------
    with open(split_file, "w") as f:
        json.dump(split_idx, f, indent=2)
    logger.info(f"Split guardado en: {split_file}")

    return split_idx