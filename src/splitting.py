# src/splitting.py
import os
import json
import logging
import hashlib

import pandas as pd


logger = logging.getLogger(__name__)


def refs_from_date(
    date_ref,
    num_months_train,
    num_months_test,
    use_microsecond_eod=False,
):
    """
    Compute train/test temporal references from a reference date.

    The reference date is interpreted as the last date of the test period.
    The function returns the start and end timestamps for the train and test
    windows, preserving the historical behavior used by the previous pipeline.

    Parameters
    ----------
    date_ref : str or pd.Timestamp
        Reference date. Usually the last timestamp in the processed dataframe.
    num_months_train : int
        Number of months included in the training period.
    num_months_test : int
        Number of months included in the test period.
    use_microsecond_eod : bool
        If True, day endings are computed as 23:59:59.999999.
        If False, day endings are computed as 23:59:59.

    Returns
    -------
    tuple
        train_date_ini, train_date_end, test_date_ini, test_date_end.
    """
    time_ref = pd.to_datetime(date_ref)

    test_date_ini = time_ref - pd.DateOffset(months=num_months_test)
    train_date_ini = test_date_ini - pd.DateOffset(months=num_months_train)

    if use_microsecond_eod:
        test_date_end = (
            time_ref.normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(microseconds=1)
        )
        train_date_end = test_date_ini - pd.Timedelta(microseconds=1)
    else:
        test_date_end = (
            time_ref.normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(seconds=1)
        )
        train_date_end = test_date_ini - pd.Timedelta(seconds=1)

    return train_date_ini, train_date_end, test_date_ini, test_date_end


def refs_from_date_train_val_test(
    date_ref,
    num_months_train,
    num_months_val,
    num_months_test,
    use_microsecond_eod=False,
):
    """
    Compute train/validation/test temporal references from a reference date.

    The reference date is interpreted as the last date of the test period.

    Temporal layout
    ---------------
    [train period] [validation period] [test period]

    Parameters
    ----------
    date_ref : str or pd.Timestamp
        Reference date. Usually the last timestamp in the processed dataframe.
    num_months_train : int
        Number of months included in the training period.
    num_months_val : int
        Number of months included in the validation period.
    num_months_test : int
        Number of months included in the test period.
    use_microsecond_eod : bool
        If True, day endings are computed as 23:59:59.999999.
        If False, day endings are computed as 23:59:59.

    Returns
    -------
    tuple
        train_ini, train_end, val_ini, val_end, test_ini, test_end.
    """
    time_ref = pd.to_datetime(date_ref)

    test_ini = time_ref - pd.DateOffset(months=num_months_test)
    val_ini = test_ini - pd.DateOffset(months=num_months_val)
    train_ini = val_ini - pd.DateOffset(months=num_months_train)

    if use_microsecond_eod:
        test_end = (
            time_ref.normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(microseconds=1)
        )
        val_end = test_ini - pd.Timedelta(microseconds=1)
        train_end = val_ini - pd.Timedelta(microseconds=1)
    else:
        test_end = (
            time_ref.normalize()
            + pd.Timedelta(days=1)
            - pd.Timedelta(seconds=1)
        )
        val_end = test_ini - pd.Timedelta(seconds=1)
        train_end = val_ini - pd.Timedelta(seconds=1)

    return train_ini, train_end, val_ini, val_end, test_ini, test_end


def _build_context_tag(cfg):
    """
    Build the context tag used in split filenames.

    The tag must remain aligned with the encoding filename logic, otherwise
    the split cache and the encoding cache may point to different experiments.
    """
    prep_cfg = cfg["preprocessing"]
    contextual_cfg = prep_cfg.get("contextual", {})

    use_ctx_features = prep_cfg.get("feature_selection", {}).get(
        "context_features",
        True,
    )

    if not use_ctx_features:
        return "_no_context"

    if not contextual_cfg.get("enabled", False):
        return "_no_context"

    parts = []

    if contextual_cfg.get("tramitador_stats", {}).get("enabled", False):
        parts.append("tram")

    if contextual_cfg.get("proyecto_stats", {}).get("enabled", False):
        parts.append("proj")

    if contextual_cfg.get("soc_stats", {}).get("enabled", False):
        parts.append("soc")

    if not parts:
        parts.append("empty")

    window_td = pd.Timedelta(contextual_cfg.get("window", "2h"))
    total_minutes = int(window_td.total_seconds() / 60)

    if total_minutes >= 60:
        window_prefix = f"{total_minutes // 60}h"
    else:
        window_prefix = f"{total_minutes}min"

    return f"_{window_prefix}_{'+'.join(parts)}"


def _build_problem_name(cfg):
    """
    Build the short problem name used in split filenames.

    Examples
    --------
    ["escalada"] -> "esc"
    ["escalada", "reportado"] -> "esc_rep"
    """
    labels = cfg["data"]["labels"]

    if len(labels) > 1:
        return "_".join([label[:3] for label in labels])

    return labels[0][:3]


def _build_split_fingerprint(df, cfg):
    """
    Build a stable fingerprint for the dataframe state used to generate a split.

    Why this is needed
    ------------------
    The split JSON is only valid for the exact dataframe produced after:
      - loading,
      - preprocessing,
      - uniformization,
      - optional contextual feature generation,
      - timestamp sorting,
      - index reset.

    If the encoded PKL is deleted but the split JSON remains, the pipeline may
    otherwise mix a stale split with a newly regenerated dataframe. This is
    especially dangerous when dynamic uniformization changes Label0 for specific
    alarms while preserving the global label distribution.

    The fingerprint includes id_alerta, timestamp, weight and Label columns.
    This detects subtle label changes even when row count, timestamp range and
    label totals are unchanged.
    """
    data_cfg = cfg["data"]
    timestamp_col = data_cfg["timestamp_col"]
    labels = data_cfg["labels"]

    label_cols = [f"Label{i}" for i in range(len(labels))]
    label_cols = [col for col in label_cols if col in df.columns]

    fingerprint_cols = [
        "id_alerta",
        timestamp_col,
        "weight",
    ] + label_cols

    fingerprint_cols = [col for col in fingerprint_cols if col in df.columns]

    signature_df = df[fingerprint_cols].copy()

    # Convert to string to make the hash robust to small dtype differences
    # such as bool vs int labels or timestamp object representations.
    for col in signature_df.columns:
        signature_df[col] = signature_df[col].astype(str)

    content_hash = hashlib.sha256(
        pd.util.hash_pandas_object(signature_df, index=True).values.tobytes()
    ).hexdigest()

    label_counts = {}

    for col in label_cols:
        counts = df[col].value_counts(dropna=False).to_dict()
        label_counts[col] = {
            str(key): int(value)
            for key, value in counts.items()
        }

    fingerprint = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "index_first": int(df.index[0]) if len(df.index) > 0 else None,
        "index_last": int(df.index[-1]) if len(df.index) > 0 else None,
        "timestamp_min": (
            str(df[timestamp_col].min())
            if timestamp_col in df.columns
            else None
        ),
        "timestamp_max": (
            str(df[timestamp_col].max())
            if timestamp_col in df.columns
            else None
        ),
        "timestamp_last": (
            str(df[timestamp_col].iloc[-1])
            if timestamp_col in df.columns and len(df) > 0
            else None
        ),
        "first_id_alerta": (
            int(df["id_alerta"].iloc[0])
            if "id_alerta" in df.columns and len(df) > 0
            else None
        ),
        "last_id_alerta": (
            int(df["id_alerta"].iloc[-1])
            if "id_alerta" in df.columns and len(df) > 0
            else None
        ),
        "label_counts": label_counts,
        "fingerprint_cols": fingerprint_cols,
        "content_hash": content_hash,
    }

    return fingerprint


def _split_fingerprint_matches(split_idx, current_fingerprint):
    """
    Check whether a cached split was generated from the current dataframe state.

    Old JSON files do not contain metadata. They are intentionally considered
    stale so the split is regenerated once and then saved with metadata.
    """
    metadata = split_idx.get("_metadata", {})
    saved_fingerprint = metadata.get("data_fingerprint")

    if saved_fingerprint is None:
        return False

    return saved_fingerprint == current_fingerprint


def _strip_split_metadata(split_idx):
    """
    Remove metadata keys before returning the split to the rest of the pipeline.

    Downstream code expects keys like train0, val0 and test0 only. Returning
    _metadata could break fold counting or split iteration logic.
    """
    return {
        key: value
        for key, value in split_idx.items()
        if not key.startswith("_")
    }


def _validate_split(split_idx, split_file, months_val, df):
    """
    Validate a loaded split JSON against the current dataframe size.

    This validation checks structural consistency only. It does not check that
    the split was generated from the current dataframe state; that is handled
    separately by the dataframe fingerprint.
    """
    if months_val <= 0:
        required_keys = ["train0", "test0"]
    else:
        required_keys = ["train0", "val0", "test0"]

    for key in required_keys:
        if key not in split_idx:
            raise ValueError(
                f"Invalid split file: missing key '{key}' in {split_file}"
            )

        if not isinstance(split_idx[key], list):
            raise ValueError(
                f"Invalid split file: key '{key}' is not a list in {split_file}"
            )

    all_idx = []

    for key in required_keys:
        all_idx.extend(split_idx[key])

    if len(all_idx) == 0:
        raise ValueError(
            f"Invalid split file: all split partitions are empty in {split_file}"
        )

    min_idx = min(all_idx)
    max_idx = max(all_idx)

    if min_idx < 0 or max_idx >= len(df):
        raise ValueError(
            "Invalid split file: indices are out of range for the current "
            f"dataframe. len(df)={len(df)}, min_idx={min_idx}, max_idx={max_idx}"
        )

    # Check that train/val/test partitions are disjoint.
    split_sets = {
        key: set(split_idx[key])
        for key in required_keys
    }

    overlaps = []

    for pos, key_left in enumerate(required_keys):
        for key_right in required_keys[pos + 1:]:
            intersection = split_sets[key_left].intersection(split_sets[key_right])

            if intersection:
                overlaps.append(
                    (key_left, key_right, len(intersection))
                )

    if overlaps:
        raise ValueError(
            f"Invalid split file: overlapping partitions found: {overlaps}"
        )


def _save_split(split_file, split_idx, current_fingerprint, cfg, dataset_name, problem_name, context_tag, months_val):
    """
    Save a split JSON together with dataframe compatibility metadata.
    """
    split_idx_to_save = dict(split_idx)

    split_idx_to_save["_metadata"] = {
        "data_fingerprint": current_fingerprint,
        "split_kind": "train_val_test" if months_val > 0 else "train_test",
        "dataset_name": dataset_name,
        "problem_name": problem_name,
        "context_tag": context_tag,
        "date_ref": str(cfg["data"].get("date_ref", "last")),
        "months_train": int(cfg["data"]["months_train"]),
        "months_val": int(cfg["data"].get("months_val", 0) or 0),
        "months_test": int(cfg["data"]["months_test"]),
    }

    with open(split_file, "w", encoding="utf-8") as file:
        json.dump(split_idx_to_save, file, indent=2, ensure_ascii=False)

    logger.info("Split guardado en: %s", split_file)


def get_or_create_split(df, cfg):
    """
    Generate or load temporal train/test or train/val/test splits.

    Backward compatible behavior
    ----------------------------
    If cfg["data"].get("months_val") is missing or 0, the function returns:

        {"train0": [...], "test0": [...]}

    Optional validation behavior
    ----------------------------
    If months_val > 0, the function returns:

        {"train0": [...], "val0": [...], "test0": [...]}

    Cache safety
    ------------
    Existing split JSON files are only reused when their stored dataframe
    fingerprint matches the current dataframe. This prevents stale split
    indices from being reused after regenerating preprocessing, uniformization
    or labels.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe after loading, preprocessing, uniformization and optional
        contextual feature generation.
    cfg : dict
        Full YAML configuration loaded as a dictionary.

    Returns
    -------
    dict
        Clean split dictionary without metadata keys.
    """
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]

    timestamp_col = data_cfg["timestamp_col"]
    
    if timestamp_col not in df.columns:
        raise KeyError(f"Timestamp column '{timestamp_col}' not found in df.")

    # The split contract requires a timestamp-sorted dataframe.
    # In normal operation, training.py already provides this order. This fallback
    # preserves backward compatibility if get_or_create_split is called directly.
    if not df[timestamp_col].is_monotonic_increasing:
        logger.warning(
            "Dataframe received by get_or_create_split is not sorted by %s. "
            "Sorting it here to preserve backward compatibility.",
            timestamp_col,
        )
        df = df.sort_values(by=timestamp_col, kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    current_fingerprint = _build_split_fingerprint(df, cfg)

    months_train = int(data_cfg["months_train"])
    months_test = int(data_cfg["months_test"])
    months_val = int(data_cfg.get("months_val", 0) or 0)

    problem_name = _build_problem_name(cfg)
    context_tag = _build_context_tag(cfg)

    logger.info("Tag de contexto para split: %s", context_tag)

    dataset_name = os.path.basename(paths_cfg["data_raw"]).split(".")[0]

    split_dir = os.path.join(paths_cfg["model_root"], "split_idx")
    os.makedirs(split_dir, exist_ok=True)

    if months_val > 0:
        split_file = os.path.join(
            split_dir,
            f"split_idx_train_val_test_{problem_name}_{dataset_name}{context_tag}.json",
        )
    else:
        split_file = os.path.join(
            split_dir,
            f"split_idx_train_test_{problem_name}_{dataset_name}{context_tag}.json",
        )

    # ------------------------------------------------------------------
    # 1) Load an existing split only when it is structurally valid and
    #    was generated from the same dataframe state.
    # ------------------------------------------------------------------
    if os.path.exists(split_file):
        logger.info("Cargando split existente desde: %s", split_file)

        with open(split_file, "r", encoding="utf-8") as file:
            split_idx = json.load(file)

        try:
            _validate_split(
                split_idx=split_idx,
                split_file=split_file,
                months_val=months_val,
                df=df,
            )

            if _split_fingerprint_matches(split_idx, current_fingerprint):
                split_idx_clean = _strip_split_metadata(split_idx)

                if months_val > 0:
                    logger.info(
                        "Split cargado → Train: %s | Val: %s | Test: %s alarmas",
                        f"{len(split_idx_clean['train0']):,}",
                        f"{len(split_idx_clean['val0']):,}",
                        f"{len(split_idx_clean['test0']):,}",
                    )
                else:
                    logger.info(
                        "Split cargado → Train: %s | Test: %s alarmas",
                        f"{len(split_idx_clean['train0']):,}",
                        f"{len(split_idx_clean['test0']):,}",
                    )

                return split_idx_clean

            logger.warning(
                "Split existente obsoleto o sin metadatos compatibles. "
                "Se regenerará para evitar mezclar índices antiguos con un "
                "dataframe preprocesado/uniformizado nuevo."
            )

        except ValueError as exc:
            logger.warning(
                "Split existente inválido para el dataframe actual. "
                "Se regenerará. Motivo: %s",
                exc,
            )

    # ------------------------------------------------------------------
    # 2) Generate a new temporal split.
    # ------------------------------------------------------------------
    logger.info("Generando nueva división temporal")

    date_ref = data_cfg.get("date_ref", "last")

    if date_ref == "last":
        # Since the dataframe was sorted, iloc[-1] is the latest timestamp.
        date_ref = df[timestamp_col].iloc[-1]
        logger.info(
            "Fecha de referencia (último timestamp): %s",
            pd.to_datetime(date_ref).date(),
        )

    if months_val > 0:
        train_ini, train_end, val_ini, val_end, test_ini, test_end = (
            refs_from_date_train_val_test(
                date_ref=date_ref,
                num_months_train=months_train,
                num_months_val=months_val,
                num_months_test=months_test,
                use_microsecond_eod=False,
            )
        )

        mask_train = (
            (df[timestamp_col] >= train_ini)
            & (df[timestamp_col] <= train_end)
        )
        mask_val = (
            (df[timestamp_col] >= val_ini)
            & (df[timestamp_col] <= val_end)
        )
        mask_test = (
            (df[timestamp_col] >= test_ini)
            & (df[timestamp_col] <= test_end)
        )

        if mask_train.sum() == 0 or mask_val.sum() == 0 or mask_test.sum() == 0:
            raise ValueError(
                "At least one partition is empty. Check "
                "months_train/months_val/months_test/date_ref."
            )

        logger.info(
            "Período de entrenamiento: %s → %s",
            df[mask_train][timestamp_col].iloc[0].date(),
            df[mask_train][timestamp_col].iloc[-1].date(),
        )
        logger.info(
            "Período de validación:    %s → %s",
            df[mask_val][timestamp_col].iloc[0].date(),
            df[mask_val][timestamp_col].iloc[-1].date(),
        )
        logger.info(
            "Período de test:          %s → %s",
            df[mask_test][timestamp_col].iloc[0].date(),
            df[mask_test][timestamp_col].iloc[-1].date(),
        )

        split_idx = {
            "train0": df[mask_train].index.tolist(),
            "val0": df[mask_val].index.tolist(),
            "test0": df[mask_test].index.tolist(),
        }

        logger.info(
            "Nuevo split → Train: %s | Val: %s | Test: %s alarmas",
            f"{len(split_idx['train0']):,}",
            f"{len(split_idx['val0']):,}",
            f"{len(split_idx['test0']):,}",
        )

    else:
        train_ini, train_end, test_ini, test_end = refs_from_date(
            date_ref=date_ref,
            num_months_train=months_train,
            num_months_test=months_test,
            use_microsecond_eod=False,
        )

        mask_train = (
            (df[timestamp_col] >= train_ini)
            & (df[timestamp_col] <= train_end)
        )
        mask_test = (
            (df[timestamp_col] >= test_ini)
            & (df[timestamp_col] <= test_end)
        )

        if mask_train.sum() == 0 or mask_test.sum() == 0:
            raise ValueError(
                "At least one partition is empty. Check "
                "months_train/months_test/date_ref."
            )

        logger.info(
            "Período de entrenamiento: %s → %s",
            df[mask_train][timestamp_col].iloc[0].date(),
            df[mask_train][timestamp_col].iloc[-1].date(),
        )
        logger.info(
            "Período de test:          %s → %s",
            df[mask_test][timestamp_col].iloc[0].date(),
            df[mask_test][timestamp_col].iloc[-1].date(),
        )

        split_idx = {
            "train0": df[mask_train].index.tolist(),
            "test0": df[mask_test].index.tolist(),
        }

        logger.info(
            "Nuevo split → Train: %s | Test: %s alarmas",
            f"{len(split_idx['train0']):,}",
            f"{len(split_idx['test0']):,}",
        )

    # ------------------------------------------------------------------
    # 3) Save the split together with the dataframe fingerprint.
    # ------------------------------------------------------------------
    _save_split(
        split_file=split_file,
        split_idx=split_idx,
        current_fingerprint=current_fingerprint,
        cfg=cfg,
        dataset_name=dataset_name,
        problem_name=problem_name,
        context_tag=context_tag,
        months_val=months_val,
    )

    return split_idx