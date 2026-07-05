# src/encoding.py
import os
import logging
import pickle

import pandas as pd

from libraries.uc3mcod2 import func_encoding2

logger = logging.getLogger(__name__)


def _clone_cfg(cfg):
    """
    Deep-copy a config dictionary using pickle serialization.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Deep-copied configuration.
    """
    return pickle.loads(pickle.dumps(cfg))


def _normalize_split_indices(split_idx):
    """
    Normalize split index containers to plain Python int lists.

    Metadata keys starting with "_" are ignored. This prevents accidental
    propagation of split JSON metadata into encoding logic.

    Parameters
    ----------
    split_idx : dict
        Dictionary with split keys such as train0, test0, val0 and optionally
        metadata keys.

    Returns
    -------
    dict
        Normalized split dictionary without metadata keys.
    """
    normalized = {}

    for key, values in split_idx.items():
        if key.startswith("_"):
            continue

        if values is None:
            normalized[key] = []
        else:
            normalized[key] = [int(v) for v in values]

    return normalized

def _validate_split_indices(split_idx, n_rows):
    """
    Validate that split indices are positional indices for the current dataframe.

    The encoding stage expects split indices to refer to row positions of the
    dataframe that is passed to func_encoding2. This function checks:
    - non-empty split,
    - index range,
    - no overlap between partitions.

    Parameters
    ----------
    split_idx : dict
        Normalized split dictionary.
    n_rows : int
        Number of rows in the dataframe.
    """
    all_indices = []
    split_sets = {}

    for key, values in split_idx.items():
        if key.startswith("_"):
            continue

        split_sets[key] = set(values)
        all_indices.extend(values)

    if not all_indices:
        raise ValueError("split_idx is empty. Cannot encode an empty split.")

    min_idx = min(all_indices)
    max_idx = max(all_indices)

    if min_idx < 0 or max_idx >= n_rows:
        raise ValueError(
            "split_idx contains indices outside the dataframe range. "
            f"n_rows={n_rows}, min_idx={min_idx}, max_idx={max_idx}"
        )

    split_keys = list(split_sets.keys())

    for pos, key_left in enumerate(split_keys):
        for key_right in split_keys[pos + 1:]:
            overlap = split_sets[key_left].intersection(split_sets[key_right])

            if overlap:
                raise ValueError(
                    "split_idx contains overlapping partitions: "
                    f"{key_left} and {key_right} share {len(overlap)} rows."
                )


def _build_uniform_tag(cfg):
    """
    Build a compact filename tag for the uniform preprocessing configuration.

    The encoded dataset must depend on preprocessing.uniform.enabled because
    this option changes the generated sample weights and/or the effective
    preprocessing applied before encoding.

    Parameters
    ----------
    cfg : dict
        Full configuration dictionary.

    Returns
    -------
    str
        Filename-safe tag describing the uniform preprocessing status.
    """
    uniform_cfg = cfg.get("preprocessing", {}).get("uniform", {}) or {}

    if not bool(uniform_cfg.get("enabled", False)):
        return "_label_orig"

    scope = uniform_cfg.get("scope", "global")

    if scope == "global":
        return "_label_std_global"

    if scope == "train_only":
        return "_label_std_train_only"

    raise ValueError(
        "Unsupported preprocessing.uniform.scope. "
        "Expected 'global' or 'train_only', got "
        f"{scope!r}."
    )

def get_or_create_encoding(
    df=None,
    split_idx=None,
    cfg=None,
    force_recompute=False
):
    """
    Encode the dataset according to feature_selection.

    Return formats
    --------------
    1) feature_mode="global"
       - no val: coded
       - with val: (coded_sel, coded_final)

    2) feature_mode="ensemble" (alarm + context)
       - no val: (coded_alarm, coded_context)
       - with val: ((coded_alarm_sel, coded_ctx_sel), (coded_alarm_final, coded_ctx_final))
    """
    if cfg is None:
        raise ValueError("cfg es obligatorio")

    feat_sel = cfg["preprocessing"].get("feature_selection", {})
    use_alarm = feat_sel.get("alarm_features", True)
    use_ctx = feat_sel.get("context_features", True)

    if not use_alarm and not use_ctx:
        raise ValueError("Al menos uno de alarm_features o context_features debe estar activado")

    feature_mode = cfg["training"].get("feature_mode", "global")

    # Decide if validation is enabled from cfg when split_idx is None (smart-skip path)
    months_val = cfg.get("data", {}).get("months_val", 0)
    cfg_has_val = (months_val is not None) and (int(months_val) > 0)

    # If we have split_idx, val existence is determined by actual indices
    split_has_val = (
        isinstance(split_idx, dict)
        and ("val0" in split_idx)
        and split_idx["val0"]
        and len(split_idx["val0"]) > 0
    )
    has_val = split_has_val if split_idx is not None else cfg_has_val

    # ------------------------------
    # ENSEMBLE MODE: two encodings
    # ------------------------------
    if feature_mode == "ensemble" and use_alarm and use_ctx:
        logger.info("MODO DUAL → generando dos codificaciones independientes")

        # alarm-only cfg
        cfg_alarm = _clone_cfg(cfg)
        cfg_alarm["preprocessing"]["feature_selection"]["context_features"] = False
        coded_alarm = _encode_single_group(
            df,
            split_idx,
            cfg_alarm,
            group_name="alarm",
            force_recompute=force_recompute
        )

        # context-only cfg
        cfg_context = _clone_cfg(cfg)
        cfg_context["preprocessing"]["feature_selection"]["alarm_features"] = False
        coded_ctx = _encode_single_group(
            df,
            split_idx,
            cfg_context,
            group_name="context",
            force_recompute=force_recompute
        )

        # If no val => coded_alarm and coded_ctx are each a single coded_data list
        if not has_val:
            return coded_alarm, coded_ctx

        # If val => each is (sel, final) => reorder to ((alarm_sel, ctx_sel), (alarm_final, ctx_final))
        alarm_sel, alarm_final = coded_alarm
        ctx_sel, ctx_final = coded_ctx
        return (alarm_sel, ctx_sel), (alarm_final, ctx_final)

    # ------------------------------
    # GLOBAL MODE: one encoding
    # ------------------------------
    group = "alarm" if use_alarm else "context"
    logger.info(f"MODO ÚNICO → codificando solo grupo {group}")
    return _encode_single_group(
        df,
        split_idx,
        cfg,
        group_name=group,
        force_recompute=force_recompute
    )

def _encode_single_group(
    df,
    split_idx,
    cfg,
    group_name,
    force_recompute=False
):
    """
    Encode a single group (alarm or context).

    Backward compatible behavior
    ----------------------------
    - If no validation split: returns one coded_data (train/test).
    - If validation split exists (months_val>0 or val0 present): returns (coded_sel, coded_final)
      * coded_sel   : train/val  (val encoded as x_test)
      * coded_final : train+val/test
    """
    paths_cfg = cfg["paths"]
    enc_cfg = cfg["encoding"]
    prep_cfg = cfg["preprocessing"]
    features_cfg = cfg["features"]
    labels = cfg["data"]["labels"]

    # Problem name
    problem_name = "_".join([lbl[:3] for lbl in labels]) if len(labels) > 1 else labels[0][:3]

    # Context tag
    contextual_cfg = prep_cfg.get("contextual", {})
    use_ctx_features = prep_cfg["feature_selection"].get("context_features", True)

    if not use_ctx_features:
        context_tag = "_no_context"
    else:
        if not contextual_cfg.get("enabled", False):
            context_tag = "_no_context"
        else:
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
            window_prefix = f"{total_minutes // 60}h" if total_minutes >= 60 else f"{total_minutes}min"
            context_tag = f"_{window_prefix}_{'+'.join(parts)}"

    # Paths
    suffix = "" if group_name == "alarm" else "_CTXONLY"
    dataset_name = os.path.basename(paths_cfg["data_raw"]).replace(".csv", "")
    coding_dir = os.path.join(paths_cfg["model_root"], "encoding")
    os.makedirs(coding_dir, exist_ok=True)

    # The uniform preprocessing configuration changes the meaning of the encoded
    # dataset. Therefore, it must be part of the cache filename to avoid loading
    # incompatible PKL files generated with another preprocessing setting.
    uniform_tag = _build_uniform_tag(cfg)

    coding_path_single = os.path.join(
        coding_dir,
        f"coded_data_{dataset_name}_{problem_name}{context_tag}{suffix}{uniform_tag}.pkl"
    )
    coding_path_sel = os.path.join(
        coding_dir,
        f"coded_data_{dataset_name}_{problem_name}{context_tag}{suffix}{uniform_tag}_SEL.pkl"
    )
    coding_path_final = os.path.join(
        coding_dir,
        f"coded_data_{dataset_name}_{problem_name}{context_tag}{suffix}{uniform_tag}_FINAL.pkl"
    )

    # Decide if validation is enabled
    months_val = cfg.get("data", {}).get("months_val", 0)
    cfg_has_val = (months_val is not None) and (int(months_val) > 0)
    split_has_val = (
        isinstance(split_idx, dict)
        and ("val0" in split_idx)
        and split_idx["val0"]
        and len(split_idx["val0"]) > 0
    )
    has_val = split_has_val if split_idx is not None else cfg_has_val

    # Cache loading
    cache_allowed = (not cfg.get("reset_all", False)) and (not force_recompute)
    if cache_allowed:
        if has_val:
            if os.path.exists(coding_path_sel) and os.path.exists(coding_path_final):
                logger.info(f"Caché encontrada [{group_name}] → SEL:{coding_path_sel} | FINAL:{coding_path_final}")
                with open(coding_path_sel, "rb") as f:
                    coded_sel = pickle.load(f)
                with open(coding_path_final, "rb") as f:
                    coded_final = pickle.load(f)
                return coded_sel, coded_final
        else:
            if os.path.exists(coding_path_single):
                logger.info(f"Caché encontrada [{group_name}] → {coding_path_single}")
                with open(coding_path_single, "rb") as f:
                    return pickle.load(f)

    # If no df/split_idx, we can't build from scratch (smart-skip expects this)
    if df is None or split_idx is None:
        if has_val:
            raise FileNotFoundError(f"No cache SEL/FINAL for group '{group_name}'")
        raise FileNotFoundError(f"No cache encoding para group '{group_name}'")

    # ------------------------------------------------------------------
    # Split normalization only.
    # The dataframe order is defined before splitting and must be preserved
    # during encoding.
    # ------------------------------------------------------------------
    split_idx = _normalize_split_indices(split_idx)
    _validate_split_indices(split_idx, len(df))
    
    logger.info(
        "Orden de dataframe preservado para encoding [%s]; no se reordena en encoding",
        group_name,
    )

    # Feature selection by group
    use_alarm = cfg["preprocessing"]["feature_selection"].get("alarm_features", True)
    use_ctx = cfg["preprocessing"]["feature_selection"].get("context_features", True)

    if group_name == "context":
        use_alarm = False

    binary_feats = features_cfg.get("binary", []) if use_alarm else []
    numeric_static = features_cfg.get("numeric", []) if use_alarm else []
    categorical_feats = features_cfg.get("categorical", []) if use_alarm else []
    nlp_feats = features_cfg.get("nlp", []) if use_alarm else []
    context_cols = [col for col in df.columns if col.startswith("ctx_")] if use_ctx else []
    numeric_features = numeric_static + context_cols

    features = [
        binary_feats,
        numeric_features,
        categorical_feats,
        [],
        nlp_feats,
    ]

    feats2keep = [
        cfg["data"]["timestamp_col"], "id_alerta", "titulo_investigacion",
        "numero_eventos", "proyecto", "schedule_L1", "severidad", "alert_name",
        "AlertLevel", "escalada_L2", "escalada_procedimiento", "reportado",
        "fuente", "weight"
    ] + [f"Label{i}" for i in range(len(labels))]

    # Encoding without validation: single
    if not has_val:
        logger.info(f"Generando codificación para grupo '{group_name}' → {coding_path_single}")
        coded_single = func_encoding2(
            df_alarms=df,
            features=features,
            bincat_dict=enc_cfg.get("bincat_dict", {}),
            split_idx={"train0": split_idx["train0"], "test0": split_idx["test0"]},
            binary_type=enc_cfg.get("binary_type", "PlusMinusOne"),
            normalization=enc_cfg.get("normalization", "Standard"),
            num_folds=1,
            text_enc=enc_cfg.get("nlp_encoders", []) if use_alarm else [],
            feats2keep=feats2keep,
            data_out_path=None,
            model_path=os.path.join(paths_cfg["model_root"], "encoders"),
            subversion=paths_cfg["subversion"],
        )
        with open(coding_path_single, "wb") as f:
            pickle.dump(coded_single, f)
        logger.info(f"Codificación generada [{group_name}] → {coding_path_single}")
        return coded_single

    # Encoding with validation: SEL and FINAL
    split_sel = {
        "train0": split_idx["train0"],
        "test0": split_idx["val0"],
    }
    
    split_final = {
        "train0": list(split_idx["train0"]) + list(split_idx["val0"]),
        "test0": split_idx["test0"],
    }

    logger.info(f"Generando codificación SEL (train/val) [{group_name}] → {coding_path_sel}")
    coded_sel = func_encoding2(
        df_alarms=df,
        features=features,
        bincat_dict=enc_cfg.get("bincat_dict", {}),
        split_idx=split_sel,
        binary_type=enc_cfg.get("binary_type", "PlusMinusOne"),
        normalization=enc_cfg.get("normalization", "Standard"),
        num_folds=1,
        text_enc=enc_cfg.get("nlp_encoders", []) if use_alarm else [],
        feats2keep=feats2keep,
        data_out_path=None,
        model_path=os.path.join(paths_cfg["model_root"], "encoders"),
        subversion=paths_cfg["subversion"],
    )

    logger.info(f"Generando codificación FINAL (train+val/test) [{group_name}] → {coding_path_final}")
    coded_final = func_encoding2(
        df_alarms=df,
        features=features,
        bincat_dict=enc_cfg.get("bincat_dict", {}),
        split_idx=split_final,
        binary_type=enc_cfg.get("binary_type", "PlusMinusOne"),
        normalization=enc_cfg.get("normalization", "Standard"),
        num_folds=1,
        text_enc=enc_cfg.get("nlp_encoders", []) if use_alarm else [],
        feats2keep=feats2keep,
        data_out_path=None,
        model_path=os.path.join(paths_cfg["model_root"], "encoders"),
        subversion=paths_cfg["subversion"],
    )

    with open(coding_path_sel, "wb") as f:
        pickle.dump(coded_sel, f)
    with open(coding_path_final, "wb") as f:
        pickle.dump(coded_final, f)

    logger.info(f"Codificaciones generadas [{group_name}] → SEL:{coding_path_sel} | FINAL:{coding_path_final}")
    return coded_sel, coded_final
