import logging
from typing import List

import pandas as pd

# Funciones propias del proyecto original
from libraries.uc3mprep2 import func_preprocessing, func_uniform

logger = logging.getLogger(__name__)


def preprocess(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Aplica todas las etapas de preprocesamiento inicial:
      - Eliminación de palabras no deseadas en títulos
      - Eliminación de proyectos no relevantes
      - Conversión a minúsculas de campos de texto y categóricos
      - Uniformización de patrones idénticos (opcional)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame recién cargado mediante load_data()
    cfg : dict
        Configuración completa del YAML

    Returns
    -------
    pd.DataFrame
        DataFrame preprocesado y listo para la siguiente fase (estadísticas contextuales o codificación)
    """
    prep_cfg = cfg["preprocessing"]

    logger.info("Iniciando preprocesamiento de las alarmas")

    # ------------------------------------------------------------------
    # 1. Limpieza básica (drop_titulo, proyectos, minúsculas, etc.)
    # ------------------------------------------------------------------
    df = func_preprocessing(
        df_alarms=df,
        drop_titulo=prep_cfg.get("drop_titulo", []),                  # e.g. ["lucia", "cert-eu"]
        projects2drop=prep_cfg.get("projects_drop", []),              # e.g. ["insta", "savonlinna", ...]
        get_top=None,                                                 # mantengo tu valor original
        project_start_date=None,                                      # ídem
        feats2lower=_build_feats2lower(df.columns, cfg),              # se calcula automáticamente
    )

    logger.info(f"Tras limpieza básica → {df.shape[0]:,} alarmas, {df.shape[1]} columnas")

    if should_apply_uniform_in_preprocess(cfg):
        uniform_cfg = prep_cfg.get("uniform", {})
        logger.info("Uniform scope: global")
        logger.info("Aplicando uniformización de patrones idénticos")

        features_to_uniform = _flatten_features(cfg["features"])

        df = func_uniform(
            df=df,
            columns_uni=features_to_uniform,
            mode=uniform_cfg.get("mode", "dynamic"),          # 'dynamic', 'single', 'last', ...
            weight_positive=uniform_cfg.get("weight_positive", 1),
        )

        logger.info("Uniformización completada")
    else:
        uniform_cfg = prep_cfg.get("uniform", {})
        if uniform_cfg.get("enabled", False):
            logger.info("Uniform scope: train_only")
            logger.info("Uniformización pospuesta hasta después del split")
        else:
            logger.info("Uniformización desactivada en la configuración")

    return df


# ----------------------------------------------------------------------
# Funciones auxiliares internas
# ----------------------------------------------------------------------
def should_apply_uniform_in_preprocess(cfg: dict):
    """
    Return whether uniformization must run during initial preprocessing.

    Missing scope keeps the legacy behavior: enabled uniformization is applied
    globally before contextual features, sorting and splitting.
    """
    uniform_cfg = cfg.get("preprocessing", {}).get("uniform", {}) or {}

    if not bool(uniform_cfg.get("enabled", False)):
        return False

    scope = uniform_cfg.get("scope", "global")

    if scope not in {"global", "train_only"}:
        raise ValueError(
            "Unsupported preprocessing.uniform.scope. "
            "Expected 'global' or 'train_only', got "
            f"{scope!r}."
        )

    return scope == "global"


def apply_uniform_to_split_train_only(df: pd.DataFrame, split_idx: dict, cfg: dict):
    """
    Apply label uniformization only to train0 rows and preserve dataframe order.

    Validation and test rows keep their original Label* values. Only Label*
    columns are copied back from the uniformized training slice, so auxiliary
    columns created by func_uniform do not leak into the full dataframe.
    """
    if "train0" not in split_idx:
        raise KeyError("split_idx must contain train0 for train-only uniformization.")

    label_cols = [col for col in df.columns if col.startswith("Label")]

    if not label_cols:
        logger.warning("No Label* columns found; train-only uniformization skipped")
        return df.copy()

    df_uniform = df.copy()
    train_idx = [int(idx) for idx in split_idx["train0"]]
    df_train = df.iloc[train_idx].copy()

    logger.info("Uniform scope: train_only")
    logger.info(
        "Applying train-only uniformization to %s train rows",
        f"{len(train_idx):,}",
    )
    logger.info("Validation/test labels are kept original")

    _log_split_label_distribution(
        df_uniform,
        split_idx,
        label_cols,
        "before train-only uniformization",
    )

    uniform_cfg = cfg.get("preprocessing", {}).get("uniform", {}) or {}
    features_to_uniform = _flatten_features(cfg["features"])

    df_train = func_uniform(
        df=df_train,
        columns_uni=features_to_uniform,
        mode=uniform_cfg.get("mode", "dynamic"),
        weight_positive=uniform_cfg.get("weight_positive", 1),
    )

    for col in label_cols:
        df_uniform.iloc[train_idx, df_uniform.columns.get_loc(col)] = (
            df_train[col].to_numpy()
        )

    _log_split_label_distribution(
        df_uniform,
        split_idx,
        label_cols,
        "after train-only uniformization",
    )

    return df_uniform


def _log_split_label_distribution(
    df: pd.DataFrame,
    split_idx: dict,
    label_cols: List[str],
    stage: str,
):
    """
    Log Label* distributions for each available split partition.
    """
    for split_name in ["train0", "val0", "test0"]:
        if split_name not in split_idx:
            continue

        idx = [int(pos) for pos in split_idx[split_name]]
        split_df = df.iloc[idx]

        for col in label_cols:
            counts = split_df[col].value_counts(dropna=False).to_dict()
            logger.info(
                "Label distribution %s | %s | %s: %s",
                stage,
                split_name,
                col,
                counts,
            )


def _build_feats2lower(df_columns: pd.Index, cfg: dict) -> List[str]:
    """
    Genera la lista de columnas que deben pasarse a minúsculas.
    En tu script original eran todas las NLP + categóricas + "description".
    """
    feats = []

    # Campos NLP (pueden venir como lista de listas)
    nlp_groups = cfg["features"].get("nlp", [])
    for group in nlp_groups:
        if isinstance(group, list):
            feats.extend(group)
        else:
            feats.append(group)

    # Categóricas puras
    feats.extend(cfg["features"].get("categorical", []))

    # Siempre se incluye "description" si existe
    if "description" in df_columns:
        feats.append("description")

    # Eliminamos duplicados y columnas inexistentes
    feats = [f for f in feats if f in df_columns]
    return list(dict.fromkeys(feats))  # mantiene orden y elimina duplicados


def _flatten_features(features_cfg: dict) -> List[str]:
    """
    Convierte la estructura jerárquica de features (binary, numeric, categorical, nlp, …)
    en una lista plana de nombres de columnas para la uniformización.
    """
    flat = []

    # Listas directas
    for key in ["binary", "numeric", "categorical"]:
        flat.extend(features_cfg.get(key, []))

    # NLP viene como lista de listas → aplanamos
    for group in features_cfg.get("nlp", []):
        if isinstance(group, list):
            flat.extend(group)
        else:
            flat.append(group)

    # Eliminamos duplicados manteniendo orden
    seen = set()
    unique_flat = []
    for item in flat:
        if item not in seen:
            unique_flat.append(item)
            seen.add(item)

    return unique_flat
