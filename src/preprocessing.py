# src/preprocessing.py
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

    # ------------------------------------------------------------------
    # 2. Uniformización de patrones idénticos (flag_uniform)
    # ------------------------------------------------------------------
    uniform_cfg = prep_cfg.get("uniform", {})
    if uniform_cfg.get("enabled", False):
        logger.info("Aplicando uniformización de patrones idénticos")

        # Construimos la lista plana de todas las características que participan
        features_to_uniform = _flatten_features(cfg["features"])

        df = func_uniform(
            df=df,
            columns_uni=features_to_uniform,
            mode=uniform_cfg.get("mode", "dynamic"),          # 'dynamic', 'single', 'last', ...
            weight_positive=uniform_cfg.get("weight_positive", 1),
        )

        logger.info("Uniformización completada")
    else:
        logger.info("Uniformización desactivada en la configuración")

    return df


# ----------------------------------------------------------------------
# Funciones auxiliares internas
# ----------------------------------------------------------------------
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