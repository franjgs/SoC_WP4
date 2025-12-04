# src/data_loading.py
import os
import logging
import pandas as pd

# Función propia del proyecto original
from libraries.uc3mprep2 import func_load_data

logger = logging.getLogger(__name__)


def load_data(cfg: dict) -> pd.DataFrame:
    """
    Carga el dataset de alarmas y los pesos asociados según la configuración.

    Parameters
    ----------
    cfg : dict
        Diccionario completo de configuración cargado desde el YAML.

    Returns
    -------
    pd.DataFrame
        DataFrame con todas las alarmas y las columnas de etiquetas solicitadas.
        Ya incluye la columna 'weight' si existe el archivo de pesos.
    """
    paths_cfg = cfg["paths"]
    data_cfg  = cfg["data"]

    data_path = paths_cfg["data_raw"]
    weights_path = paths_cfg.get("weights")  # puede ser None si no hay pesos

    # Columnas de etiquetas que queremos predecir (p.ej. ["escalada"] o ["escalada", "reportado"])
    labels_to_load = data_cfg["labels"]

    # Columnas que siempre eliminamos al cargar (no aportan y pueden dar problemas)
    feats_to_drop_at_load = [
        "id_nuntiare",
        "duplicada",
        "motivo_sla",
    ]

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No se encuentra el archivo de datos: {data_path}")

    logger.info(f"Cargando datos desde: {data_path}")
    if weights_path and os.path.exists(weights_path):
        logger.info(f"Cargando pesos desde: {weights_path}")
    else:
        logger.warning("No se ha configurado o encontrado archivo de pesos. Se continuará sin sample_weight.")

    df = func_load_data(
        data_path=data_path,
        weight_path=weights_path,                    # puede ser None → la función lo gestiona
        alarms_get_labels_colname=labels_to_load,
        feats2drop=feats_to_drop_at_load,
    )

    logger.info(f"Dataset cargado → {df.shape[0]:,} alarmas, {df.shape[1]} columnas")
    logger.info(f"Etiquetas cargadas: {', '.join(labels_to_load)}")
    if "weight" in df.columns:
        logger.info(f"Pesos de muestra (weight) presentes: media = {df['weight'].mean():.4f}, "
                    f"std = {df['weight'].std():.4f}")

    # Pequeña comprobación de sanidad
    timestamp_col = data_cfg["timestamp_col"]
    if timestamp_col not in df.columns:
        raise KeyError(f"La columna de timestamp '{timestamp_col}' no está en el dataset.")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    n_bad = df[timestamp_col].isna().sum()
    if n_bad > 0:
        logger.warning(f"Se han encontrado {n_bad} filas con timestamp inválido. Se eliminarán.")
        df = df.dropna(subset=[timestamp_col]).reset_index(drop=True)

    return df