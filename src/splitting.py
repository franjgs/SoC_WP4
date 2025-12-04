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
    Calcula las fechas de inicio y fin para los períodos de entrenamiento y test
    a partir de una fecha de referencia.
    Parameters
    ----------
    date_ref : str o pd.Timestamp
        Fecha de referencia (fin del período de test).
    num_months_train : int
        Número de meses para el conjunto de entrenamiento.
    num_months_test : int
        Número de meses para el conjunto de test.
    use_microsecond_eod : bool, default False
        Si True, usa microsegundos para marcar el final del día; si False, usa segundos.
    Returns
    -------
    Tuple[pd.Timestamp]
        (train_ini, train_end, test_ini, test_end)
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


def get_or_create_split(df: pd.DataFrame, cfg: dict) -> Dict[str, list]:
    """
    Genera o carga la división temporal train/test.
    Si el archivo JSON correspondiente ya existe, lo carga para garantizar reproducibilidad.
    Si no existe, crea una nueva división basada en ventanas temporales y la guarda.

    IMPORTANTE: Desde esta versión, el DataFrame se ordena explícitamente por la columna
    de timestamp antes de aplicar los cortes temporales. Esto elimina cualquier diferencia
    de split causada por ordenaciones previas (p.ej. paso por contextual_features),
    garantizando splits idénticos aunque el contexto esté activado/desactivado o vacío.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con la columna de timestamp ya convertida a datetime.
    cfg : dict
        Configuración completa del YAML.

    Returns
    -------
    dict
        Diccionario con claves 'train0' y 'test0' que contienen listas de índices originales.
    """
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]["contextual"]
    timestamp_col = data_cfg["timestamp_col"]
    labels = data_cfg["labels"]

    # Nombre abreviado del problema (ej. "esc", "rep", "esc_rep")
    problem_name = "_".join([lbl[:3] for lbl in labels]) if len(labels) > 1 else labels[0][:3]

    # Generación del tag de contexto (mismo criterio que en encoding.py)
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
            
        # Obtener el objeto Timedelta para la duración de la ventana
        window_td = pd.Timedelta(prep_cfg.get("window", "2h"))
        # Calcular el total de minutos (entero)
        total_minutes = int(window_td.total_seconds() / 60)

        if total_minutes >= 60:
            # Si es 60 minutos o más, se usa la unidad 'H' (horas enteras)
            window_hours = total_minutes // 60
            window_prefix = f"{window_hours}h"
        else:
            # Si es menos de 60 minutos, se usa la unidad 'min'
            window_prefix = f"{total_minutes}min"
            
        context_tag = f"_{window_prefix}_{'+'.join(parts)}"

    logger.info(f"Tag de contexto para split: {context_tag}")

    # Nombre del dataset sin extensión
    dataset_name = os.path.basename(cfg["paths"]["data_raw"]).split(".")[0]

    # Directorio y nombre completo del archivo de split
    split_dir = os.path.join(paths_cfg["model_root"], "split_idx")
    os.makedirs(split_dir, exist_ok=True)
    split_file = os.path.join(
        split_dir,
        f"split_idx_train_test_{problem_name}_{dataset_name}{context_tag}.json"
    )

    # ------------------------------------------------------------------
    # 1. Cargar split existente si está disponible
    # ------------------------------------------------------------------
    if os.path.exists(split_file):
        logger.info(f"Cargando split existente desde: {split_file}")
        with open(split_file, "r") as f:
            split_idx = json.load(f)
        # Validación de compatibilidad con el DataFrame actual
        max_idx = max(max(split_idx["train0"]), max(split_idx["test0"]))
        if max_idx != len(df) - 1:
            raise ValueError(
                f"Los índices del split ({max_idx=}) no coinciden con el tamaño actual del DataFrame ({len(df)=}). "
                "Elimina el archivo de split o usa un dataset idéntico."
            )
        logger.info(f"Split cargado → Train: {len(split_idx['train0']):,} | Test: {len(split_idx['test0']):,} alarmas")
        return split_idx

    # ------------------------------------------------------------------
    # 2. Generar nueva división temporal
    # ------------------------------------------------------------------
    logger.info("Generando nueva división train/test temporal")
    date_ref = data_cfg.get("date_ref", "last")
    if date_ref == "last":
        date_ref = df[timestamp_col].iloc[-1]
        logger.info(f"Fecha de referencia (último timestamp): {date_ref.date()}")
    train_ini, train_end, test_ini, test_end = refs_from_date(
        date_ref=date_ref,
        num_months_train=data_cfg["months_train"],
        num_months_test=data_cfg["months_test"],
        use_microsecond_eod=False
    )
    mask_train = (df[timestamp_col] >= train_ini) & (df[timestamp_col] <= train_end)
    mask_test = (df[timestamp_col] >= test_ini) & (df[timestamp_col] <= test_end)
   
    train_ini_real = df[mask_train][timestamp_col].iloc[0]
    train_end_real = df[mask_train][timestamp_col].iloc[-1]
    test_ini_real = df[mask_test][timestamp_col].iloc[0]
    test_end_real = df[mask_test][timestamp_col].iloc[-1]
   
    logger.info(f"Período de entrenamiento: {train_ini_real.date()} → {train_end_real.date()}")
    logger.info(f"Período de test: {test_ini_real.date()} → {test_end_real.date()}")
   
    idx_train = df[mask_train].index.tolist()
    idx_test = df[mask_test].index.tolist()
    split_idx = {"train0": idx_train, "test0": idx_test}
    logger.info(f"Nuevo split → Train: {len(idx_train):,} alarmas | Test: {len(idx_test):,} alarmas")
    # Guardar para reproducibilidad futura
    with open(split_file, "w") as f:
        json.dump(split_idx, f, indent=2)
    logger.info(f"Split guardado en: {split_file}")
    return split_idx