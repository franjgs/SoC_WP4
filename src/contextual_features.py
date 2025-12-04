# src/contextual_features.py
import logging

import pandas as pd

# Función propia del proyecto
from libraries.uc3mstats_final import calculate_contextual_alarm_statistics

logger = logging.getLogger(__name__)


def add_contextual_stats(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Añade características contextuales basadas en ventanas temporales móviles.
    Actualmente se calculan estadísticas de conteo de alarmas por:
      - SOC (opcional)
      - Proyecto (opcional)
      - Tramitador (activado por defecto en tu configuración)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame ya preprocesado (tras limpieza y uniformización)
    cfg : dict
        Configuración completa del YAML

    Returns
    -------
    pd.DataFrame
        El mismo DataFrame con nuevas columnas de estadísticas contextuales
    """
    ctx_cfg = cfg["preprocessing"]["contextual"]

    if not ctx_cfg.get("enabled", False):
        logger.info("Estadísticas contextuales desactivadas en la configuración")
        return df

    logger.info("Calculando estadísticas contextuales en ventana móvil")

    # Tamaño de la ventana (ej. "2h", "1h", "30min", etc.)
    window_str = ctx_cfg.get("window", "2h")
    window_timedelta = pd.Timedelta(window_str)

    # ----------------------------------------------------------------------
    # Convertimos a string legible para nombres de archivo (ej. "2H" o "30min")
    # ----------------------------------------------------------------------
    total_minutes = int(window_timedelta.total_seconds() / 60)

    # Lógica simplificada: usa 'H' solo si es un múltiplo exacto de una hora (> 0).
    if total_minutes > 0 and total_minutes % 60 == 0:
        window_hours = total_minutes // 60
        window_str_file = f"{window_hours}H"
    else:
        window_str_file = f"{total_minutes}min"
    
    # Flags individuales (puedes activar/desactivar cada bloque independientemente)
    calc_soc         = ctx_cfg.get("soc_stats", {}).get("enabled", False)
    calc_proyecto    = ctx_cfg.get("proyecto_stats", {}).get("enabled", False)
    calc_tramitador  = ctx_cfg.get("tramitador_stats", {}).get("enabled", False)

    logger.info(f"Ventana temporal: {window_str} ({window_str_file})")
    logger.info(f"  → Por SOC:      {'Sí' if calc_soc else 'No'}")
    logger.info(f"  → Por proyecto: {'Sí' if calc_proyecto else 'No'}")
    logger.info(f"  → Por tramitador: {'Sí' if calc_tramitador else 'No'}")

    # ──────────────────────────────────────────────────────────────
    # CÁLCULO REAL DE LAS COLUMNAS (usando la nueva función flexible)
    # ──────────────────────────────────────────────────────────────
    
    cols_before = set(df.columns)
    
    df = calculate_contextual_alarm_statistics(
        df_alarms=df,
        config_section=ctx_cfg,
    )
    
    # ──────────────────────────────────────────────────────────────
    # DETECCIÓN AUTOMÁTICA Y EXACTA DE COLUMNAS AÑADIDAS
    # ──────────────────────────────────────────────────────────────
    cols_after = set(df.columns)
    new_cols = sorted(cols_after - cols_before)

    logger.info(f"Se han añadido {len(new_cols)} columnas contextuales: {', '.join(new_cols)}")

    # ──────────────────────────────────────────────────────────────
    # ACTUALIZACIÓN CORRECTA DEL CONFIG (solo columnas reales)
    # ──────────────────────────────────────────────────────────────
    if new_cols:
        if "numeric_context" not in cfg["features"]:
            cfg["features"]["numeric_context"] = []
        cfg["features"]["numeric_context"].extend(new_cols)
        # Opcional: eliminar duplicados
        cfg["features"]["numeric_context"] = list(set(cfg["features"]["numeric_context"]))

    # === FIJAR ORDEN E ÍNDICE DETERMINISTA SIEMPRE ===
    # Esto garantiza que, independientemente de si se calculan o no columnas,
    # el DataFrame salga con el mismo orden cronológico y el mismo índice secuencial
    df = df.sort_values('@timestamp0').reset_index(drop=True)
    
    logger.info("Cálculo de estadísticas contextuales completado con éxito")
    return df