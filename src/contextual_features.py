# src/contextual_features.py
import logging

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List

# Función propia del proyecto
from libraries.uc3mstats_final import calculate_contextual_alarm_statistics

logger = logging.getLogger(__name__)

# =========================================================================
# REDUCCIÓN DE FEATURES
# =========================================================================
def reduce_correlated_features(x_df: pd.DataFrame, corr_threshold: float = 0.8) -> tuple[pd.DataFrame, List[str]]:
    corr_matrix = x_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > corr_threshold)]
    logger.info(f"Eliminando {len(to_drop)} features con correlación > {corr_threshold}")
    return x_df.drop(to_drop, axis=1), to_drop


def add_contextual_stats(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Añade características contextuales basadas en ventanas temporales móviles.

    Calcula todas las estadísticas configuradas y aplica selección de features
    según el bloque 'feature_selection' del YAML:
      - Reducción automática por correlación alta.
      - Filtrado opcional basado en permutation importance (desde CSV externo).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame preprocesado con las columnas requeridas (incluyendo '@timestamp0').
    cfg : dict
        Configuración completa cargada desde el archivo YAML.

    Returns
    -------
    pd.DataFrame
        DataFrame con las columnas contextuales añadidas y seleccionadas.
    """
    ctx_cfg = cfg["preprocessing"]["contextual"]

    if not ctx_cfg.get("enabled", False):
        logger.info("Estadísticas contextuales desactivadas en la configuración")
        return df

    logger.info("Iniciando cálculo de estadísticas contextuales")

    # ------------------------------------------------------------------
    # Parámetros básicos de la ventana temporal
    # ------------------------------------------------------------------
    window_str = ctx_cfg.get("window", "2h")
    window_timedelta = pd.Timedelta(window_str)

    total_minutes = int(window_timedelta.total_seconds() / 60)
    if total_minutes > 0 and total_minutes % 60 == 0:
        window_str_file = f"{total_minutes // 60}h"
    else:
        window_str_file = f"{total_minutes}min"

    # ------------------------------------------------------------------
    # Identificación de entidades activas (para nombre del CSV)
    # ------------------------------------------------------------------
    entities_enabled = []
    if ctx_cfg.get("tramitador_stats", {}).get("enabled", False):
        entities_enabled.append("tram")
    if ctx_cfg.get("proyecto_stats", {}).get("enabled", False):
        entities_enabled.append("proj")
    if ctx_cfg.get("soc_stats", {}).get("enabled", False):
        entities_enabled.append("soc")
    entity_str = "_".join(entities_enabled) if entities_enabled else "none"

    # ------------------------------------------------------------------
    # Cálculo completo de todas las estadísticas contextuales
    # ------------------------------------------------------------------
    cols_before = set(df.columns)

    df = calculate_contextual_alarm_statistics(
        df_alarms=df,
        config_section=ctx_cfg,
    )

    cols_after = set(df.columns)
    all_new_cols = sorted(cols_after - cols_before)
    logger.info(f"Se han calculado {len(all_new_cols)} columnas contextuales")

    if not all_new_cols:
        logger.warning("No se añadieron columnas contextuales. Revisar configuración.")
        df = df.sort_values('@timestamp0').reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Selección de features según configuración en YAML
    # ------------------------------------------------------------------
    fs_cfg = ctx_cfg.get("feature_selection", {})
    if fs_cfg.get("enabled", False):
        logger.info("Aplicando selección de features contextuales según configuración YAML")

        selected_cols = all_new_cols.copy()

        # 1. Reducción por correlación alta
        if fs_cfg.get("correlation_reduction", {}).get("enabled", True):
            corr_threshold = fs_cfg["correlation_reduction"].get("threshold", 0.8)
            contextual_df = df[selected_cols].copy()
            contextual_reduced, dropped_corr = reduce_correlated_features(
                contextual_df, corr_threshold=corr_threshold
            )
            selected_cols = list(contextual_reduced.columns)
            logger.info(f"Reducción por correlación (>{corr_threshold}): "
                        f"{len(all_new_cols)} → {len(selected_cols)} features")

        # 2. Selección basada en permutation importance (CSV externo)
        perm_cfg = fs_cfg.get("permutation_selection", {})
        if perm_cfg.get("enabled", False):
            label = cfg["data"]["labels"][0]
            project_root = Path(__file__).parent.parent

            # Construcción del nombre del CSV según patrón configurable
            pattern = perm_cfg.get("csv_filename_pattern",
                                   "top_context_features_{label}_{window}_{entities}_CTXONLY.csv")
            csv_name = pattern.format(
                label=label,
                window=window_str_file,
                entities=entity_str
            )
            selected_csv_path = project_root / csv_name

            if selected_csv_path.exists():
                try:
                    selected_df = pd.read_csv(selected_csv_path)
                    if 'importance_mean' not in selected_df.columns:
                        logger.warning(f"CSV {csv_name} sin 'importance_mean'. Se ignora selección por permutación.")
                    else:
                        method = perm_cfg.get("method", "threshold").lower()
                        if method == "top_k":
                            k = perm_cfg.get("top_k", 50)
                            desired = selected_df.sort_values('importance_mean', ascending=False).head(k)['feature'].tolist()
                            logger.info(f"Selección por top_k ({k}) desde {csv_name}")
                        elif method == "threshold":
                            threshold = perm_cfg.get("threshold", 0.001)
                            desired = selected_df[selected_df['importance_mean'] > threshold]['feature'].tolist()
                            logger.info(f"Selección por umbral >{threshold} desde {csv_name}")
                        else:
                            logger.warning(f"Método '{method}' no reconocido. Se ignora.")
                            desired = selected_df['feature'].tolist()

                        # Aplicar filtro
                        available = [col for col in desired if col in df.columns]
                        selected_cols = [col for col in selected_cols if col in available]
                        logger.info(f"Selección por permutación aplicada: {len(selected_cols)} features retenidas")
                except Exception as e:
                    logger.warning(f"Error al leer {csv_name}: {e}. Se ignora selección por permutación.")
            else:
                logger.info(f"No encontrado {csv_name}. Se omite selección por permutación.")

        # Aplicar selección final
        dropped_final = [col for col in all_new_cols if col not in selected_cols]
        if dropped_final:
            df = df.drop(columns=dropped_final)
            logger.info(f"Selección final completada: {len(selected_cols)} features contextuales retenidas")

    # ------------------------------------------------------------------
    # Actualización del config con las columnas finales
    # ------------------------------------------------------------------
    final_new_cols = sorted(set(df.columns) - cols_before)
    logger.info(f"Columnas contextuales finales añadidas: {len(final_new_cols)}")

    if final_new_cols:
        if "numeric_context" not in cfg["features"]:
            cfg["features"]["numeric_context"] = []
        cfg["features"]["numeric_context"].extend(final_new_cols)
        cfg["features"]["numeric_context"] = list(set(cfg["features"]["numeric_context"]))

    # ------------------------------------------------------------------
    # Ordenación final
    # ------------------------------------------------------------------
    df = df.sort_values('@timestamp0').reset_index(drop=True)
    logger.info("Cálculo y selección de estadísticas contextuales completado con éxito")
    return df