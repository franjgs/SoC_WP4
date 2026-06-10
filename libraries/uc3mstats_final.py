#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
contextual_stats.py

Compute flexible contextual statistics for alarms at three hierarchy levels:
 - SoC (global)
 - Proyecto (client)
 - Tramitador (analyst)

Behavior guarantees:
 - Alarms sharing the same '@timestamp0' and same entity receive the same contextual values.
 - Output DataFrame has exactly the same number of rows as input.
 - All statistics and extra features are controlled by the 'config_section' dictionary
   (parsed from config.yaml contextual block).
"""

from typing import Dict, Optional, Set
import pandas as pd
import numpy as np

import logging
logger = logging.getLogger(__name__)

def _as_timedelta(x: Optional[str]) -> Optional[pd.Timedelta]:
    """Convert a string like '1h' or '10min' to pd.Timedelta, return None if x is falsy."""
    if not x:
        return None
    return pd.Timedelta(x)


def calculate_contextual_alarm_statistics(
    df_alarms: pd.DataFrame,
    config_section: Dict,
) -> pd.DataFrame:
    """
    Compute contextual features according to config_section.

    Parameters
    ----------
    df_alarms : pd.DataFrame
        Required columns:
             '@timestamp0' (datetime convertible)
             'id_alerta' (any id or booleanable)
             'severidad' (severity label; can be NaN)
             'proyecto'
             'tramitador'
    config_section : Dict
        Parsed 'contextual' block from config.yaml.

    Returns
    -------
    pd.DataFrame
        DataFrame with same number of rows, with contextual feature columns appended.
    """
    
    # Parse rolling closed policy
    rolling_closed_cfg = config_section.get("rolling_closed", {})
    closed_count = rolling_closed_cfg.get("count_stats", "left")      # default: left (seguro)
    closed_inter = rolling_closed_cfg.get("interarrival_stats", "right")  # default: right (para diff)

    # Copy input and normalize timestamp
    df = df_alarms.copy()
    df["@timestamp0"] = pd.to_datetime(df["@timestamp0"])

    # Parse main window
    main_window = _as_timedelta(config_section.get("window", "1h"))
    if main_window is None:
        raise ValueError("contextual.window must be set (e.g. '1h')")

    # Guardamos las columnas iniciales para identificar las nuevas columnas después de cada merge
    initial_cols = set(df.columns)
    
    # NOTA: include_severity se extrae aquí para que compute_for_group lo pueda usar
    # Aunque no se está pasando explícitamente, se asume que es una variable disponible
    # en el ámbito de la función que contiene a compute_for_group.
    include_severity = bool(config_section.get("include_severity", False)) 

    extra = config_section.get("extra_features", {}) or {}
    
    # MODIFICACIÓN CLAVE: Inyectar el flag log_transform_counts en el diccionario 'extra'
    # para que sea accesible en compute_for_group.
    extra["log_transform_counts"] = config_section.get("log_transform_counts", False)

    # Extra windows
    mw_cfg = extra.get("multiscale_windows", {}) or {}
    
    # Comprobar el flag 'enabled'. Por defecto, es True si no se especifica.
    mw_enabled = mw_cfg.get("enabled", True) 

    if mw_enabled:
        mw_short = _as_timedelta(mw_cfg.get("short"))
        mw_long = _as_timedelta(mw_cfg.get("long"))
    else:
        # Si no está habilitado, las ventanas son None, lo que omite el cálculo en compute_for_group.
        mw_short = None
        mw_long = None

    # Convenience: helper to compute rolling on an index-sorted series
    def _rolling_on_index_count(series_indexed, window: pd.Timedelta, func_name: str, closed: str = "left"):
        """
        Given a pandas Series indexed by timestamp, return rolling aggregation
        using a time-based window (closed='left') and function name (mean,std,min,max,median,count).
        """
        roll = series_indexed.rolling(window=window, closed=closed)
        if func_name == "count":
            # El conteo de una serie log-transformada con np.log1p(x) no es muy informativo,
            # pero se usa para mantener la consistencia del API.
            out = series_indexed.rolling(window=window, closed=closed).count()
        elif func_name == "mean":
            out = roll.mean()
        elif func_name == "std":
            out = roll.std()
        elif func_name == "median":
            out = roll.median()
        elif func_name == "min":
            out = roll.min()
        elif func_name == "max":
            out = roll.max()
        else:
            raise ValueError(f"Unsupported stat '{func_name}'")
        # El fillna(0) se mantiene, pero las estadísticas de una serie log-transformada
        # que no tiene elementos en la ventana serán NaN, que se convierten a 0 (aunque 
        # NaN en roll.std() ya se convierte a 0 en la implementación de pandas).
        return out.fillna(0)
    
    # Core per-group computation
    def compute_for_group(group: pd.DataFrame, entity_name: str, stats_cfg: Dict, extra_cfg: Dict) -> pd.DataFrame:
        """
        Calcula estadísticas contextuales para un grupo (entidad: tramitador, proyecto, o soc -global-).
   
        OPTIMIZACIÓN: Se elimina el cálculo de la Tasa de Alarmas (Rates) y la dependencia de la clave 'temporal'.
       
        Args:
            group (pd.DataFrame): Sub-DataFrame de alarmas para la entidad (o todas si es 'soc').
            entity_name (str): Nombre de la entidad ('tramitador', 'proyecto', 'soc').
            stats_cfg (Dict): Configuración específica de la entidad.
            extra_cfg (Dict): Configuración de features extra y globales.
   
        Returns:
            pd.DataFrame: DataFrame con '@timestamp0' y las columnas calculadas (sin NaN).
        """
        g = group.sort_values("@timestamp0").set_index("@timestamp0")
       
        # -----------------------------------------------------------
        # 0) Configuración y Series Base
        # -----------------------------------------------------------
        
        # log_transform_counts controla únicamente las features basadas en conteos.
        log_transform_counts = stats_cfg.get("log_transform_counts", False)
        
        # log_transform_interarrivals controla únicamente las features basadas en
        # tiempos entre llegadas. Por compatibilidad con versiones antiguas, si no
        # se define en YAML, hereda el valor de log_transform_counts.
        log_transform_interarrivals = stats_cfg.get(
            "log_transform_interarrivals",
            log_transform_counts,
        )
        
        # Valor de relleno por defecto para interarrivals. Se ajusta más adelante
        # si se calculan features interarrival y existe max_interarrival_s.
        interarrival_fill_value = main_window.total_seconds()
        
        # Conteos base (usamos closed_count para evitar leakage)
        base_count_raw = (
            g["id_alerta"]
            .notnull()
            .rolling(window=main_window, closed=closed_count)
            .count()
            .fillna(0)
        )
        
        # Determinar la serie base: aplicar log(x+1) si está configurado.
        if log_transform_counts:
            base_count = np.log1p(base_count_raw)
        else:
            base_count = base_count_raw
        
        stats = pd.DataFrame(index=g.index)
        prefix = f"ctx_{entity_name}"
        
        # Almacenar la feature principal de conteo (transformada o raw)
        if "count" in stats_cfg.get("count", []):
            if log_transform_counts:
                stats[f"{prefix}_alarm_count"] = base_count
            else:
                stats[f"{prefix}_alarm_count"] = base_count.astype(int)
   
        # -----------------------------------------------------------
        # 1) Estadísticas de Conteo (Rolling Stats: mean, std, min, max, etc.)
        # -----------------------------------------------------------
        # rolling_stats_to_compute usa EXCLUSIVAMENTE la clave 'count'.
        #
        # IMPORTANTE: se usa list comprehension y no set(...) para respetar el
        # orden definido en el YAML. Ese orden determina el orden de creación
        # de columnas.
        #
        # Ejemplo:
        #   count: ["count", "mean", "std", "median", "max", "min"]
        #
        # genera primero:
        #   ctx_<entidad>_alarm_count
        #
        # y después:
        #   ctx_<entidad>_count_mean
        #   ctx_<entidad>_count_std
        #   ctx_<entidad>_count_median
        #   ctx_<entidad>_count_max
        #   ctx_<entidad>_count_min
        #
        # rolling_stats_to_compute: Set[str] = set(stats_cfg.get("count", []))
        rolling_stats_to_compute = [
            stat
            for stat in stats_cfg.get("count", [])
            if stat != "count"
        ]
        
        for stat in rolling_stats_to_compute:
            out = _rolling_on_index_count(
                base_count,
                main_window,
                stat,
                closed=closed_count,
            )
        
            col = f"{prefix}_count_{stat}"
        
            # Si los conteos no se han transformado, min y max siguen siendo
            # conteos enteros. Si se aplica log1p, deben conservarse como float.
            if not log_transform_counts and stat in ("min", "max"):
                stats[col] = out.astype(int)
            else:
                stats[col] = out
   
        # -----------------------------------------------------------
        # 2) Tiempo de Inter-Llegada (Variables Temporales Puras)
        # -----------------------------------------------------------
        # Obtener las estadísticas deseadas del bloque de la ENTIDAD (stats_cfg).
        # IMPORTANTE: se usa list(...) y no set(...) para respetar el orden definido
        # en el YAML. Ese orden determina el orden de creación de columnas.
        #
        # Ejemplo:
        #   interarrival: ["mean", "median", "min", "std", "max", "count"]
        #
        # genera:
        #   ctx_<entidad>_interarrival_mean
        #   ctx_<entidad>_interarrival_median
        #   ctx_<entidad>_interarrival_min
        #   ctx_<entidad>_interarrival_std
        #   ctx_<entidad>_interarrival_max
        #   ctx_<entidad>_interarrival_count
        #
        # interarrival_stats_to_compute: Set[str] = set(stats_cfg.get("interarrival", []))
        interarrival_stats_to_compute = list(stats_cfg.get("interarrival", []))
        
        if interarrival_stats_to_compute:
            # 2a) Cálculo de la serie de diferencias (segundos entre eventos)
            # diffs[t] representa el tiempo transcurrido desde la alarma anterior
            # dentro de la misma entidad. La primera alarma de cada entidad queda
            # como NaN porque no tiene evento previo.
            ts = g.index.to_series()
            diffs = ts.diff().dt.total_seconds()
            diffs.name = "interarrival_s"
        
            # Límite superior opcional para evitar que periodos largos de inactividad
            # dominen las estadísticas, por ejemplo noches, fines de semana o huecos
            # prolongados sin alarmas.
            #
            # Si max_interarrival_s no aparece en el YAML, se usa por defecto el tamaño
            # de la ventana principal. Si aparece como null, no se aplica clipping.
            default_max_seconds = main_window.total_seconds()
            max_interarrival_seconds = extra_cfg.get(
                "max_interarrival_s",
                default_max_seconds,
            )
        
            if max_interarrival_seconds is not None:
                diffs = diffs.clip(upper=max_interarrival_seconds)
        
            # 2b) Transformación logarítmica y valor de relleno
            # log_transform_interarrivals controla exclusivamente la transformación
            # de los tiempos entre llegadas. No debe confundirse con
            # log_transform_counts, que controla los conteos.
            #
            # Para filas sin histórico suficiente, se usa un valor alto y consistente:
            # - si hay clipping, no debe superar max_interarrival_s;
            # - si no hay clipping, se usa la ventana principal.
            fill_seconds = main_window.total_seconds()
        
            if max_interarrival_seconds is not None:
                fill_seconds = min(fill_seconds, max_interarrival_seconds)
        
            if log_transform_interarrivals:
                diffs_base = np.log1p(diffs)
                fill_value = np.log1p(fill_seconds)
            else:
                diffs_base = diffs
                fill_value = fill_seconds
        
            # Guardar el valor de relleno efectivo para posibles rellenos finales.
            interarrival_fill_value = fill_value
        
            # 2c) Cálculo de estadísticas rodantes
            # closed_inter se lee de contextual.rolling_closed.interarrival_stats.
            #
            # Nota:
            # - "left" evita incluir el valor asociado al timestamp actual.
            # - "right" incluye el extremo derecho de la ventana.
            # - "both" incluye ambos extremos.
            #
            # Para timestamps repetidos dentro de la misma entidad, se agrupa por índice
            # temporal y se toma last(), de forma coherente con la garantía de que alarmas
            # con el mismo timestamp y entidad reciben los mismos valores contextuales.
            for stat in interarrival_stats_to_compute:
                out = diffs_base.rolling(
                    window=main_window,
                    closed=closed_inter,
                ).agg(stat)
        
                col_name = f"{prefix}_interarrival_{stat}"
        
                temp_series = pd.Series(np.nan, index=g.index)
                out_unique = out.groupby(out.index).last()
                temp_series.update(out_unique)
        
                if stat == "std":
                    # Si no hay suficientes interarrivals en la ventana, la dispersión
                    # se considera nula.
                    stats[col_name] = temp_series.fillna(0.0)
                elif stat == "count":
                    # El count representa cuántos interarrivals válidos hay en la ventana.
                    # Si no hay histórico, el conteo debe ser 0, no fill_value.
                    stats[col_name] = temp_series.fillna(0.0)
                else:
                    # Para mean, median, min y max, la ausencia de histórico se codifica
                    # como un tiempo alto entre llegadas.
                    stats[col_name] = temp_series.fillna(fill_value)
               
        # -----------------------------------------------------------
        # 3) Ventanas Multiescala
        # -----------------------------------------------------------
        if mw_short is not None and mw_long is not None and extra_cfg.get("multiscale_windows", {}).get("enabled", False):
            count_short_raw = g["id_alerta"].rolling(window=mw_short, closed=closed_count).count().fillna(0)
            count_long_raw = g["id_alerta"].rolling(window=mw_long, closed=closed_count).count().fillna(0)
            
            if log_transform_counts:
                count_short = np.log1p(count_short_raw)
                count_long = np.log1p(count_long_raw)
            else:
                count_short = count_short_raw
                count_long = count_long_raw
   
            stats[f"{prefix}_count_short"] = count_short
            stats[f"{prefix}_count_long"] = count_long
           
            denom = stats[f"{prefix}_count_long"].replace(0, np.nan)
            stats[f"{prefix}_short_long_ratio"] = (stats[f"{prefix}_count_short"] / denom).fillna(0)
       
        # -----------------------------------------------------------
        # 4) Estadísticas Específicas de Severidad (Separadas por CONTEO y INTER-LLEGADA)
        # -----------------------------------------------------------
        local_include_severity = stats_cfg.get("include_severity", False)
       
        if local_include_severity:
           
            # --- 4.1) Setup de Estadísticas ---
            # Estadísticas para aplicar al CONTEO rodante de la severidad
            # rolling_count_stats: Set[str] = set(stats_cfg.get("count", []))
            rolling_count_stats = [s for s in stats_cfg.get("count", []) if s != "count"]
            if "count" in rolling_count_stats:
                rolling_count_stats.remove("count") # El 'count' base ya se guarda
            
            unique_sevs = g["severidad"].dropna().unique()
           
            for sev in unique_sevs:
               
                # Filtrar solo los eventos de esta severidad
                sev_group = g[g["severidad"] == sev]
               
                # === PARTE A: FRECUENCIA/CONTEO (Rolling Sum) ===
               
                # 4.1a) Conteo Base (RAW)
                sev_mask = (g["severidad"] == sev).astype(int)
                sev_count_raw = sev_mask.rolling(window=main_window, closed=closed_count).sum().fillna(0)
                
                # 4.1b) Transformación (Base)
                if log_transform_counts:
                    sev_count_base = np.log1p(sev_count_raw)
                else:
                    sev_count_base = sev_count_raw.astype(int)
               
                # Guardar la feature principal de conteo por severidad
                stats[f"{prefix}_severity_{sev}_count"] = sev_count_base
               
                # 4.1c) Cálculo de Estadísticas Rodantes (mean, std, max, etc.) del CONTEO
                for stat in rolling_count_stats:
                    out = _rolling_on_index_count(sev_count_base, main_window, stat, closed=closed_count)
                    col_name = f"{prefix}_severity_{sev}_count_{stat}" # Etiquetado explícito como 'count'
                   
                    if not log_transform_counts and stat in ("min", "max"):
                        stats[col_name] = out.astype(int)
                    else:
                        stats[col_name] = out
                       
                # === PARTE B: VELOCIDAD/INTER-LLEGADA (Rolling Diff) ===
               
                if interarrival_stats_to_compute:
                   
                    # 4.2a) Cálculo de la serie de diferencias de esta severidad
                    ts_sev = sev_group.index.to_series()
                    diffs_sev = ts_sev.diff().dt.total_seconds()
                   
                    # Aplicar clipping (usamos el mismo parámetro global)
                    DEFAULT_MAX_SECONDS = 6 * 60 * 60
                    MAX_INTERARRIVAL_SECONDS = extra_cfg.get("max_interarrival_s", DEFAULT_MAX_SECONDS)
                    diffs_sev = diffs_sev.clip(upper=MAX_INTERARRIVAL_SECONDS)
                   
                    # 4.2b) Transformación (Base)
                    if log_transform_counts:
                        diffs_base_sev = np.log1p(diffs_sev)
                        # El fill_value es el mismo que el del bloque 2
                        fill_value = np.log1p(main_window.total_seconds())
                    else:
                        diffs_base_sev = diffs_sev
                        fill_value = main_window.total_seconds()
                   
                    # 4.2c) Cálculo de estadísticas rodantes de la INTER-LLEGADA
                    for stat in interarrival_stats_to_compute:
                        out = diffs_base_sev.rolling(window=main_window, closed=closed_inter).agg(stat)
                        col_name = f"{prefix}_severity_{sev}_interarrival_{stat}" # Etiquetado explícito como 'interarrival'
                       
                        # Aplicar fillna específico
                        # 1. Crear serie temporal con el índice completo de 'g'
                        temp_series = pd.Series(np.nan, index=g.index)
                        # 2. Actualizar solo las filas que existen en 'out' (eventos de esta severidad)
                        out_unique = out.groupby(out.index).last()
                        temp_series.update(out_unique)
                           
                        # 3. Aplicar fillna específico al resultado alineado
                        if stat == "std":
                            stats[col_name] = temp_series.fillna(0.0)
                        else:
                            stats[col_name] = temp_series.fillna(fill_value)
                               
        # -----------------------------------------------------------
        # 5) RELLENO FINAL DE NaN (definitivo y seguro)
        # -----------------------------------------------------------
        # Conteos → 0 (no hubo eventos)
        count_cols = [col for col in stats.columns if "count" in col.lower() and col != "@timestamp0"]
        stats[count_cols] = stats[count_cols].fillna(0.0)

        # Interarrivals → valor alto (no hubo evento previo en la ventana)
        inter_cols = [col for col in stats.columns if "interarrival" in col.lower()]
        if inter_cols:
            fill_inter = np.log1p(main_window.total_seconds()) if log_transform_counts else main_window.total_seconds()
            stats[inter_cols] = stats[inter_cols].fillna(fill_inter)

        # Otras estadísticas (std, min, max, median, etc.) → 0 (valor neutral y conservador)
        other_cols = [col for col in stats.columns 
                      if col not in count_cols and col not in inter_cols and col != "@timestamp0"]
        stats[other_cols] = stats[other_cols].fillna(0.0)

        # Diagnóstico opcional (puedes dejarlo o comentarlo en producción)
        remaining_nan = stats.isna().sum().sum()
        if remaining_nan > 0:
            logger.warning(f"{entity_name} stats aún tiene {remaining_nan} NaN después del relleno final")
            logger.warning(stats.isna().sum()[stats.isna().sum() > 0].to_string())

        return stats.reset_index()


    # ------------------------------------------------------------------
    #  Compute stats at the requested levels, then merge back deterministically
    # ------------------------------------------------------------------

    # 1) SOC (global)
    soc_cfg = config_section.get("soc_stats", {}) or {}
    if soc_cfg.get("enabled", False):
        soc_stats = compute_for_group(df, "soc", soc_cfg, extra)
        soc_stats = soc_stats.drop_duplicates(subset=["@timestamp0"])
        df = df.merge(soc_stats, on="@timestamp0", how="left")
        
        # FIX: Rellenar NaNs introducidos por el merge
        added_cols = [col for col in df.columns if col not in initial_cols and col.startswith("ctx_soc_")]
        df[added_cols] = df[added_cols].fillna(0.0)

    # 2) Proyecto
    proj_cfg = config_section.get("proyecto_stats", {}) or {}
    if proj_cfg.get("enabled", False):
        proj_frames = []
        # iterate groups to avoid index madness with apply
        for proj_val, g in df.groupby("proyecto", sort=False):
            stats = compute_for_group(g, "proyecto", proj_cfg, extra)
            stats["proyecto"] = proj_val
            proj_frames.append(stats)
        if proj_frames:
            proj_stats = pd.concat(proj_frames, ignore_index=True)
            proj_stats = proj_stats.drop_duplicates(subset=["proyecto", "@timestamp0"])
            df = df.merge(proj_stats, on=["proyecto", "@timestamp0"], how="left")
            
            # FIX: Rellenar NaNs introducidos por el merge
            added_cols = [col for col in df.columns if col not in initial_cols and col.startswith("ctx_proyecto_")]
            df[added_cols] = df[added_cols].fillna(0.0)

    # 3) Tramitador
    tram_cfg = config_section.get("tramitador_stats", {}) or {}
    if tram_cfg.get("enabled", False):
        tram_frames = []
        for tram_val, g in df.groupby("tramitador", sort=False):
            stats = compute_for_group(g, "tramitador", tram_cfg, extra)
            stats["tramitador"] = tram_val
            tram_frames.append(stats)
        if tram_frames:
            tram_stats = pd.concat(tram_frames, ignore_index=True)
            tram_stats = tram_stats.drop_duplicates(subset=["tramitador", "@timestamp0"])
            df = df.merge(tram_stats, on=["tramitador", "@timestamp0"], how="left")
            
            # FIX: Rellenar NaNs introducidos por el merge
            added_cols = [col for col in df.columns if col not in initial_cols and col.startswith("ctx_tramitador_")]
            df[added_cols] = df[added_cols].fillna(0.0)

    # 4) workload_shares (relative loads)
    if extra.get("workload_shares", False):
        # Usar las features con el prefijo ctx_ para el cálculo
        if "ctx_tramitador_alarm_count" in df.columns and "ctx_soc_alarm_count" in df.columns:
             df["tramitador_share_of_soc_load"] = (
                 df["ctx_tramitador_alarm_count"] / df["ctx_soc_alarm_count"].replace(0, np.nan)
             ).fillna(0)

        if "ctx_tramitador_alarm_count" in df.columns and "ctx_proyecto_alarm_count" in df.columns:
            df["tramitador_share_of_project_load"] = (
                df["ctx_tramitador_alarm_count"] / df["ctx_proyecto_alarm_count"].replace(0, np.nan)
            ).fillna(0)

    # Final: ensure original row order and return
    df = df.reset_index(drop=True)
    return df