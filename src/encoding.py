# src/encoding.py
import os
import logging
import pickle
from typing import Tuple, Any, Union
import pandas as pd
from libraries.uc3mcod2 import func_encoding2

logger = logging.getLogger(__name__)

def get_or_create_encoding(
    df: pd.DataFrame = None,
    split_idx: dict = None,
    cfg: dict = None,
    force_recompute: bool = False
) -> Union[Tuple[Any], Tuple[Tuple[Any], Tuple[Any]]]:
    """
    Codifica el dataset según la configuración de feature_selection.
    
    Devuelve:
      - Un solo coded_data si solo uno de los grupos está activo
      - Dos coded_data independientes si ambos están activos (alarm + context)
      
    Parámetros
    ----------
    force_recompute : bool
        Si True, fuerza la regeneración aunque exista caché
    """
    if cfg is None:
        raise ValueError("cfg es obligatorio")

    feat_sel = cfg["preprocessing"].get("feature_selection", {})
    use_alarm = feat_sel.get("alarm_features", True)
    use_ctx = feat_sel.get("context_features", True)

    if not use_alarm and not use_ctx:
        raise ValueError("Al menos uno de alarm_features o context_features debe estar activado")

    # ==================================================================
    # Caso ambos activos → devolvemos DOS coded_data independientes
    # ==================================================================
    # ==================================================================
    # NUEVA LÓGICA: solo generamos dos coded_data si feature_mode == "ensemble"
    # ==================================================================
    feature_mode = cfg["training"].get("feature_mode", "global")

    if feature_mode == "ensemble" and use_alarm and use_ctx:
        logger.info("MODO DUAL → generando dos codificaciones independientes")
        
        # 1. Solo alarm_features
        cfg_alarm = pickle.loads(pickle.dumps(cfg))
        cfg_alarm["preprocessing"]["feature_selection"]["context_features"] = False
        coded_alarm = _encode_single_group(df, split_idx, cfg_alarm, group_name="alarm", force_recompute=force_recompute)

        # 2. Solo context_features
        cfg_context = pickle.loads(pickle.dumps(cfg))
        cfg_context["preprocessing"]["feature_selection"]["alarm_features"] = False
        coded_context = _encode_single_group(df, split_idx, cfg_context, group_name="context", force_recompute=force_recompute)

        return coded_alarm, coded_context

    # ==================================================================
    # Caso único activo → codificación estándar
    # ==================================================================
    group = "alarm" if use_alarm else "context"
    logger.info(f"MODO ÚNICO → codificando solo grupo {group}")
    return _encode_single_group(df, split_idx, cfg, group_name=group, force_recompute=force_recompute)



def _encode_single_group(
    df: pd.DataFrame,
    split_idx: dict,
    cfg: dict,
    group_name: str,
    force_recompute: bool = False
) -> Tuple[Any]:
    """
    Codifica un solo grupo (alarm o context) con tu lógica original.
    """
    paths_cfg = cfg["paths"]
    enc_cfg = cfg["encoding"]
    prep_cfg = cfg["preprocessing"]
    features_cfg = cfg["features"]
    labels = cfg["data"]["labels"]

    # ------------------------------------------------------------------
    # 1. Nombre del problema
    # ------------------------------------------------------------------
    problem_name = "_".join([lbl[:3] for lbl in labels]) if len(labels) > 1 else labels[0][:3]

    # ------------------------------------------------------------------
    # 2. Tag de contexto → CORREGIDO: coherente con las features realmente usadas
    # ------------------------------------------------------------------
    contextual_cfg = prep_cfg.get("contextual", {})
    use_ctx_features = prep_cfg["feature_selection"].get("context_features", True)

    if not use_ctx_features:
        # Caso: solo alarm_features → forzamos _no_context (aunque contextual esté enabled)
        context_tag = "_no_context"
    else:
        # Caso: sí usamos contexto → calculamos el tag real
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

    # ------------------------------------------------------------------
    # 3. Nombre del archivo → ahora será único para cada caso
    # ------------------------------------------------------------------
    suffix = "" if group_name == "alarm" else "_CTXONLY"
    dataset_name = os.path.basename(paths_cfg["data_raw"]).replace(".csv", "")
    coding_filename = f"coded_data_{dataset_name}_{problem_name}{context_tag}{suffix}.pkl"
    coding_dir = os.path.join(paths_cfg["model_root"], "encoding")
    os.makedirs(coding_dir, exist_ok=True)
    coding_path = os.path.join(coding_dir, coding_filename)

    # ------------------------------------------------------------------
    # 4. Caché (respeta force_recompute y reset_all)
    # ------------------------------------------------------------------
    if os.path.exists(coding_path) and not cfg.get("reset_all", False) and not force_recompute:
        logger.info(f"Caché encontrada [{group_name}] → {coding_path}")
        with open(coding_path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # 5. Generación desde cero
    # ------------------------------------------------------------------
    if df is None or split_idx is None:
        raise FileNotFoundError(f"No hay datos para generar codificación de grupo '{group_name}'")

    logger.info(f"Generando codificación para grupo '{group_name}' → {coding_path}")

    # ==================================================================
    # Selección de features según grupo
    # ==================================================================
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

    # ------------------------------------------------------------------
    # 6. Codificación real
    # ------------------------------------------------------------------
    coded_data = func_encoding2(
        df_alarms=df,
        features=features,
        bincat_dict=enc_cfg.get("bincat_dict", {}),
        split_idx=split_idx,
        binary_type=enc_cfg.get("binary_type", "PlusMinusOne"),
        normalization=enc_cfg.get("normalization", "Standard"),
        num_folds=1,
        text_enc=enc_cfg.get("nlp_encoders", []) if use_alarm else [],
        feats2keep=feats2keep,
        data_out_path=coding_path,
        model_path=os.path.join(paths_cfg["model_root"], "encoders"),
        subversion=paths_cfg["subversion"],
    )

    # ------------------------------------------------------------------
    # 7. Guardado
    # ------------------------------------------------------------------
    with open(coding_path, "wb") as f:
        pickle.dump(coded_data, f)

    logger.info(f"Codificación generada [{group_name}] → {coding_path}")
    return coded_data