# src/training.py
"""
Módulo principal de entrenamiento y selección de modelos.
Funcionalidades principales:
- run_full_pipeline: orquesta todo el flujo con salto inteligente si ya existe codificación
- train_and_select_models: entrena, evalúa con múltiples realizaciones y guarda el mejor modelo
- Métrica de negocio personalizada: beneficio normalizado con costes asimétricos (FP vs FN)
- Soporte completo para estrategias:
    - "conf": modelo más estable (recomendado) → media de n_simus realizaciones
    - "ind": modelo con pico absoluto de beneficio (más arriesgado)
- Guardado exhaustivo de metadata: incluye matriz de confusión completa, costes, configuración, etc.
- Soporte para ensemble cuando se reciben dos coded_data (alarm + context)
"""
import logging
from datetime import datetime
from typing import Any, Tuple
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix
    
from itertools import product
import importlib
from pathlib import Path
from src.utils import _beneficio_metric, print_results
from src.ensembles import AlarmContextOptimizer, AlarmContextEnsemble

from libraries.functions import generate_model_configurations, compute_imbalance_ratio, estimate_alpha


logger = logging.getLogger(__name__)

# =============================================================================
# NUEVA FUNCIÓN: build cost-sensitive sample weights 
# =============================================================================
def _build_cost_sensitive_sample_weight(
    base_weight,
    y,
    costeN=1.0,
    costeP=1.0,
    normalize=False,
    clip_quantiles=None,
    include_ir=False,               # nuevo parámetro
    ir_value=None                   # si None, se calcula dentro
):
    """
    Build cost-sensitive sample weights...
    New parameters:
    include_ir : bool
        If True, multiplies weights by imbalance ratio (neg / pos)
    ir_value : float or None
        Precomputed IR; if None and include_ir=True, computes it
    """
    y_arr = np.asarray(y).astype(int).ravel()

    if base_weight is None:
        w_base = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_base = np.asarray(base_weight, dtype=np.float64).ravel()
        if w_base.shape[0] != y_arr.shape[0]:
            w_base = np.ones_like(y_arr, dtype=np.float64)

    w_base = w_base.copy()
    w_base[~np.isfinite(w_base)] = 1.0
    w_base[w_base <= 0] = 1.0

    # Si los costes son neutros y no pedimos IR → devolvemos base limpio
    if float(costeN) == 1.0 and float(costeP) == 1.0 and not include_ir:
        return w_base

    # Calcular IR si se pide y no se pasó
    if include_ir:
        pos_count = np.sum(y_arr == 1)
        if pos_count > 0:
            ir = np.sum(y_arr == 0) / pos_count
        else:
            ir = 1.0
        if ir_value is not None:
            ir = float(ir_value)
    else:
        ir = 1.0

    # Aplicar costes + IR
    class_cost = np.where(y_arr == 1, float(costeP), float(costeN))
    w = w_base * class_cost * ir

    if clip_quantiles is not None:
        q_low, q_high = clip_quantiles
        lo = np.quantile(w, q_low)
        hi = np.quantile(w, q_high)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            w = np.clip(w, lo, hi)

    if normalize:
        m = float(np.mean(w))
        if np.isfinite(m) and m > 0:
            w = w / m

    return w

# =============================================================================
# NUEVA FUNCIÓN: entrena UN SOLO modelo y devuelve su mejor configuración
# =============================================================================
def _train_single_model(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train_lab: np.ndarray,
    y_test_lab: np.ndarray,
    cw_train: np.ndarray,
    model_block: dict,
    cfg: dict,
    label_name: str,
    suffix: str = ""
) -> Tuple[Any, float, dict]:
    """
    Train a single model with hyperparameter grid search and multiple simulations,
    selecting the best configuration based on the chosen strategy.

    Supports cost-sensitive learning by either:
    - Using sample_weight with class-dependent costs, or
    - Injecting costs directly into model-specific parameters (e.g. scale_pos_weight, class_cost)

    Special handling for LSEnsemble: dynamic parameter generation for alpha, Q_RB_C, Q_RB_S, etc.

    Parameters
    ----------
    x_train : np.ndarray
        Training features.
    x_test : np.ndarray
        Validation/test features (used for selection).
    y_train_lab : np.ndarray
        Binary training labels (0/1).
    y_test_lab : np.ndarray
        Binary validation/test labels.
    cw_train : np.ndarray
        Base sample weights (e.g. expertise-based).
    model_block : dict
        Configuration block for the model (from config.yaml).
    cfg : dict
        Full configuration dictionary.
    label_name : str
        Name of the target label being predicted.
    suffix : str, optional
        Suffix for logging (e.g. "_ALARM", "_CTX"), by default "".

    Returns
    -------
    Tuple[Any, float, dict]
        - Best trained model
        - Best average/peak beneficio metric
        - Metadata dictionary with configuration and results
    """

    logger = logging.getLogger(__name__)

    model_name = model_block["name"]
    logger.info(f"\nEntrenando {model_name} para {label_name} {suffix}")

    # Import model class dynamically
    module_path, class_name = model_block["class"].rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_path), class_name)

    fixed_params = model_block.get("params", {})

    # ────────────────────────────────────────────────
    # Preparar grid de parámetros (con manejo especial para LSEnsemble)
    # ────────────────────────────────────────────────
    if 'LSEnsemble' in class_name:
        # ── Configuración dinámica específica de LSEnsemble ──
        input_size = x_train.shape[1]
        QP_tr = compute_imbalance_ratio(y_train_lab)  # Asume que esta función existe
        SW_optimization = model_block['LSE_optimization']['SW']
        QC_optimization = model_block['LSE_optimization']['QC']
        RI_C_optimization = model_block['LSE_optimization']['RI_C']
        RI_P_optimization = model_block['LSE_optimization']['RI_P']

        logger.info(
            f'LSEnsemble switches: SW={int(SW_optimization)}, QC={int(QC_optimization)}, '
            f'Cost={int(RI_C_optimization)}, Population={int(RI_P_optimization)}'
        )

        # Copy config blocks to avoid mutating the original YAML dictionary
        fixed_params = dict(model_block.get("params", {}))
        dynamic_params = model_block.get('dynamic_params', {})
        base_learner_params = dict(model_block.get("base_learner_params", {}))

        # Pass nested base learner configuration to LSEnsemble.__init__
        fixed_params["base_learner_params"] = base_learner_params

        # QC (Quality Control?)
        if not QC_optimization:
            dynamic_params["LS_Q_C"] = [1]

        # RI_C - Cost rebalance
        if RI_C_optimization:
            Q_RB_C = dynamic_params.get('LS_Q_RB_C', [])
            if isinstance(Q_RB_C, list) and len(Q_RB_C) > 0:
                if Q_RB_C[0] == "auto":
                    if len(Q_RB_C) > 1 and isinstance(Q_RB_C[1], int) and Q_RB_C[1] > 0:
                        n_items = Q_RB_C[1]
                        dynamic_params['LS_Q_RB_C'] = np.linspace(1, QP_tr, n_items).tolist()
                    else:
                        logger.error("Error in LSE config: When Q_RB_C[0]='auto', next element must be positive int")
                elif Q_RB_C[0] == "full":
                    dynamic_params['LS_Q_RB_C'] = [QP_tr]
        else:
            dynamic_params["LS_Q_RB_C"] = [1]

        # RI_P - Population/Sample rebalance
        if RI_P_optimization:
            Q_RB_P = dynamic_params.get('LS_Q_RB_S', [])  # Nota: parece que usas 'LS_Q_RB_S' aquí
            if isinstance(Q_RB_P, list) and len(Q_RB_P) > 0:
                if Q_RB_P[0] == "auto":
                    if len(Q_RB_P) > 1 and isinstance(Q_RB_P[1], int) and Q_RB_P[1] > 0:
                        n_items = Q_RB_P[1]
                        dynamic_params['LS_Q_RB_S'] = np.linspace(1, QP_tr, n_items).tolist()
                    else:
                        logger.error("Error in LSE config: When Q_RB_P[0]='auto', next element must be positive int")
                elif Q_RB_P[0] == "full":
                    dynamic_params['LS_Q_RB_S'] = [QP_tr]
        else:
            dynamic_params["LS_Q_RB_S"] = [1]

        # SW - Switching (alpha/beta?)
        if SW_optimization:
            Alpha = dynamic_params.get('LS_alpha', [])
            if isinstance(Alpha, list) and len(Alpha) > 0:
                if Alpha[0] == "auto":
                    if len(Alpha) > 1 and isinstance(Alpha[1], int) and Alpha[1] > 0:
                        alpha_start = estimate_alpha(QP_tr)  # Asume que esta función existe
                        n_items = Alpha[1]
                        dynamic_params['LS_alpha'] = np.round(
                            np.linspace(max(0.0, alpha_start - 0.2),
                                        min(0.45, alpha_start + 0.2), n_items), 3
                        ).tolist()
                    else:
                        logger.error("Error in LSE config: When Alpha[0]='auto', next element must be positive int")
        else:
            dynamic_params["LS_alpha"] = [0]
            dynamic_params["LS_beta"] = [0]

        # Construir el grid final para LSEnsemble
        grid = {
            "base_learner": [fixed_params.get('base_learner')],
            "optim": [fixed_params.get('optim')],
            "activation_fn": [fixed_params.get('activation_fn')],
            "loss_fn": [fixed_params.get('loss_fn')],
            "alpha": dynamic_params.get('LS_alpha', [0]),
            "beta": dynamic_params.get('LS_beta', [0]),
            "QC": dynamic_params.get('LS_Q_C', [1]),
            "Q_RB_S": dynamic_params.get('LS_Q_RB_S', [1]),
            "Q_RB_C": dynamic_params.get('LS_Q_RB_C', [1]),
            "num_experts": dynamic_params.get('LS_num_experts', [1]),
            "hidden_size": dynamic_params.get('LS_hidden_size', [64]),
            "drop_out": dynamic_params.get('LS_drop_out', [0.0]),
            "n_batch": dynamic_params.get('LS_n_batch', [128]),
            "n_epoch": dynamic_params.get('LS_n_epoch', [100]),
            "mode": dynamic_params.get('LS_mode', ['standard']),
            "input_size": [input_size],
        }

    else:
        # Para el resto de modelos: grid normal
        grid = model_block.get("grid", {})

    # Generar combinaciones
    combinations = list(product(*[grid[k] for k in grid])) if grid else [()]
    param_names = list(grid.keys()) if grid else []

    # ────────────────────────────────────────────────
    # Configuración general: costes, IR, etc.
    # ────────────────────────────────────────────────
    strategy = cfg["training"]["model_selection"]
    n_simus = cfg["training"]["n_simus"]
    costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
    costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

    pos_count = np.sum(y_train_lab == 1)
    ir_train = np.sum(y_train_lab == 0) / pos_count if pos_count > 0 else 1.0

    # ────────────────────────────────────────────────
    # Determinar si el modelo maneja costes internamente
    # ────────────────────────────────────────────────
    handles_cost_internally = False
    cost_param_name = None
    cost_param_value = None

    current_params_example = {**fixed_params}

    include_ir_in_weights = False
    if model_name == "RandomForestClassifier":
        include_ir_in_weights = True

    if 'LSEnsemble' in class_name:
        # LSEnsemble podría manejar costes internamente vía parámetros dinámicos
        # → por ahora asumimos que usa sample_weight (ajusta si tiene su propio mecanismo)
        pass
    elif model_name == "MLPBayesBinW":
        handles_cost_internally = True
        cost_param_name = "class_cost"
        cost_param_value = [float(costeN), float(costeP)]
    elif model_name in ("LGBMClassifier", "XGBClassifier"):
        requested_spw = current_params_example.get("scale_pos_weight", None)
        if requested_spw == "auto_cost":
            handles_cost_internally = True
            cost_param_name = "scale_pos_weight"
            cost_param_value = ir_train * (costeP / max(costeN, 1e-6))
        elif requested_spw in ("auto", "auto_ir"):
            handles_cost_internally = True
            cost_param_name = "scale_pos_weight"
            cost_param_value = ir_train

    # ────────────────────────────────────────────────
    # Preparar sample weights
    # ────────────────────────────────────────────────
    normalize = False
    clip_quantiles = None

    if handles_cost_internally:
        cw_train_cs = _build_cost_sensitive_sample_weight(
            base_weight=cw_train,
            y=y_train_lab,
            costeN=1.0,
            costeP=1.0,
            normalize=normalize,
            clip_quantiles=clip_quantiles,
            include_ir=False
        )
        weighting_mode = f"base weights only (costs by {model_name} param)"
    else:
        cw_train_cs = _build_cost_sensitive_sample_weight(
            base_weight=cw_train,
            y=y_train_lab,
            costeN=costeN,
            costeP=costeP,
            normalize=normalize,
            clip_quantiles=clip_quantiles,
            include_ir=include_ir_in_weights
        )
        weighting_mode = f"base × class_cost({costeN}, {costeP})"

    if include_ir_in_weights:
        weighting_mode += " + imbalance ratio"

    w_mean = float(np.mean(cw_train_cs))
    w_p95 = float(np.quantile(cw_train_cs, 0.95))
    w_max = float(np.max(cw_train_cs))
    logger.info(
        f"Weighting mode: {weighting_mode} | "
        f"mean={w_mean:.4g}  p95={w_p95:.4g}  max={w_max:.4g}"
    )

    # ────────────────────────────────────────────────
    # Búsqueda de hiperparámetros + simulaciones
    # ────────────────────────────────────────────────
    best_metric = -np.inf
    best_model = None
    best_params = None
    best_sim_metrics = []

    base_learner_params = dict(model_block.get("base_learner_params", {}))

    for idx_conf, params_tuple in enumerate(combinations):
        param_dict = dict(zip(param_names, params_tuple)) if param_names else {}
        current_params = {**fixed_params, **param_dict}
    
        # Inject nested base learner configuration only for
        # LSEnsemble + CalibratedBooster
        if (
            "LSEnsemble" in class_name
            and current_params.get("base_learner") == "CalibratedBooster"
        ):
            current_params["base_learner_params"] = dict(base_learner_params)
    
            # Optional inheritance rule for calibration
            if (
                current_params.get("calibration_method") is None
                and "calibration_method" in base_learner_params
            ):
                current_params["calibration_method"] = base_learner_params["calibration_method"]

        if handles_cost_internally and cost_param_name:
            current_params[cost_param_name] = cost_param_value
            if model_name == "LGBMClassifier":
                current_params.pop("is_unbalance", None)

        logger.info(f" Config {idx_conf+1}/{len(combinations)} → {param_dict or 'default'}")

        sim_metrics = []
        for _ in range(n_simus):
            model = model_class(**current_params)

            if model_name == "MLPClassifier":
                try:
                    model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)
                except TypeError:
                    model.fit(x_train, y_train_lab)
            else:
                model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)

            y_pred = model.predict(x_test)
            metric = _beneficio_metric(y_test_lab, y_pred, costeN, costeP)
            sim_metrics.append(metric)

        avg_metric = np.mean(sim_metrics)
        std_metric = np.std(sim_metrics)
        peak_metric = max(sim_metrics) if sim_metrics else 0.0
        candidate_metric = avg_metric if strategy == "conf" else peak_metric

        if candidate_metric > best_metric:
            best_metric = candidate_metric
            best_params = current_params.copy()
            best_sim_metrics = sim_metrics.copy()
            logger.info(f" Nueva mejor configuración | Beneficio = {best_metric:.5f} ±{std_metric:.5f}")

            best_model = model_class(**best_params)
            if model_name == "MLPClassifier":
                try:
                    best_model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)
                except TypeError:
                    best_model.fit(x_train, y_train_lab)
            else:
                best_model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)

    # ────────────────────────────────────────────────
    # Evaluación final y metadata
    # ────────────────────────────────────────────────
    y_pred = best_model.predict(x_test)
    cm = confusion_matrix(y_test_lab, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = (cm if len(cm) == 4 else (cm[0], 0, 0, cm[1]) if len(cm) == 2 else (0, 0, 0, 0))

    model_config = best_model.get_params() if hasattr(best_model, "get_params") else {}

    metadata = {
        "label": label_name,
        "model": model_name,
        "strategy": strategy,
        "config": best_params,
        "trained_params": model_config,
        "costeN": int(costeN),
        "costeP": int(costeP),
        "train_weighting": weighting_mode,
        "beneficio_medio": float(best_metric),
        "beneficio_std": float(np.std(best_sim_metrics)) if best_sim_metrics else 0.0,
        "confusion_matrix": [int(tn), int(fp), int(fn), int(tp)],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "fecha_guardado": datetime.now().isoformat(),
    }

    return best_model, best_metric, metadata

# =============================================================================
# Pipeline principal (compatible con SEL/FINAL)
# =============================================================================
def run_full_pipeline(cfg: dict) -> None:
    from .data_loading import load_data
    from .preprocessing import preprocess
    from .contextual_features import add_contextual_stats
    from .splitting import get_or_create_split
    from .encoding import get_or_create_encoding

    try:
        coded_data = get_or_create_encoding(df=None, split_idx=None, cfg=cfg)
        logger.info("Codificación previa encontrada → se salta preprocesamiento y codificación")
        train_and_select_models(coded_data, cfg)
        return
    except FileNotFoundError:
        logger.info("No existe codificación previa → se ejecuta el pipeline completo")

    df = load_data(cfg)
    df = preprocess(df, cfg)
    if cfg["preprocessing"]["contextual"]["enabled"]:
        df = add_contextual_stats(df, cfg)

    split_idx = get_or_create_split(df, cfg)
    coded_data = get_or_create_encoding(df, split_idx, cfg)
    train_and_select_models(coded_data, cfg)


# =============================================================================
# Entrenamiento y selección de modelos (GLOBAL + ENSEMBLE, con o sin VAL)
# =============================================================================
def train_and_select_models(coded_data, cfg: dict) -> None:
    """
    Train and select models supporting 4 scenarios:

    1) GLOBAL no validation:
       coded_data = coded (list len=12)

    2) GLOBAL with validation:
       coded_data = (coded_sel, coded_final)
         - coded_sel   : train/val  (val appears as x_test)
         - coded_final : train+val/test (test real appears as x_test)

    3) ENSEMBLE no validation (feature_mode == "ensemble"):
       coded_data = (coded_alarm, coded_context)

    4) ENSEMBLE with validation (feature_mode == "ensemble"):
       coded_data = ((alarm_sel, ctx_sel), (alarm_final, ctx_final))

    Methodology when validation exists:
      - Select hyperparameters on VAL (coded_sel)
      - Refit on TRAIN+VAL (coded_final)
      - Report on TEST (coded_final)
    """
    labels_cfg = cfg["data"]["labels"]
    strategy = cfg["training"]["model_selection"]

    # ----------------------------
    # Helpers to detect formats
    # ----------------------------
    def _is_coded_data(obj):
        # func_encoding2 returns list of length 12
        return isinstance(obj, list) and len(obj) == 12

    def _get_model_block(model_name):
        """
        Return the model block from cfg['training']['models'] by name.
        Only considers enabled models.
        """
        for block in cfg["training"]["models"]:
            if block.get("enabled", False) and block["name"] == model_name:
                return block
        raise ValueError(f"Modelo '{model_name}' no encontrado o deshabilitado")

    def _is_ensemble_sel_final(obj):
        # ((alarm_sel, ctx_sel), (alarm_final, ctx_final))
        if cfg.get("training", {}).get("feature_mode", "global") != "ensemble":
            return False
        return (
            isinstance(obj, tuple) and len(obj) == 2
            and isinstance(obj[0], tuple) and len(obj[0]) == 2
            and _is_coded_data(obj[0][0]) and _is_coded_data(obj[0][1])
            and isinstance(obj[1], tuple) and len(obj[1]) == 2
            and _is_coded_data(obj[1][0]) and _is_coded_data(obj[1][1])
        )

    def _is_ensemble_pair(obj):
        # (coded_alarm, coded_context)
        if cfg.get("training", {}).get("feature_mode", "global") != "ensemble":
            return False
        return isinstance(obj, tuple) and len(obj) == 2 and _is_coded_data(obj[0]) and _is_coded_data(obj[1])

    def _is_global_sel_final(obj):
        # (coded_sel, coded_final) only if feature_mode is NOT ensemble
        if cfg.get("training", {}).get("feature_mode", "global") == "ensemble":
            return False
        return isinstance(obj, tuple) and len(obj) == 2 and _is_coded_data(obj[0]) and _is_coded_data(obj[1])

    def _refit_best_model(model_block, best_params, X_fit, y_fit, sample_weight):
        """
        Refit a model with best_params on the provided fit set.
        Keeps special-cases compatible with your _train_single_model logic.
        """
        model_name = model_block["name"]
        module_path, class_name = model_block["class"].rsplit(".", 1)
        model_class = getattr(importlib.import_module(module_path), class_name)

        model = model_class(**best_params)

        if model_name == "MLPClassifier":
            try:
                model.fit(X_fit, y_fit, sample_weight=sample_weight)
            except TypeError:
                model.fit(X_fit, y_fit)
        else:
            model.fit(X_fit, y_fit, sample_weight=sample_weight)

        return model

    # ==================================================================
    # Output dir (common)
    # ==================================================================
    dataset_name = Path(cfg["paths"]["data_raw"]).stem
    month_str = dataset_name.split("_")[-1][:3]
    context_tag = "no_context"
    if cfg["preprocessing"]["contextual"]["enabled"]:
        window = cfg["preprocessing"]["contextual"]["window"]
        minutes = int(pd.Timedelta(window).total_seconds() / 60)
        context_tag = f"{minutes // 60}h" if minutes >= 60 else f"{minutes}min"

    output_dir = Path(cfg["paths"]["model_root"]) / f"{month_str}_{context_tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_save_root = output_dir / f"model_{cfg['paths']['subversion']}"
    model_save_root.mkdir(exist_ok=True)

    logger.info(f"Modelos se guardarán en: {model_save_root}/")

    # ==================================================================
    # CASE A: ENSEMBLE WITH VALIDATION
    # coded_data = ((alarm_sel, ctx_sel), (alarm_final, ctx_final))
    # ==================================================================
    if _is_ensemble_sel_final(coded_data):
        (coded_alarm_sel, coded_ctx_sel), (coded_alarm_final, coded_ctx_final) = coded_data
        ens_cfg = cfg["training"]["ensemble"]
    
        alarm_block = _get_model_block(ens_cfg["alarm_model_name"])
        context_block = _get_model_block(ens_cfg["context_model_name"])
    
        # SEL = train/val
        x_train_list_a, x_val_list_a, y_train_list, y_val_list, _, _, _, df_train_list, df_val_list, _, _, _ = coded_alarm_sel
        x_train_list_c, x_val_list_c = coded_ctx_sel[0], coded_ctx_sel[1]
    
        # FINAL = train+val/test
        x_trf_list_a, x_test_list_a, y_trf_list, y_test_list, _, _, _, df_trf_list, df_test_list, _, _, _ = coded_alarm_final
        x_trf_list_c, x_test_list_c = coded_ctx_final[0], coded_ctx_final[1]
    
        fold = 0
    
        # Train (SEL)
        x_train_alarm = np.asarray(x_train_list_a[fold], dtype=np.float32)
        x_val_alarm = np.asarray(x_val_list_a[fold], dtype=np.float32)
        x_train_ctx = np.asarray(x_train_list_c[fold], dtype=np.float32)
        x_val_ctx = np.asarray(x_val_list_c[fold], dtype=np.float32)
    
        y_train = y_train_list[fold]
        y_val = y_val_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()
        cw_val = df_val_list[fold]["weight"].to_numpy()
    
        # Train+Val (FINAL train)
        x_trf_alarm = np.asarray(x_trf_list_a[fold], dtype=np.float32)
        x_trf_ctx = np.asarray(x_trf_list_c[fold], dtype=np.float32)
        y_trf = y_trf_list[fold]
        cw_trf = df_trf_list[fold]["weight"].to_numpy()
    
        # Test real (FINAL test)
        x_test_alarm = np.asarray(x_test_list_a[fold], dtype=np.float32)
        x_test_ctx = np.asarray(x_test_list_c[fold], dtype=np.float32)
        y_test = y_test_list[fold]
    
        logger.info("=" * 90)
        logger.info("MODO ENSEMBLE + VALIDACIÓN → seleccionar en VAL, reentrenar en TRAIN+VAL, reportar en TEST")
        logger.info("=" * 90)
    
        # Fusion grids
        alpha_cfg = ens_cfg.get("alpha", {})
        alphas = (
            np.linspace(alpha_cfg.get("start", 0.0), alpha_cfg.get("stop", 1.0), alpha_cfg.get("steps", 21))
            if alpha_cfg.get("optimize", False) else np.array([float(alpha_cfg.get("value", 0.5))], dtype=float)
        )
    
        thresh_cfg = ens_cfg.get("threshold", {})
        thresholds = (
            np.linspace(thresh_cfg.get("start", 0.1), thresh_cfg.get("stop", 0.9), thresh_cfg.get("steps", 81))
            if thresh_cfg.get("optimize", False) else np.array([float(thresh_cfg.get("value", 0.5))], dtype=float)
        )
    
        fusion_layer = ens_cfg.get("fusion_layer", "linear")
    
        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("=" * 90)
            logger.info(f"ENSEMBLE (VAL→TEST) PARA ETIQUETA: {label_name.upper()}")
            logger.info("=" * 90)
    
            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]
    
            y_train_lab = y_train[:, label_idx]
            y_val_lab = y_val[:, label_idx]
            y_trf_lab = y_trf[:, label_idx]
            y_test_lab = y_test[:, label_idx]
    
            # 1) Select base models on VAL (train -> val)
            model_alarm_sel, _, meta_alarm_sel = _train_single_model(
                x_train=x_train_alarm, x_test=x_val_alarm,
                y_train_lab=y_train_lab, y_test_lab=y_val_lab,
                cw_train=cw_train, model_block=alarm_block,
                cfg=cfg, label_name=label_name, suffix="_ALARM_SEL"
            )
            # EvaluaciÛn final
            y_pred_alarm = model_alarm_sel.predict(x_val_alarm) 
            cm = confusion_matrix(y_val_lab, y_pred_alarm, labels=[0, 1]).ravel()
            tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

            final_beneficio = _beneficio_metric(y_val_lab, y_pred_alarm, costeN, costeP)
            logger.info(f"MODEL FOR ALARMS - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
            
            model_ctx_sel, _, meta_ctx_sel = _train_single_model(
                x_train=x_train_ctx, x_test=x_val_ctx,
                y_train_lab=y_train_lab, y_test_lab=y_val_lab,
                cw_train=cw_train, model_block=context_block,
                cfg=cfg, label_name=label_name, suffix="_CTX_SEL"
            )
            # EvaluaciÛn final
            y_pred_ctx = model_ctx_sel.predict(x_val_ctx) 
            cm = confusion_matrix(y_val_lab, y_pred_ctx, labels=[0, 1]).ravel()
            tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

            final_beneficio = _beneficio_metric(y_val_lab, y_pred_ctx, costeN, costeP)

            logger.info(f"MODEL FOR CONTEXT - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)

            # 2) Optimize fusion on VAL (SEL feature space)
            n_alarm_features_sel = x_val_alarm.shape[1]
            alarm_slice_sel = slice(0, n_alarm_features_sel)
            context_slice_sel = slice(n_alarm_features_sel, None)
    
            optimizer_sel = AlarmContextOptimizer(model_alarm_sel, model_ctx_sel)
            _, best_benef_val, meta_fusion_val = optimizer_sel.optimize(
                X_test_full=np.hstack([x_val_alarm, x_val_ctx]),
                y_test=y_val_lab,
                alarm_cols=alarm_slice_sel,
                context_cols=context_slice_sel,
                alphas=alphas,
                thresholds=thresholds,
                criteria=ens_cfg.get("selection_criteria", "max_beneficio"),
                costeN=costeN,
                costeP=costeP,
                fusion_layer=fusion_layer,
                base_weight=cw_val,
                logreg_C=float(ens_cfg.get("logreg_C", 10.0)),
            )
    
            # 3) Refit base models on TRAIN+VAL (FINAL feature space)
            best_params_alarm = meta_alarm_sel.get("config", {}) or {}
            best_params_ctx = meta_ctx_sel.get("config", {}) or {}
    
            cw_trf_cs = _build_cost_sensitive_sample_weight(
                base_weight=cw_trf,
                y=y_trf_lab,
                costeN=costeN,
                costeP=costeP,
                normalize=False,
                clip_quantiles=None,
            )
    
            model_alarm_final = _refit_best_model(
                alarm_block, best_params_alarm,
                X_fit=x_trf_alarm, y_fit=y_trf_lab,
                sample_weight=cw_trf_cs
            )
            model_ctx_final = _refit_best_model(
                context_block, best_params_ctx,
                X_fit=x_trf_ctx, y_fit=y_trf_lab,
                sample_weight=cw_trf_cs
            )
    
            # IMPORTANT: Do NOT re-optimize fusion on VAL with FINAL models (SEL vs FINAL feature mismatch possible).
            fusion = meta_fusion_val.get("fusion_layer", "linear")
            if fusion != "linear":
                raise ValueError(
                    "With validation, only fusion_layer='linear' is safe unless SEL and FINAL feature spaces match."
                )
    
            alpha_star = float(meta_fusion_val["alpha"])
            th_star = float(meta_fusion_val["threshold"])
    
            ensemble_final = AlarmContextEnsemble(
                model_alarm_final, model_ctx_final,
                weight_alarm=alpha_star, threshold=th_star
            )
            meta_fusion_final = dict(meta_fusion_val)
    
            # 4) Final evaluation on TEST real (FINAL feature space)
            n_alarm_features_final = x_test_alarm.shape[1]
            alarm_slice_final = slice(0, n_alarm_features_final)
            context_slice_final = slice(n_alarm_features_final, None)
    
            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = ensemble_final.predict(
                X_full_test, alarm_cols=alarm_slice_final, context_cols=context_slice_final
            )
    
            cm = confusion_matrix(y_test_lab, y_pred_final, labels=[0, 1]).ravel()
            tn, fp, fn, tp = cm if cm.size == 4 else (cm[0], 0, 0, cm[1])
    
            final_beneficio = _beneficio_metric(y_test_lab, y_pred_final, costeN, costeP)
    
            logger.info(f"ENSEMBLE FINAL (TEST) - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
    
            fusion = meta_fusion_final.get("fusion_layer", fusion_layer)
            if fusion == "linear":
                logger.info(
                    f"Mejor fusión = linear | α = {meta_fusion_final.get('alpha', 0.0):.3f} | "
                    f"threshold = {meta_fusion_final.get('threshold', 0.5):.3f}"
                )
            else:
                logger.info(
                    f"Mejor fusión = {fusion} | threshold = {meta_fusion_final.get('threshold', 0.5):.3f}"
                )
    
            save_path = model_save_root / f"{label_name}_ENSEMBLE_FINAL_{fusion.upper()}.joblib"
            joblib.dump({
                "model": ensemble_final,
                "model_alarm": model_alarm_final,
                "model_context": model_ctx_final,
                "metadata": {
                    **meta_fusion_final,
                    "label": label_name,
                    "costeN": int(costeN),
                    "costeP": int(costeP),
                    "beneficio_val": float(best_benef_val),
                    "beneficio_test": float(final_beneficio),
                    "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                },
                "config_snapshot": cfg
            }, save_path)
            logger.info(f"Ensemble guardado → {save_path.name}")
    
        return

    # ==================================================================
    # CASE B: ENSEMBLE WITHOUT VALIDATION (legacy)
    # coded_data = (coded_alarm, coded_context)
    # ==================================================================
    if _is_ensemble_pair(coded_data):
        coded_alarm, coded_context = coded_data
        ens_cfg = cfg["training"]["ensemble"]

        alarm_block = _get_model_block(ens_cfg["alarm_model_name"])
        context_block = _get_model_block(ens_cfg["context_model_name"])

        x_train_list_a, x_test_list_a, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_alarm
        x_train_list_c, x_test_list_c = coded_context[0], coded_context[1]

        fold = 0
        x_train_alarm = np.asarray(x_train_list_a[fold], dtype=np.float32)
        x_test_alarm = np.asarray(x_test_list_a[fold], dtype=np.float32)
        x_train_ctx = np.asarray(x_train_list_c[fold], dtype=np.float32)
        x_test_ctx = np.asarray(x_test_list_c[fold], dtype=np.float32)

        y_train = y_train_list[fold]
        y_test = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        alpha_cfg = ens_cfg.get("alpha", {})
        alphas = (
            np.linspace(alpha_cfg.get("start", 0.0), alpha_cfg.get("stop", 1.0), alpha_cfg.get("steps", 21))
            if alpha_cfg.get("optimize", False) else np.array([float(alpha_cfg.get("value", 0.5))], dtype=float)
        )

        thresh_cfg = ens_cfg.get("threshold", {})
        thresholds = (
            np.linspace(thresh_cfg.get("start", 0.1), thresh_cfg.get("stop", 0.9), thresh_cfg.get("steps", 81))
            if thresh_cfg.get("optimize", False) else np.array([float(thresh_cfg.get("value", 0.5))], dtype=float)
        )

        fusion_layer = ens_cfg.get("fusion_layer", "linear")
        logger.info("="*90)
        logger.info("MODO ENSEMBLE (legacy) → selección/evaluación en x_test del coded_data")
            
        for label_idx, label_name in enumerate(labels_cfg):
            logger.info(f"ENTRENANDO PARA ETIQUETA: {label_name.upper()}")
            logger.info("="*90)
            y_train_lab = y_train[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

            model_alarm, _, _ = _train_single_model(
                x_train=x_train_alarm, x_test=x_test_alarm,
                y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                cw_train=cw_train, model_block=alarm_block,
                cfg=cfg, label_name=label_name, suffix="_ALARM"
            )
            # EvaluaciÛn final
            y_pred_alarm = model_alarm.predict(x_test_alarm) 
            cm = confusion_matrix(y_test_lab, y_pred_alarm, labels=[0, 1]).ravel()
            tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

            final_beneficio = _beneficio_metric(y_test_lab, y_pred_alarm, costeN, costeP)

            logger.info(f"MODEL FOR ALARMS - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)

            model_ctx, _, _ = _train_single_model(
                x_train=x_train_ctx, x_test=x_test_ctx,
                y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                cw_train=cw_train, model_block=context_block,
                cfg=cfg, label_name=label_name, suffix="_CTX"
            )
            # EvaluaciÛn final
            y_pred_ctx = model_ctx.predict(x_test_ctx) 
            cm = confusion_matrix(y_test_lab, y_pred_ctx, labels=[0, 1]).ravel()
            tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

            final_beneficio = _beneficio_metric(y_test_lab, y_pred_ctx, costeN, costeP)

            logger.info(f"MODEL FOR CONTEXT - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)

            n_alarm_features = x_test_alarm.shape[1]
            alarm_slice = slice(0, n_alarm_features)
            context_slice = slice(n_alarm_features, None)

            optimizer = AlarmContextOptimizer(model_alarm, model_ctx)
            ensemble_final, _, meta = optimizer.optimize(
                X_test_full=np.hstack([x_train_alarm, x_train_ctx]), # np.hstack([x_test_alarm, x_test_ctx]), # 
                y_test=y_train_lab, # y_test_lab, #  
                alarm_cols=alarm_slice,
                context_cols=context_slice,
                alphas=alphas,
                thresholds=thresholds,
                criteria=ens_cfg.get("selection_criteria", "max_beneficio"),
                costeN=costeN,
                costeP=costeP,
                fusion_layer=fusion_layer,
                base_weight=None,
                logreg_C=float(ens_cfg.get("logreg_C", 10.0)),
            )

            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = ensemble_final.predict(X_full_test, alarm_cols=alarm_slice, context_cols=context_slice)

            cm = confusion_matrix(y_test_lab, y_pred_final, labels=[0, 1]).ravel()
            tn, fp, fn, tp = cm if cm.size == 4 else (cm[0], 0, 0, cm[1])
            final_beneficio = _beneficio_metric(y_test_lab, y_pred_final, costeN, costeP)

            logger.info(f"ENSEMBLE FINAL - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
            fusion = fusion_layer
            if fusion == "linear":
                logger.info(
                    f"Mejor fusión = linear | α = {meta.get('alpha', 0.0):.3f} | "
                    f"threshold = {meta.get('threshold', 0.5):.3f}"
                )
            else:
                logger.info(
                    f"Mejor fusión = {fusion} | threshold = {meta.get('threshold', 0.5):.3f}"
                )

            save_path = model_save_root / f"{label_name}_ENSEMBLE_FINAL_{fusion_layer.upper()}_{strategy.upper()}.joblib"
            joblib.dump({
                "model": ensemble_final,
                "model_alarm": model_alarm,
                "model_context": model_ctx,
                "metadata": {
                    **meta,
                    "label": label_name,
                    "costeN": int(costeN),
                    "costeP": int(costeP),
                    "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                    "beneficio_test": float(final_beneficio),
                },
                "config_snapshot": cfg
            }, save_path)

            logger.info(f"Ensemble guardado → {save_path.name}")

        return

    # ==================================================================
    # CASE C: GLOBAL WITH VALIDATION
    # coded_data = (coded_sel, coded_final)
    # ==================================================================
    if _is_global_sel_final(coded_data):
        coded_sel, coded_final = coded_data

        # SEL = train/val (val as x_test)
        x_train_list, x_val_list, y_train_list, y_val_list, _, _, _, df_train_list, df_val_list, _, _, _ = coded_sel
        # FINAL = train+val/test
        x_trf_list, x_test_list, y_trf_list, y_test_list, _, _, _, df_trf_list, df_test_list, _, _, _ = coded_final

        fold = 0
        x_train = np.asarray(x_train_list[fold], dtype=np.float32)
        x_val = np.asarray(x_val_list[fold], dtype=np.float32)
        y_train = y_train_list[fold]
        y_val = y_val_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        x_trf = np.asarray(x_trf_list[fold], dtype=np.float32)
        y_trf = y_trf_list[fold]
        cw_trf = df_trf_list[fold]["weight"].to_numpy()

        x_test = np.asarray(x_test_list[fold], dtype=np.float32)
        y_test = y_test_list[fold]

        logger.info("=" * 90)
        logger.info("MODO GLOBAL + VALIDACIÓN → seleccionar en VAL, reentrenar en TRAIN+VAL, reportar en TEST")

        for label_idx, label_name in enumerate(labels_cfg):
            logger.info(f"ETIQUETA: {label_name.upper()}")
            logger.info("=" * 90)

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

            y_train_lab = y_train[:, label_idx]
            y_val_lab = y_val[:, label_idx]
            y_trf_lab = y_trf[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            for model_block in cfg["training"]["models"]:
                if not model_block.get("enabled", False):
                    continue

                # 1) select best params on VAL
                _, _, meta_sel = _train_single_model(
                    x_train=x_train, x_test=x_val,
                    y_train_lab=y_train_lab, y_test_lab=y_val_lab,
                    cw_train=cw_train, model_block=model_block,
                    cfg=cfg, label_name=label_name
                )

                best_params = meta_sel.get("config", {}) or {}

                # 2) refit on TRAIN+VAL (FINAL train)
                cw_trf_cs = _build_cost_sensitive_sample_weight(
                    base_weight=cw_trf,
                    y=y_trf_lab,
                    costeN=costeN,
                    costeP=costeP,
                    normalize=False,
                    clip_quantiles=None,
                )

                model_final = _refit_best_model(
                    model_block, best_params,
                    X_fit=x_trf, y_fit=y_trf_lab,
                    sample_weight=cw_trf_cs
                )

                # 3) test evaluation
                y_pred = model_final.predict(x_test)
                cm = confusion_matrix(y_test_lab, y_pred, labels=[0, 1]).ravel()
                tn, fp, fn, tp = cm if cm.size == 4 else (cm[0], 0, 0, cm[1])
                final_beneficio = _beneficio_metric(y_test_lab, y_pred, costeN, costeP)

                logger.info(f"MODEL FINAL (TEST) - {label_name.upper()} - {model_block['name']}")
                print_results(tn, fp, fn, tp, final_beneficio)

                filename = model_save_root / f"{label_name}_{model_block['name']}_{strategy.upper()}_FINAL.joblib"
                joblib.dump({
                    "model": model_final,
                    "metadata": {
                        **meta_sel,
                        "beneficio_test": float(final_beneficio),
                        "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                    }
                }, filename)

                logger.info(f"Guardado {model_block['name']} → {filename.name} | Beneficio(TEST) = {final_beneficio:.5f}")

        logger.info("Entrenamiento completado con éxito")
        return

    # ==================================================================
    # CASE D: GLOBAL WITHOUT VALIDATION (legacy)
    # coded_data = coded (list len=12)
    # ==================================================================
    if _is_coded_data(coded_data):
        x_train_list, x_test_list, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_data

        fold = 0
        x_train = np.asarray(x_train_list[fold], dtype=np.float32)
        x_test = np.asarray(x_test_list[fold], dtype=np.float32)
        y_train = y_train_list[fold]
        y_test = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        logger.info(
            f"MODO GLOBAL (legacy) → Entrenando {sum(1 for m in cfg['training']['models'] if m.get('enabled', False))} modelos independientes"
        )

        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("=" * 90)
            logger.info(f"ETIQUETA: {label_name.upper()}")
            logger.info("=" * 90)

            y_train_lab = y_train[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            for model_block in cfg["training"]["models"]:
                if not model_block.get("enabled", False):
                    continue

                best_model, beneficio, metadata = _train_single_model(
                    x_train=x_train, x_test=x_test,
                    y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                    cw_train=cw_train, model_block=model_block,
                    cfg=cfg, label_name=label_name
                )

                filename = model_save_root / f"{label_name}_{metadata['model']}_{strategy.upper()}.joblib"
                joblib.dump({"model": best_model, "metadata": metadata}, filename)
                logger.info(f"Guardado {metadata['model']} → {filename.name} | Beneficio = {beneficio:.5f}")

        logger.info("Entrenamiento completado con éxito")
        return

    raise ValueError("Formato de coded_data no reconocido (GLOBAL/ENSEMBLE, con o sin VAL).")