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
import os
import logging
from datetime import datetime
from typing import Any, Tuple, Union
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix
from itertools import product
import importlib
from pathlib import Path
from src.utils import _beneficio_metric, print_results
from src.ensembles import AlarmContextOptimizer

logger = logging.getLogger(__name__)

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
    model_name = model_block["name"]
    logger.info(f"\nEntrenando {model_name} para {label_name} {suffix}")

    module_path, class_name = model_block["class"].rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_path), class_name)

    fixed_params = model_block.get("params", {})
    grid = model_block.get("grid", {})
    combinations = list(product(*[grid[k] for k in grid])) if grid else [()]
    param_names = list(grid.keys()) if grid else []

    strategy = cfg["training"]["model_selection"]
    n_simus = cfg["training"]["n_simus"]
    costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
    costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

    best_metric = -np.inf
    best_model = None
    best_params = None
    best_sim_metrics = []

    # Calcular IR una vez para XGB
    ir_train = np.sum(y_train_lab == 0) / np.sum(y_train_lab == 1) if np.sum(y_train_lab == 1) > 0 else 1.0

    for idx_conf, params_tuple in enumerate(combinations):
        param_dict = dict(zip(param_names, params_tuple)) if param_names else {}
        current_params = {**fixed_params, **param_dict}

        if model_name == "MLPBayesBinW":
            current_params["class_cost"] = [costeN, costeP]

        if model_name == "XGBClassifier" and current_params.get("scale_pos_weight") == "auto":
            current_params["scale_pos_weight"] = ir_train

        logger.info(f" Config {idx_conf+1}/{len(combinations)} → {param_dict or 'default'}")

        sim_metrics = []
        for _ in range(n_simus):
            model = model_class(**current_params)
            if model_name == "MLPClassifier":
                model.fit(x_train, y_train_lab)
            else:
                model.fit(x_train, y_train_lab, sample_weight=cw_train)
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

            # Reentrenar con la mejor configuración (o usar el último model si prefieres evitar variabilidad)
            best_model = model_class(**best_params)
            if model_name == "MLPClassifier":
                best_model.fit(x_train, y_train_lab)
            else:
                best_model.fit(x_train, y_train_lab, sample_weight=cw_train)

    # Evaluación final del mejor modelo
    y_pred = best_model.predict(x_test)
    cm = confusion_matrix(y_test_lab, y_pred).ravel()
    tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

    # Configuración completa del modelo entrenado (útil para reproducibilidad)
    model_config = best_model.get_params() if hasattr(best_model, "get_params") else {}

    metadata = {
        "label": label_name,
        "model": model_name,
        "strategy": strategy,
        "config": best_params,  # parámetros del grid
        "trained_params": model_config,  # parámetros finales del modelo entrenado
        "costeN": int(costeN),
        "costeP": int(costeP),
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
# Pipeline principal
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
# Entrenamiento y selección de modelos
# =============================================================================
def train_and_select_models(coded_data: Union[Tuple[Any], Tuple[Tuple[Any], Tuple[Any]]], cfg: dict) -> None:
    labels_cfg = cfg["data"]["labels"]
    strategy = cfg["training"]["model_selection"]

    # ==================================================================
    # CÁLCULO ÚNICO DEL DIRECTORIO DE SALIDA (común a ambos modos)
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
    # MODO ENSEMBLE: dos coded_data
    # ==================================================================
    if isinstance(coded_data, tuple) and len(coded_data) == 2:
        coded_alarm, coded_context = coded_data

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

        ens_cfg = cfg["training"]["ensemble"]

        def get_model_block(model_name: str):
            for block in cfg["training"]["models"]:
                if block.get("enabled", False) and block["name"] == model_name:
                    return block
            raise ValueError(f"Modelo '{model_name}' no encontrado o deshabilitado")

        alarm_block = get_model_block(ens_cfg["alarm_model_name"])
        context_block = get_model_block(ens_cfg["context_model_name"])

        logger.info("="*90)
        logger.info("MODO ENSEMBLE → dos modelos independientes + combinación ponderada")
        logger.info("="*90)

        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("="*90)
            logger.info(f"ENTRENANDO ENSEMBLE PARA ETIQUETA: {label_name.upper()}")
            logger.info("="*90)

            y_train_lab = y_train[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

            # Rama alarm
            model_alarm, _, _ = _train_single_model(
                x_train=x_train_alarm, x_test=x_test_alarm,
                y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                cw_train=cw_train, model_block=alarm_block,
                cfg=cfg, label_name=label_name, suffix="_ALARM"
            )

            # Rama context
            model_context, _, _ = _train_single_model(
                x_train=x_train_ctx, x_test=x_test_ctx,
                y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                cw_train=cw_train, model_block=context_block,
                cfg=cfg, label_name=label_name, suffix="_CTX"
            )

            # Optimización
            alpha_cfg = ens_cfg.get("alpha", {})
            alphas = np.linspace(alpha_cfg.get("start", 0.0), alpha_cfg.get("stop", 1.0), alpha_cfg.get("steps", 21)) \
                if alpha_cfg.get("optimize", False) else [float(alpha_cfg.get("value", 0.5))]

            thresh_cfg = ens_cfg.get("threshold", {})
            thresholds = np.linspace(thresh_cfg.get("start", 0.1), thresh_cfg.get("stop", 0.9), thresh_cfg.get("steps", 81)) \
                if thresh_cfg.get("optimize", False) else [float(thresh_cfg.get("value", 0.5))]

            n_alarm_features = x_test_alarm.shape[1]
            alarm_slice = slice(0, n_alarm_features)
            context_slice = slice(n_alarm_features, None)

            optimizer = AlarmContextOptimizer(model_alarm, model_context)
            final_ensemble, best_beneficio, meta = optimizer.optimize(
                X_test_full=np.hstack([x_test_alarm, x_test_ctx]),
                y_test=y_test_lab,
                alarm_cols=alarm_slice,
                context_cols=context_slice,
                alphas=alphas,
                thresholds=thresholds,
                criteria=ens_cfg.get("selection_criteria", "max_beneficio"),
                costeN=costeN,
                costeP=costeP
            )

            # Evaluación final
            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = final_ensemble.predict(X_full_test, alarm_cols=alarm_slice, context_cols=context_slice)
            cm = confusion_matrix(y_test_lab, y_pred_final).ravel()
            tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]) if cm.size == 1 else (0, 0, 0, 0))

            final_beneficio = _beneficio_metric(y_test_lab, y_pred_final, costeN, costeP)

            logger.info(f"ENSEMBLE FINAL - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
            logger.info(f"Mejor α = {meta['alpha']:.3f} | Mejor threshold = {meta['threshold']:.3f}")

            # Guardado completo del ensemble
            save_path = model_save_root / f"{label_name}_ENSEMBLE_FINAL.joblib"
            joblib.dump({
                "model": final_ensemble,
                "model_alarm": model_alarm,
                "model_context": model_context,
                "metadata": {
                    **meta,
                    "label": label_name,
                    "costeN": int(costeN),
                    "costeP": int(costeP),
                    "confusion_matrix": [int(tn), int(fp), int(fn), int(tp)],
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
                "config_snapshot": cfg
            }, save_path)
            logger.info(f"Ensemble guardado → {save_path.name}")

        return

    # ==================================================================
    # MODO GLOBAL: un solo coded_data
    # ==================================================================
    else:
        x_train_list, x_test_list, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_data
        fold = 0
        x_train = np.asarray(x_train_list[fold], dtype=np.float32)
        x_test = np.asarray(x_test_list[fold], dtype=np.float32)
        y_train = y_train_list[fold]
        y_test = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        logger.info(f"MODO GLOBAL → Entrenando {sum(1 for m in cfg['training']['models'] if m.get('enabled', False))} modelos independientes")

        for label_name in labels_cfg:
            logger.info("="*90)
            logger.info(f"ETIQUETA: {label_name.upper()}")
            logger.info("="*90)

            y_train_lab = y_train[:, labels_cfg.index(label_name)]
            y_test_lab = y_test[:, labels_cfg.index(label_name)]

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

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