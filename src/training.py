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
- Guardado exhaustivo de metadata: incluye matriz de confusión, métricas clásicas y valores absolutos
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
# FUNCIÓN REUTILIZABLE: entrena el mejor modelo con tu lógica clásica completa
# =============================================================================
def _train_best_model_for_label(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train_lab: np.ndarray,
    y_test_lab: np.ndarray,
    cw_train: np.ndarray,
    cfg: dict,
    label_name: str,
    suffix: str = "",
    override_models: list = None
) -> Tuple[Any, float, dict]:
    """
    Entrena y selecciona el mejor modelo para una etiqueta específica, respetando
    tu lógica clásica completa: grid search, n_simus repeticiones, estrategias "conf"/"ind",
    inyección de costes bayesianos y manejo correcto de sample_weight.

    Parámetros
    ----------
    x_train : np.ndarray
        Matriz de features de entrenamiento.
    x_test : np.ndarray
        Matriz de features de test.
    y_train_lab : np.ndarray
        Vector binario de etiquetas de entrenamiento para la etiqueta actual.
    y_test_lab : np.ndarray
        Vector binario de etiquetas de test para la etiqueta actual.
    cw_train : np.ndarray
        Vector de pesos por muestra (sample_weight) para entrenamiento.
    cfg : dict
        Configuración completa del experimento (config.yaml).
    label_name : str
        Nombre de la etiqueta (ej: "escalada", "reportado").
    suffix : str, optional
        Sufijo para logging (ej: "_ALARM", "_CTX"), por defecto "".
    override_models : list, optional
        Lista forzada de bloques de modelos. Se usa en modo ensemble para asignar
        modelos diferentes a cada rama (alarm vs context). Si es None, se usa la
        selección automática según feature_mode.

    Returns
    -------
    Tuple[Any, float, dict]
        - best_model: modelo entrenado y seleccionado
        - best_beneficio: mejor valor de beneficio normalizado (métrica de negocio)
        - metadata: diccionario completo con métricas, configuración y resultados
    """
    costs_cfg = cfg["training"]["cost"]
    costeN = costs_cfg.get(label_name, {"neg": 1})["neg"]
    costeP = costs_cfg.get(label_name, {"pos": 3})["pos"]
    n_simus = cfg["training"]["n_simus"]
    strategy = cfg["training"]["model_selection"]

    best_model_name = None
    best_conf_model = None
    best_conf_metric = -np.inf
    best_conf_params = None
    metrics_per_conf = []

    # Selección de modelos a evaluar
    if override_models is not None:
        models_cfg = override_models
    elif cfg["training"].get("feature_mode") == "ensemble":
        models_cfg = cfg["training"]["ensemble"].get("models", cfg["training"]["models"])
    else:
        models_cfg = cfg["training"]["models"]
       
    for model_block in models_cfg:
        if not model_block.get("enabled", False):
            continue
       
        model_name = model_block["name"]
        logger.info(f"\nEntrenando {model_name} para {label_name} {suffix}")

        module_path, class_name = model_block["class"].rsplit(".", 1)
        model_class = getattr(importlib.import_module(module_path), class_name)
        fixed_params = model_block.get("params", {})
        grid = model_block.get("grid", {})
        combinations = list(product(*[grid[k] for k in grid])) if grid else [()]
        param_names = list(grid.keys()) if grid else []

        for idx_conf, params_tuple in enumerate(combinations):
            param_dict = dict(zip(param_names, params_tuple)) if param_names else {}
            
            # XGB: scale_pos_weight = "auto"
            if model_name == "XGBClassifier" and "scale_pos_weight" in param_dict:
                if param_dict["scale_pos_weight"] == "auto":
                    ir_train = np.sum(y_train_lab == 0) / np.sum(y_train_lab == 1)
                    param_dict["scale_pos_weight"] = ir_train

            current_params = {**fixed_params, **param_dict}

            # Inyección automática de costes bayesianos para tu modelo
            if model_name == "MLPBayesBinW":
                current_params["class_cost"] = [costeN, costeP]

            logger.info(f" Config {idx_conf+1}/{len(combinations)} → {param_dict or 'default'}")

            sim_metrics = []
            for sim in range(n_simus):
                model = model_class(**current_params)

                # Solo MLPClassifier (scikit-learn) NO acepta sample_weight
                if model_name == "MLPClassifier":
                    model.fit(x_train, y_train_lab)
                else:
                    model.fit(x_train, y_train_lab, sample_weight=cw_train)

                y_pred = model.predict(x_test)
                metric = _beneficio_metric(y_test_lab, y_pred, costeN, costeP)
                sim_metrics.append(metric)

                if strategy == "ind" and metric > best_conf_metric:
                    best_conf_metric = metric
                    best_conf_model = model
                    best_model_name = model_name
                    best_conf_params = current_params.copy()

            avg_metric = np.mean(sim_metrics)
            logger.info(f" Beneficio medio = {avg_metric:.5f}")

            if strategy == "conf" and avg_metric > best_conf_metric:
                best_conf_metric = avg_metric
                best_conf_params = current_params.copy()
                best_conf_model = model_class(**best_conf_params)
                best_model_name = model_name

                # Reentrenamiento final del mejor modelo
                if model_name == "MLPClassifier":
                    best_conf_model.fit(x_train, y_train_lab)
                else:
                    best_conf_model.fit(x_train, y_train_lab, sample_weight=cw_train)

                metrics_per_conf = sim_metrics

    # ==============================================================
    # Evaluación final y metadata
    # ==============================================================
    y_pred_best = best_conf_model.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(y_test_lab, y_pred_best).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    beneficio_mean = best_conf_metric
    beneficio_std = float(np.std(metrics_per_conf)) if metrics_per_conf else 0.0
    print_results(tn, fp, fn, tp, beneficio_mean, beneficio_std)

    metadata = {
        "session": cfg["paths"]["subversion"],
        "label": label_name,
        "model": best_model_name,
        "strategy": strategy,
        "config": best_conf_params,
        "n_simus": n_simus,
        "fecha_guardado": datetime.now().isoformat(),
        "beneficio_medio": float(beneficio_mean),
        "beneficio_std": beneficio_std,
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "fp_abs": int(fp),
        "fn_abs": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "suffix": suffix
    }

    return best_conf_model, beneficio_mean, metadata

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
    # ==================================================================
    # Caso especial: dos coded_data → alarm + context
    # ==================================================================
    if isinstance(coded_data, tuple) and len(coded_data) == 2:
        coded_alarm, coded_context = coded_data
        mode = cfg["training"].get("feature_mode", "global")

        # Datos del modelo alarm (tiene Y y pesos)
        x_train_list_a, x_test_list_a, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_alarm
        x_train_list_c, x_test_list_c = coded_context[0], coded_context[1]

        fold = 0
        x_train_alarm = np.asarray(x_train_list_a[fold], dtype=np.float32)
        x_test_alarm  = np.asarray(x_test_list_a[fold], dtype=np.float32)
        x_train_ctx   = np.asarray(x_train_list_c[fold], dtype=np.float32)
        x_test_ctx    = np.asarray(x_test_list_c[fold], dtype=np.float32)

        y_train = y_train_list[fold]
        y_test  = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        label_name = "escalada"

        if mode == "global":
            logger.info("MODO GLOBAL → concatenando alarm_features + context_features")
            x_train = np.hstack([x_train_alarm, x_train_ctx])
            x_test  = np.hstack([x_test_alarm,  x_test_ctx])
            # ← Continúa con el flujo clásico (tu código actual)

        else:  # mode == "ensemble"
            logger.info("="*90)
            logger.info("MODO ENSEMBLE → dos modelos independientes + combinación ponderada")
            logger.info("="*90)
        
            ens_cfg = cfg["training"]["ensemble"]
        
            # ------------------------------------------------------------------
            # 1. Modelos diferentes por rama (tu gran mejora)
            # ------------------------------------------------------------------
            alarm_model_name = ens_cfg["alarm_model_name"]
            context_model_name = ens_cfg["context_model_name"]
        
            def get_model_block(model_name: str):
                for block in cfg["training"]["models"]:
                    if block.get("enabled", False) and block["name"] == model_name:
                        return block
                raise ValueError(f"Modelo '{model_name}' no encontrado o deshabilitado en 'training.models'")
        
            alarm_block = get_model_block(alarm_model_name)
            context_block = get_model_block(context_model_name)
        
            # ------------------------------------------------------------------
            # 2. Entrenamiento de cada rama con su modelo específico
            # ------------------------------------------------------------------
            model_alarm, _, _ = _train_best_model_for_label(
                x_train=x_train_alarm,
                x_test=x_test_alarm,
                y_train_lab=y_train[:, 0],
                y_test_lab=y_test[:, 0],
                cw_train=cw_train,
                cfg=cfg,
                label_name=label_name,
                suffix="_ALARM",
                override_models=[alarm_block]  # ← fuerza solo este modelo
            )
        
            model_context, _, _ = _train_best_model_for_label(
                x_train=x_train_ctx,
                x_test=x_test_ctx,
                y_train_lab=y_train[:, 0],
                y_test_lab=y_test[:, 0],
                cw_train=cw_train,
                cfg=cfg,
                label_name=label_name,
                suffix="_CTX",
                override_models=[context_block]
            )
        
            # ------------------------------------------------------------------
            # 3. Optimización de alpha y threshold
            # ------------------------------------------------------------------
            alpha_cfg = ens_cfg.get("alpha", {})
            if alpha_cfg.get("optimize", False):
                alphas = np.linspace(alpha_cfg.get("start", 0.0), alpha_cfg.get("stop", 1.0), alpha_cfg.get("steps", 21))
            else:
                alphas = [float(alpha_cfg.get("value", 0.5))]
        
            thresh_cfg = ens_cfg.get("threshold", {})
            if thresh_cfg.get("optimize", False):
                thresholds = np.linspace(thresh_cfg.get("start", 0.1), thresh_cfg.get("stop", 0.9), thresh_cfg.get("steps", 81))
            else:
                thresholds = [float(thresh_cfg.get("value", 0.5))]
        
            # ------------------------------------------------------------------
            # 4. Optimización del ensemble
            # ------------------------------------------------------------------
            costs_cfg = cfg["training"]["cost"]
            costeN = costs_cfg.get(label_name, {"neg": 1})["neg"]
            costeP = costs_cfg.get(label_name, {"pos": 3})["pos"]
        
            # Definición correcta de las columnas
            n_alarm_features = x_test_alarm.shape[1]
            alarm_slice = slice(0, n_alarm_features)
            context_slice = slice(n_alarm_features, None)
        
            optimizer = AlarmContextOptimizer(model_alarm, model_context)
            final_ensemble, best_beneficio, meta = optimizer.optimize(
                X_test_full=np.hstack([x_test_alarm, x_test_ctx]),
                y_test=y_test[:, 0],
                alarm_cols=alarm_slice,
                context_cols=context_slice,
                alphas=alphas,
                thresholds=thresholds,
                criteria=ens_cfg.get("selection_criteria", "max_beneficio")
            )
        
            # ------------------------------------------------------------------
            # 5. Evaluación final y logging
            # ------------------------------------------------------------------
            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = final_ensemble.predict(X_full_test, alarm_cols=alarm_slice, context_cols=context_slice)
        
            tn, fp, fn, tp = confusion_matrix(y_test[:, 0], y_pred_final).ravel()
            final_beneficio = _beneficio_metric(y_test[:, 0], y_pred_final, costeN, costeP)
        
            logger.info("ENSEMBLE FINAL")
            print_results(tn, fp, fn, tp, final_beneficio)
            logger.info(f"Mejor α = {meta['alpha']:.3f} | Mejor threshold = {meta['threshold']:.3f}")
            # ------------------------------------------------------------------
            # 6. Guardado del ensemble final
            # ------------------------------------------------------------------
            save_path = f"{cfg['paths']['model_root']}/model_{cfg['paths']['subversion']}_{label_name}_ENSEMBLE_FINAL.joblib"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            joblib.dump({
                "model": final_ensemble,
                "model_alarm": model_alarm,
                "model_context": model_context,
                "metadata": meta,
                "config_snapshot": cfg  # opcional, útil para reproducibilidad
            }, save_path)
            logger.info(f"Ensemble final guardado → {Path(save_path).name}")
        
            return  # o return final_ensemble, best_beneficio

    # ==================================================================
    # Caso clásico: un solo coded_data → tu código original sin cambios
    # ==================================================================
    else:
        (
            x_train_list, x_test_list, y_train_list, y_test_list,
            idx_test_list, coding_labels, nlp_feats,
            df_train_list, df_test_list, binary_type,
            normalization, text_enc
        ) = coded_data
        fold = 0
        x_train = np.asarray(x_train_list[fold], dtype=np.float32)
        x_test = np.asarray(x_test_list[fold], dtype=np.float32)
        logger.info(f"Datos convertidos → x_train: {x_train.shape}, x_test: {x_test.shape}")
        y_train = y_train_list[fold]
        y_test = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()
        input_size = x_train.shape[1]
        labels_cfg = cfg["data"]["labels"]
        costs_cfg = cfg["training"]["cost"]
        n_simus = cfg["training"]["n_simus"]
        strategy = cfg["training"]["model_selection"]

        # Construcción del directorio de salida
        dataset_name = os.path.basename(cfg["paths"]["data_raw"])
        month_str = dataset_name.split("_")[-1].split(".")[0][:3]
        if cfg["preprocessing"]["contextual"]["enabled"]:
            window = cfg["preprocessing"]["contextual"]["window"]
            window_td = pd.Timedelta(window)
            total_minutes = int(window_td.total_seconds() / 60)
            if total_minutes >= 60:
                window_hours = total_minutes // 60
                context_tag = f"{window_hours}h"
            else:
                context_tag = f"{total_minutes}min"
        else:
            context_tag = "no_context"
        output_dir = os.path.join(cfg["paths"]["model_root"], f"{month_str}_{context_tag}")
        os.makedirs(output_dir, exist_ok=True)
        model_save_root = os.path.join(output_dir, f"model_{cfg['paths']['subversion']}")
        logger.info(f"Modelos se guardarán en: {output_dir}/")
        logger.info(f"Estrategia de selección: {strategy.upper()} ({n_simus} realizaciones)")

        best_metric_overall = -np.inf
        best_model_overall = None
        best_label_overall = None
        best_model_name_overall = None

        for idx_label, label_name in enumerate(labels_cfg):
            logger.info("=" * 90)
            logger.info(f"ETIQUETA: {label_name.upper()}")
            logger.info("=" * 90)
            costeN = costs_cfg.get(label_name, {"neg": 1})["neg"]
            costeP = costs_cfg.get(label_name, {"pos": 3})["pos"]
            y_train_lab = y_train[:, idx_label]
            y_test_lab = y_test[:, idx_label]
            neg, pos = np.bincount(y_train_lab.astype(int))
            ir_train = neg / pos if pos > 0 else np.inf
            logger.info(f"Train → Negativas: {neg:,} | Positivas: {pos:,} (IR ≈ {ir_train:.1f})")

            # Usamos la función reutilizable para entrenar el mejor modelo
            best_model, beneficio, metadata = _train_best_model_for_label(
                x_train, x_test, y_train_lab, y_test_lab, cw_train, cfg, label_name
            )

            # Guardado
            if strategy == "conf":
                filename = f"{model_save_root}_{label_name}_{metadata['model']}.joblib"
                joblib.dump({"model": best_model, "metadata": metadata}, filename)
                logger.info(
                    f"Guardado → {os.path.basename(filename)} | "
                    f"Beneficio = {beneficio:.5f} ± {metadata['beneficio_std']:.5f} | "
                    f"FN = {metadata['fn_abs']} | FP = {metadata['fp_abs']} | Recall = {metadata['recall']:.1%}"
                )

        # ==================================================================
        # Guardado del mejor modelo global (estrategia "ind")
        # ==================================================================
        if strategy == "ind" and best_model_overall is not None:
            logger.info(f"Guardando modelo PICO GLOBAL para {best_label_overall} ({best_model_name_overall})")
            best_model_overall.fit(x_train, y_train[:, labels_cfg.index(best_label_overall)], sample_weight=cw_train)
            y_pred_global = best_model_overall.predict(x_test)
            tn, fp, fn, tp = confusion_matrix(y_test[:, labels_cfg.index(best_label_overall)], y_pred_global).ravel()
            metadata_global = {
                "session": cfg["paths"]["subversion"],
                "label": best_label_overall,
                "model": best_model_name_overall,
                "strategy": "ind",
                "beneficio_pico": float(best_metric_overall),
                "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
                "fp_abs": int(fp),
                "fn_abs": int(fn),
                "fecha_guardado": datetime.now().isoformat(),
            }
            filename = f"{model_save_root}_BEST_OVERALL.joblib"
            joblib.dump({"model": best_model_overall, "metadata": metadata_global}, filename)
            logger.info(f"Guardado modelo PICO → {os.path.basename(filename)} | Beneficio = {best_metric_overall:.5f}")

        logger.info("Entrenamiento completado con éxito")