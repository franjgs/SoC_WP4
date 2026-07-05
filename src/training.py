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
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix
    
import importlib
from pathlib import Path
from src.utils import _beneficio_metric, print_results, summarize_params_for_logging
from src.ensembles import AlarmContextOptimizer, AlarmContextEnsemble
from src.resources import resolve_resource_config

from libraries.functions import resolve_model_configurations


logger = logging.getLogger(__name__)

NUMPY_DTYPE = np.float32

# =============================================================================
# Model family helpers
# =============================================================================
def _model_family(model_name):
    """
    Return the canonical model family name from a configured model name.

    This allows variants such as:
    - XGBClassifier_orig
    - XGBClassifier_cost
    - LSEnsemble_Cal
    - LSEnsemble_raw

    to be handled as members of the same base family.

    Parameters
    ----------
    model_name : str
        Model name from the YAML configuration.

    Returns
    -------
    str
        Canonical model family name.
    """
    known_families = [
        "LSEnsemble",
        "XGBClassifier",
        "LGBMClassifier",
        "RandomForestClassifier",
        "MLPBayesBinW",
        "MLPClassifier",
        "LogisticRegression",
        "SGDClassifier",
        "SVC",
        "LinearSVC",
    ]

    model_name = str(model_name)

    for family in known_families:
        if model_name.startswith(family):
            return family

    # Fallback: keep the first token before "_" as a generic family.
    return model_name.split("_")[0]


def _is_model_family(model_name, family_name):
    """
    Check whether a configured model name belongs to a canonical family.

    Parameters
    ----------
    model_name : str
        Model name from the YAML configuration.
    family_name : str
        Canonical family name to test.

    Returns
    -------
    bool
        True if model_name belongs to family_name.
    """
    return _model_family(model_name) == family_name


def _get_runtime_resource_config(cfg):
    """
    Return normalized resource configuration from cfg, resolving it if needed.
    """
    if "runtime_resources" not in cfg:
        cfg["runtime_resources"] = resolve_resource_config(cfg)
    return cfg["runtime_resources"]


def _default_n_jobs_for_model(model_name, resources):
    """
    Return the global n_jobs default for a model family.
    """
    if _is_model_family(model_name, "RandomForestClassifier"):
        return resources.get("tree_n_jobs")
    if _is_model_family(model_name, "LGBMClassifier"):
        return resources.get("tree_n_jobs")
    if _is_model_family(model_name, "XGBClassifier"):
        return resources.get("tree_n_jobs")
    if _is_model_family(model_name, "LogisticRegression"):
        return resources.get("sklearn_n_jobs")
    return None


def _constructor_accepts_parameter(model_class, parameter_name):
    """
    Return True if a class constructor accepts a parameter.

    This helper avoids injecting resource parameters such as n_jobs into
    custom estimators that do not support them.
    """
    import inspect

    try:
        signature = inspect.signature(model_class.__init__)
    except (TypeError, ValueError):
        return False

    if parameter_name in signature.parameters:
        return True

    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True

    return False


def _inject_default_n_jobs(params, model_name, model_class, resources, log=None):
    """
    Inject global n_jobs defaults without overriding explicit model settings.
    """
    log = log or logger
    updated = dict(params)
    default_n_jobs = _default_n_jobs_for_model(model_name, resources)

    if default_n_jobs is not None and "n_jobs" not in updated:
        if _constructor_accepts_parameter(model_class, "n_jobs"):
            updated["n_jobs"] = int(default_n_jobs)
        else:
            log.info(
                "Skipping global n_jobs injection for %s because constructor does not accept n_jobs.",
                model_name
            )

    base_configs = updated.get("base_learner_configs")
    if isinstance(base_configs, dict):
        base_configs = {
            learner_name: dict(learner_cfg)
            for learner_name, learner_cfg in base_configs.items()
        }
        booster_cfg = base_configs.get("CalibratedBooster")
        if isinstance(booster_cfg, dict):
            model_configs = booster_cfg.get("model_configs")
            if isinstance(model_configs, dict):
                model_configs = {
                    model_type: dict(model_cfg)
                    for model_type, model_cfg in model_configs.items()
                }
                for model_type, model_cfg in model_configs.items():
                    if "n_jobs" not in model_cfg:
                        if model_type in {"lgbm", "xgb", "rf"}:
                            default_nested_jobs = resources.get("tree_n_jobs")
                        elif model_type == "logreg":
                            default_nested_jobs = resources.get("sklearn_n_jobs")
                        else:
                            default_nested_jobs = None
                        if default_nested_jobs is not None:
                            model_cfg["n_jobs"] = int(default_nested_jobs)
                booster_cfg["model_configs"] = model_configs
            base_configs["CalibratedBooster"] = booster_cfg
        updated["base_learner_configs"] = base_configs

    return updated


def _inject_default_device(params, model_name, resources):
    """
    Inject global device defaults for models that accept device.
    """
    updated = dict(params)
    if _is_model_family(model_name, "LSEnsemble") and "device" not in updated:
        updated["device"] = resources.get("device", "cpu")
    return updated

# =============================================================================
# Build cost-sensitive sample weights
# =============================================================================
def _build_cost_sensitive_sample_weight(
    base_weight,
    y,
    costeN=1.0,
    costeP=1.0,
    normalize=False,
    clip_quantiles=None,
    include_ir=False,
    ir_value=None
):
    """
    Build cost-sensitive per-sample weights.

    Parameters
    ----------
    base_weight : array-like or None
        Base per-sample weights. If provided, they are incorporated by default.
        If None or invalid, a unit-weight vector is used.
    y : array-like
        Binary labels encoded as 0/1.
    costeN : float, optional
        Cost multiplier for the negative class.
    costeP : float, optional
        Cost multiplier for the positive class.
    normalize : bool, optional
        If True, normalize the final weight vector by its mean.
    clip_quantiles : tuple or None, optional
        Optional quantile clipping range ``(q_low, q_high)``.
    include_ir : bool, optional
        If True, multiply the positive-class cost by the imbalance ratio
        ``neg / pos``.
    ir_value : float or None, optional
        Precomputed imbalance ratio. If None and ``include_ir=True``,
        it is computed from ``y``.

    Returns
    -------
    np.ndarray
        Final per-sample weight vector with dtype ``NUMPY_DTYPE``.

    Notes
    -----
    - The imbalance ratio is applied only to the positive class.
    - Invalid, non-finite, or non-positive base weights are replaced by 1.0.
    - If ``costeN == 1``, ``costeP == 1`` and ``include_ir=False``, the function
      returns the sanitized base weights unchanged.
    """
    y_arr = np.asarray(y).astype(np.int32, copy=False).ravel()

    costeN = np.asarray(costeN, dtype=NUMPY_DTYPE).item()
    costeP = np.asarray(costeP, dtype=NUMPY_DTYPE).item()

    # Use base_weight by default when it is provided.
    if base_weight is None:
        w_base = np.ones_like(y_arr, dtype=NUMPY_DTYPE)
    else:
        w_base = np.asarray(base_weight, dtype=NUMPY_DTYPE).ravel()
        if w_base.shape[0] != y_arr.shape[0]:
            w_base = np.ones_like(y_arr, dtype=NUMPY_DTYPE)

    w_base = w_base.copy()
    w_base[~np.isfinite(w_base)] = np.asarray(1.0, dtype=NUMPY_DTYPE)
    w_base[w_base <= 0] = np.asarray(1.0, dtype=NUMPY_DTYPE)

    # Fast exit when no additional weighting is requested.
    # Keep the base weights unchanged, just like the reference function.
    if costeN == 1.0 and costeP == 1.0 and not include_ir:
        return w_base.astype(NUMPY_DTYPE, copy=False)

    if include_ir:
        if ir_value is not None:
            ir = np.asarray(ir_value, dtype=NUMPY_DTYPE).item()
        else:
            pos_count = np.sum(y_arr == 1)
            if pos_count > 0:
                neg_count = np.sum(y_arr == 0)
                ir = np.asarray(neg_count / pos_count, dtype=NUMPY_DTYPE).item()
            else:
                ir = np.asarray(1.0, dtype=NUMPY_DTYPE).item()
    else:
        ir = np.asarray(1.0, dtype=NUMPY_DTYPE).item()

    class_cost = np.where(
        y_arr == 1,
        np.asarray(costeP * ir, dtype=NUMPY_DTYPE),
        np.asarray(costeN, dtype=NUMPY_DTYPE)
    ).astype(NUMPY_DTYPE, copy=False)

    w = (w_base * class_cost).astype(NUMPY_DTYPE, copy=False)

    if clip_quantiles is not None:
        q_low, q_high = clip_quantiles
        lo = np.asarray(np.quantile(w, q_low), dtype=NUMPY_DTYPE).item()
        hi = np.asarray(np.quantile(w, q_high), dtype=NUMPY_DTYPE).item()
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            w = np.clip(w, lo, hi).astype(NUMPY_DTYPE, copy=False)

    if normalize:
        mean_w = np.asarray(np.mean(w), dtype=NUMPY_DTYPE).item()
        if np.isfinite(mean_w) and mean_w > 0:
            w = (w / np.asarray(mean_w, dtype=NUMPY_DTYPE)).astype(NUMPY_DTYPE, copy=False)

    return w.astype(NUMPY_DTYPE, copy=False)

# =============================================================================
# NUEVA FUNCIÓN: entrena UN SOLO modelo y devuelve su mejor configuración
# =============================================================================
def _train_single_model(
    x_train,
    x_test,
    y_train_lab,
    y_test_lab,
    cw_train,
    model_block,
    cfg,
    label_name,
    suffix=""
):
    """
    Train one model block using already-resolved constructor-ready configurations.

    This function delegates all YAML interpretation and hyperparameter-space
    expansion to ``resolve_model_configurations``. Therefore, this routine does
    not rebuild grids nor reinterpret special configuration semantics such as
    ['auto', n] or ['full'].

    Each resolved configuration is trained multiple times, evaluated on the
    validation split, and compared according to the configured selection
    strategy. Optionally, the configuration loop can be parallelized.

    Cost-sensitive learning is supported in two complementary ways:

    1. External weighting through ``sample_weight``.
    2. Internal cost handling through model-specific parameters such as
       ``scale_pos_weight`` or ``class_cost``.

    Parameters
    ----------
    x_train : np.ndarray
        Training feature matrix.
    x_test : np.ndarray
        Validation feature matrix used for model selection.
    y_train_lab : np.ndarray
        Binary training labels encoded as 0/1.
    y_test_lab : np.ndarray
        Binary validation labels encoded as 0/1.
    cw_train : np.ndarray
        Base per-sample weights.
    model_block : dict
        Model configuration block from YAML.
    cfg : dict
        Full experiment configuration dictionary.
    label_name : str
        Target label name.
    suffix : str, optional
        Optional suffix used for logging.

    Returns
    -------
    tuple
        Tuple with:
        - best fitted model
        - best selection metric
        - metadata dictionary

    Notes
    -----
    The validation split used in this function is ``x_test`` / ``y_test_lab``.
    Final reporting on an untouched external test set should be done outside
    this routine.

    If ``training.final_refit`` is false and the search is sequential, the best
    already-trained model from the configuration search is reused. If the search
    is parallelized, final refit is forced to avoid passing large fitted models
    between processes.
    """

    logger = logging.getLogger(__name__)

    model_name = model_block["name"]
    logger.info(f"Training {model_name} for {label_name} {suffix}")

    # Dynamically import the estimator class.
    module_path, class_name = model_block["class"].rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_path), class_name)

    # ---------------------------------------------------------------------
    # General training configuration
    # ---------------------------------------------------------------------
    training_cfg = cfg["training"]
    strategy = training_cfg["model_selection"]
    n_simus = training_cfg["n_simus"]
    runtime_resources = _get_runtime_resource_config(cfg)
    resources = runtime_resources["resources"]
    execution = runtime_resources["execution"]
    execution_mode = execution["mode"]
    parallelize_configs = bool(execution["parallelize_configs"])
    parallelize_simus = bool(execution["parallelize_simus"])
    config_jobs = int(execution["config_jobs"])
    sim_jobs = int(execution["sim_jobs"])
    joblib_prefer = "threads" if execution["backend"] == "threads" else "processes"

    # Resolve all constructor-ready configurations from the YAML block.
    resolved_configurations = resolve_model_configurations(
        model_block=model_block,
        x_train=x_train,
        y_train_lab=y_train_lab,
        logger=logger
    )

    resolved_configurations = [
        _inject_default_device(
            _inject_default_n_jobs(params, model_name, model_class, resources, logger),
            model_name,
            resources
        )
        for params in resolved_configurations
    ]

    if not resolved_configurations:
        raise RuntimeError(
            f"No configurations were resolved for model '{model_name}' "
            f"and label '{label_name}{suffix}'."
        )

    uses_cuda_device = str(resources.get("device", "")).startswith("cuda")
    if parallelize_simus and sim_jobs > 1 and uses_cuda_device:
        warnings.warn(
            "Parallel simulations with a CUDA device can multiply VRAM usage. "
            "Use sim_jobs>1 only when the GPU has enough memory.",
            RuntimeWarning
        )
        logger.warning(
            "Parallel simulations with CUDA active | sim_jobs=%s | device=%s",
            sim_jobs,
            resources.get("device")
        )

    # Optional final refit. It is forced in parallel mode to avoid transporting
    # fitted estimator objects across processes.
    final_refit = bool(training_cfg.get("final_refit", True))
    if parallelize_configs and execution["force_final_refit_parallel"]:
        final_refit = True
    if parallelize_simus and execution["force_final_refit_parallel"]:
        final_refit = True

    cost_cfg = training_cfg["cost"].get(label_name, {})
    costeN = cost_cfg.get("neg", 1)
    costeP = cost_cfg.get("pos", 3)

    pos_count = np.sum(y_train_lab == 1)
    ir_train = np.sum(y_train_lab == 0) / pos_count if pos_count > 0 else 1.0

    # ---------------------------------------------------------------------
    # Decide how imbalance and Bayes costs are applied
    # ---------------------------------------------------------------------
    # Important distinction:
    # - Imbalance handling compensates class-frequency skew.
    # - Bayes cost handling changes the operating preference, for example
    #   c_FA = 2 * c_M when costeN=2 and costeP=1.
    #
    # Some estimators can handle imbalance internally, for example XGBoost
    # through scale_pos_weight. This does not necessarily mean that they also
    # handle the external Bayes cost internally.
    #
    # Backward compatibility:
    # - When costeN=costeP=1, the external Bayes cost multiplier is neutral.
    # - Existing symmetric-cost experiments remain unchanged, except for
    #   harmless metadata/logging differences.
    # ---------------------------------------------------------------------
    uses_internal_imbalance = False
    uses_internal_bayes_cost = False
    cost_param_name = None
    cost_param_value = None
    
    # Random Forest has no native scale_pos_weight-like parameter.
    # In this project, RF receives imbalance correction through sample_weight.
    include_ir_in_weights = _is_model_family(model_name, "RandomForestClassifier")
    
    first_config = dict(resolved_configurations[0])
    
    if _is_model_family(model_name, "MLPBayesBinW"):
        # This model has a native class_cost parameter.
        uses_internal_bayes_cost = True
        cost_param_name = "class_cost"
        cost_param_value = [float(costeN), float(costeP)]
    
    elif (
        _is_model_family(model_name, "LGBMClassifier")
        or _is_model_family(model_name, "XGBClassifier")
    ):
        requested_spw = first_config.get("scale_pos_weight", None)
    
        if requested_spw == "auto_cost":
            # Combined internal treatment:
            # scale_pos_weight weights positives, so higher negative cost
            # reduces the positive-class weight.
            uses_internal_imbalance = True
            uses_internal_bayes_cost = True
            cost_param_name = "scale_pos_weight"
            cost_param_value = ir_train * (costeP / max(costeN, 1e-6))
    
        elif requested_spw in ("auto", "auto_ir"):
            # Internal imbalance only. The external Bayes cost, if any,
            # must still be applied through sample_weight.
            uses_internal_imbalance = True
            uses_internal_bayes_cost = False
            cost_param_name = "scale_pos_weight"
            cost_param_value = ir_train
    
    elif _is_model_family(model_name, "LSEnsemble"):
        # LSEnsemble receives class costs explicitly.
        # Its effective Bayes behaviour also depends on QC inside the model.
        uses_internal_bayes_cost = True
        cost_param_name = "class_cost"
        cost_param_value = [float(costeN), float(costeP)]
    
    # ---------------------------------------------------------------------
    # Build training sample weights
    # ---------------------------------------------------------------------
    # External sample_weight should contain only what is not handled internally.
    #
    # Cases:
    # - RF:
    #     include_ir=True, Bayes cost external.
    # - XGB scale_pos_weight="auto":
    #     imbalance internal, Bayes cost external.
    # - XGB scale_pos_weight="auto_cost":
    #     imbalance and Bayes cost internal, external cost neutral.
    # - MLPBayesBinW / LSEnsemble:
    #     Bayes cost internal, external Bayes cost neutral.
    # ---------------------------------------------------------------------
    cw_train_cs = _build_cost_sensitive_sample_weight(
        base_weight=cw_train,
        y=y_train_lab,
        costeN=1.0 if uses_internal_bayes_cost else costeN,
        costeP=1.0 if uses_internal_bayes_cost else costeP,
        include_ir=include_ir_in_weights if not uses_internal_imbalance else False
    )

    # ---------------------------------------------------------------------
    # Helper functions for training and evaluation
    # ---------------------------------------------------------------------
    def _fit_model_once(params):
        """
        Fit one estimator instance with the provided constructor parameters.
        """
        model = model_class(**params)

        if _is_model_family(model_name, "MLPClassifier"):
            try:
                model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)
            except TypeError:
                model.fit(x_train, y_train_lab)
        else:
            model.fit(x_train, y_train_lab, sample_weight=cw_train_cs)

        return model

    def _evaluate_single_configuration(idx_conf, raw_params):
        """
        Train and evaluate one resolved configuration over n_simus repetitions.
        """
        current_params = dict(raw_params)
    
        # -------------------------------------------------------------
        # Inject resolved internal imbalance / cost parameter if needed.
        #
        # Examples:
        # - XGBoost scale_pos_weight="auto":
        #     cost_param_name = "scale_pos_weight"
        #     cost_param_value = IR
        #
        # - XGBoost scale_pos_weight="auto_cost":
        #     cost_param_name = "scale_pos_weight"
        #     cost_param_value = IR * costeP / costeN
        #
        # - LSEnsemble / MLPBayesBinW:
        #     cost_param_name = "class_cost"
        #     cost_param_value = [costeN, costeP]
        # -------------------------------------------------------------
        if cost_param_name is not None:
            current_params[cost_param_name] = cost_param_value
    
            # LightGBM should not receive both scale_pos_weight and
            # is_unbalance at the same time.
            if (
                _is_model_family(model_name, "LGBMClassifier")
                and cost_param_name == "scale_pos_weight"
            ):
                current_params.pop("is_unbalance", None)
    
        resolved_params = {
            k: v for k, v in current_params.items()
            if v is not None
        }
    
        sim_metrics = []
        sim_pD = []
        sim_pFA = []
    
        best_local_model = None
        best_local_metric = -np.inf

        def _run_single_simulation(resolved_params, keep_model=True):
            """
            Train one model, predict, and return selection/reporting metrics.
            """
            model = _fit_model_once(resolved_params)
            y_pred = model.predict(x_test)
    
            # Cost-sensitive Bayes benefit.
            metric = _beneficio_metric(y_test_lab, y_pred, costeN, costeP)
    
            # Additional metrics for paper/reporting.
            tn, fp, fn, tp = confusion_matrix(
                y_test_lab,
                y_pred,
                labels=[0, 1]
            ).ravel()
    
            current_pD = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            current_pFA = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

            return {
                "model": model if keep_model else None,
                "metric": metric,
                "pD": current_pD,
                "pFA": current_pFA,
            }

        if parallelize_simus and n_simus > 1:
            from joblib import Parallel, delayed

            sim_results = Parallel(n_jobs=sim_jobs, prefer=joblib_prefer)(
                delayed(_run_single_simulation)(resolved_params, keep_model=False)
                for _ in range(n_simus)
            )
        else:
            sim_results = [
                _run_single_simulation(resolved_params, keep_model=True)
                for _ in range(n_simus)
            ]

        for sim_result in sim_results:
            metric = sim_result["metric"]
            sim_metrics.append(metric)
            sim_pD.append(sim_result["pD"])
            sim_pFA.append(sim_result["pFA"])

            # Keep the best already-trained model for optional reuse.
            if sim_result.get("model") is not None and metric > best_local_metric:
                best_local_metric = metric
                best_local_model = sim_result["model"]
    
        avg_metric = float(np.mean(sim_metrics)) if sim_metrics else -np.inf
        std_metric = float(np.std(sim_metrics)) if sim_metrics else 0.0
        peak_metric = float(np.max(sim_metrics)) if sim_metrics else -np.inf
        candidate_metric = avg_metric if strategy == "conf" else peak_metric
    
        return {
            "idx_conf": idx_conf,
            "raw_params": raw_params,
            "resolved_params": resolved_params,
            "sim_metrics": sim_metrics,
            "avg_pD": float(np.mean(sim_pD)) if sim_pD else 0.0,
            "avg_pFA": float(np.mean(sim_pFA)) if sim_pFA else 0.0,
            "std_metric": std_metric,
            "candidate_metric": candidate_metric,
            "best_local_model": best_local_model,
        }

    # ---------------------------------------------------------------------
    # Search State and Result Processing Logic
    # ---------------------------------------------------------------------
    best_metric = -np.inf
    best_params = None
    best_sim_metrics = []
    best_model_from_search = None

    def _process_result(result):
        """
        Log one configuration result and update the best configuration.
    
        The selection metric is the configured benefit metric. For Bayes
        asymmetric-cost experiments, this corresponds to the normalized Bayes
        benefit. Balanced accuracy is logged only as an auxiliary reporting
        metric and is not used for model selection.
        """
        nonlocal best_metric
        nonlocal best_params
        nonlocal best_sim_metrics
        nonlocal best_model_from_search
    
        idx_conf = result["idx_conf"]
        resolved_params = result["resolved_params"]
        std_metric = result["std_metric"]
        candidate_metric = result["candidate_metric"]
        avg_pD = result["avg_pD"]
        avg_pFA = result["avg_pFA"]
    
        avg_balanced_acc = 0.5 * (avg_pD + (1.0 - avg_pFA))
    
        log_params = summarize_params_for_logging(resolved_params)
    
        logger.info(
            f" Config {idx_conf + 1}/{len(resolved_configurations)} "
            f"→ {log_params}"
        )
    
        prev_best_text = (
            f"{best_metric:.5f}"
            if np.isfinite(best_metric)
            else "None"
        )
    
        logger.info(
            f" Config BayesBenefit {idx_conf + 1}/{len(resolved_configurations)} | "
            f"candidate={candidate_metric:.5f} | "
            f"best_so_far={prev_best_text} | "
            f"BA={avg_balanced_acc:.4f} | "
            f"pD={avg_pD:.4f} | "
            f"pFA={avg_pFA:.4f}"
        )
    
        improvement_tol = 1e-12
    
        if candidate_metric > best_metric + improvement_tol:
            best_metric = candidate_metric
            best_params = resolved_params.copy()
            best_sim_metrics = result["sim_metrics"].copy()
            best_model_from_search = result.get("best_local_model")
    
            logger.info(
                f" >>> NEW BEST CONFIGURATION | "
                f"BayesBenefit = {best_metric:.5f} ±{std_metric:.5f} | "
                f"BA = {avg_balanced_acc:.4f} | "
                f"pD = {avg_pD:.4f} | "
                f"pFA = {avg_pFA:.4f}"
            )

    # ---------------------------------------------------------------------
    # Execution: Configurations vs Simulations vs Sequential
    # ---------------------------------------------------------------------
    if parallelize_configs and len(resolved_configurations) > 1:
        logger.info(
            f"Parallel search active | "
            f"configs={len(resolved_configurations)} | jobs={config_jobs} | "
            f"backend={execution['backend']}"
        )

        from joblib import Parallel, delayed

        results = Parallel(n_jobs=config_jobs, prefer=joblib_prefer)(
            delayed(_evaluate_single_configuration)(idx_conf, raw_params)
            for idx_conf, raw_params in enumerate(resolved_configurations)
        )

        results.sort(key=lambda item: item["idx_conf"])

        for res in results:
            _process_result(res)

    else:
        logger.info(
            f"Execution mode '{execution_mode}' active. "
            f"Evaluating {len(resolved_configurations)} configurations..."
        )

        for idx_conf, raw_params in enumerate(resolved_configurations):
            res = _evaluate_single_configuration(idx_conf, raw_params)
            _process_result(res)

    if best_params is None:
        raise RuntimeError(
            f"No valid model configuration could be trained for {model_name}."
        )

    # ---------------------------------------------------------------------
    # Final Refit and Metadata Assembly
    # ---------------------------------------------------------------------
    if final_refit:
        logger.info(
            "Final refit active. Re-training best configuration before "
            "final evaluation."
        )
        best_model = _fit_model_once(best_params)
        final_model_source = "refit"
    else:
        logger.info(
            "Final refit disabled. Reusing best model trained during search."
        )
        best_model = best_model_from_search
        final_model_source = "search"

    if best_model is None:
        logger.warning(
            "Best model from search is unavailable. Falling back to final refit."
        )
        best_model = _fit_model_once(best_params)
        final_model_source = "fallback_refit"

    y_pred = best_model.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(
        y_test_lab,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Calculate final metrics for metadata.
    pD = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    pFA = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    balanced_acc = (pD + (1.0 - pFA)) / 2.0

    metadata = {
        "label": label_name,
        "model": model_name,
        "strategy": strategy,
        "config": best_params,
        "config_log_view": summarize_params_for_logging(best_params),
        "costeN": int(costeN),
        "costeP": int(costeP),
        "benefit_avg": float(best_metric),
        "benefit_std": float(np.std(best_sim_metrics)) if best_sim_metrics else 0.0,
        "confusion_matrix": [int(tn), int(fp), int(fn), int(tp)],
        "pD": pD,
        "pFA": pFA,
        "balanced_accuracy": balanced_acc,
        "final_refit": bool(final_refit),
        "final_model_source": final_model_source,
        "timestamp": datetime.now().isoformat(),
    }

    return best_model, best_metric, metadata

# =============================================================================
# Pipeline principal (compatible con SEL/FINAL)
# =============================================================================
def run_full_pipeline(cfg: dict) -> None:
    from .data_loading import load_data
    from .preprocessing import apply_uniform_to_split_train_only, preprocess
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

    df = df.sort_values(
        by=cfg["data"]["timestamp_col"],
        kind="mergesort",
    ).reset_index(drop=True)
    split_idx = get_or_create_split(df, cfg)

    uniform_cfg = cfg.get("preprocessing", {}).get("uniform", {}) or {}
    if (
        bool(uniform_cfg.get("enabled", False))
        and uniform_cfg.get("scope", "global") == "train_only"
    ):
        df = apply_uniform_to_split_train_only(df, split_idx, cfg)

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
        Return the model block from cfg['training']['models'] by exact name or family.
    
        This supports YAML names such as:
        - XGBClassifier_orig
        - XGBClassifier_cost
        - LSEnsemble_Cal
    
        when the ensemble configuration requests:
        - XGBClassifier
        - LSEnsemble
        """
        requested_family = _model_family(model_name)
    
        # Prefer exact match when available.
        for block in cfg["training"]["models"]:
            if block.get("enabled", False) and block["name"] == model_name:
                return block
    
        # Fallback to family match.
        matches = []
    
        for block in cfg["training"]["models"]:
            if not block.get("enabled", False):
                continue
    
            if _model_family(block["name"]) == requested_family:
                matches.append(block)
    
        if len(matches) == 1:
            logger.info(
                "Modelo '%s' resuelto por familia '%s' → '%s'",
                model_name,
                requested_family,
                matches[0]["name"],
            )
            return matches[0]
    
        if len(matches) > 1:
            names = [block["name"] for block in matches]
            raise ValueError(
                f"Modelo '{model_name}' es ambiguo por familia '{requested_family}'. "
                f"Coincidencias habilitadas: {names}. Usa un nombre exacto en el YAML."
            )
    
        raise ValueError(
            f"Modelo '{model_name}' no encontrado o deshabilitado "
            f"(familia '{requested_family}')"
        )
        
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

        if _is_model_family(model_name, "MLPClassifier"):
            try:
                model.fit(X_fit, y_fit, sample_weight=sample_weight)
            except TypeError:
                model.fit(X_fit, y_fit)
        else:
            model.fit(X_fit, y_fit, sample_weight=sample_weight)

        return model
    
    def _build_ensemble_filename_tag(meta):
        """
        Build a compact filename tag for the selected fusion strategy.
    
        Parameters
        ----------
        meta : dict
            Metadata returned by the ensemble optimizer.
    
        Returns
        -------
        str
            Safe filename tag.
        """
        fusion_layer = str(meta.get("fusion_layer", "unknown")).lower()
        fusion_mode = str(meta.get("fusion_mode", fusion_layer)).lower()
    
        if fusion_layer == "fixed":
            return f"FIXED_{fusion_mode.upper()}"
    
        if fusion_layer == "logreg":
            return "META_LOGREG"
    
        if fusion_layer == "mlp":
            return "META_MLP"
    
        if fusion_layer == "em_gate":
            return "EM_GATE"
    
        return fusion_layer.upper()
    
    
    def _log_ensemble_selection(meta):
        """
        Log selected fusion metadata in a human-readable way.
    
        Parameters
        ----------
        meta : dict
            Metadata returned by the ensemble optimizer.
        """
        fusion_layer = str(meta.get("fusion_layer", "unknown"))
        fusion_mode = str(meta.get("fusion_mode", fusion_layer))
        alpha = meta.get("alpha", None)
        threshold = meta.get("threshold", None)
        lambda_mix = meta.get("lambda", None)
    
        if fusion_layer == "fixed":
            logger.info(
                f"Best Fusion = fixed/{fusion_mode} | "
                f"alpha = {alpha} | threshold = {threshold}"
            )
            return
    
        if fusion_layer in ("logreg", "mlp"):
            logger.info(
                f"Best Fusion = {fusion_layer} | "
                f"alpha = {alpha} | lambda = {lambda_mix} | threshold = {threshold}"
            )
            return
    
        if fusion_layer == "em_gate":
            logger.info(
                f"Best Fusion = em_gate | threshold = {threshold}"
            )
            return
    
        logger.info(
            f"Best Fusion = {fusion_layer} | "
            f"alpha = {alpha} | lambda = {lambda_mix} | threshold = {threshold}"
        )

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
    # Workflow: Select on VAL -> Refit on TRAIN+VAL -> Report on TEST
    # coded_data = ((alarm_sel, ctx_sel), (alarm_final, ctx_final))
    # ==================================================================
    if _is_ensemble_sel_final(coded_data):
        (coded_alarm_sel, coded_ctx_sel), (coded_alarm_final, coded_ctx_final) = coded_data
        ens_cfg = cfg["training"]["ensemble"]

        # Retrieve model architecture blocks for both specialists
        alarm_block = _get_model_block(ens_cfg["alarm_model_name"])
        context_block = _get_model_block(ens_cfg["context_model_name"])

        # SEL set: used for model selection and fusion selection
        x_train_list_a, x_val_list_a, y_train_list, y_val_list, _, _, _, df_train_list, df_val_list, _, _, _ = coded_alarm_sel
        x_train_list_c, x_val_list_c = coded_ctx_sel[0], coded_ctx_sel[1]

        # FINAL set: used for refit on TRAIN+VAL and report on TEST
        x_trf_list_a, x_test_list_a, y_trf_list, y_test_list, _, _, _, df_trf_list, df_test_list, _, _, _ = coded_alarm_final
        x_trf_list_c, x_test_list_c = coded_ctx_final[0], coded_ctx_final[1]

        fold = 0

        # Selection matrices
        x_train_alarm = np.asarray(x_train_list_a[fold], dtype=NUMPY_DTYPE)
        x_val_alarm = np.asarray(x_val_list_a[fold], dtype=NUMPY_DTYPE)
        x_train_ctx = np.asarray(x_train_list_c[fold], dtype=NUMPY_DTYPE)
        x_val_ctx = np.asarray(x_val_list_c[fold], dtype=NUMPY_DTYPE)

        y_train = y_train_list[fold]
        y_val = y_val_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()
        cw_val = df_val_list[fold]["weight"].to_numpy()

        # Final refit matrices
        x_trf_alarm = np.asarray(x_trf_list_a[fold], dtype=NUMPY_DTYPE)
        x_trf_ctx = np.asarray(x_trf_list_c[fold], dtype=NUMPY_DTYPE)
        y_trf = y_trf_list[fold]
        cw_trf = df_trf_list[fold]["weight"].to_numpy()

        # Real held-out test
        x_test_alarm = np.asarray(x_test_list_a[fold], dtype=NUMPY_DTYPE)
        x_test_ctx = np.asarray(x_test_list_c[fold], dtype=NUMPY_DTYPE)
        y_test = y_test_list[fold]

        logger.info("=" * 90)
        logger.info("ENSEMBLE + VALIDATION MODE → Select on VAL, Refit on TRAIN+VAL, Report on TEST")
        logger.info("=" * 90)

        # Fusion search grids
        alpha_cfg = ens_cfg.get("alpha", {})
        alphas = (
            np.linspace(
                alpha_cfg.get("start", 0.0),
                alpha_cfg.get("stop", 1.0),
                alpha_cfg.get("steps", 21)
            )
            if alpha_cfg.get("optimize", False)
            else np.array([float(alpha_cfg.get("value", 0.5))], dtype=NUMPY_DTYPE)
        )

        thresh_cfg = ens_cfg.get("threshold", {})
        thresholds = (
            np.linspace(
                thresh_cfg.get("start", 0.1),
                thresh_cfg.get("stop", 0.9),
                thresh_cfg.get("steps", 81)
            )
            if thresh_cfg.get("optimize", False)
            else np.array([float(thresh_cfg.get("value", 0.5))], dtype=NUMPY_DTYPE)
        )

        lambdas_cfg = ens_cfg.get("lambdas", None)
        if lambdas_cfg is None:
            lambdas = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0], dtype=NUMPY_DTYPE)
        else:
            lambdas = np.asarray(lambdas_cfg, dtype=NUMPY_DTYPE)

        fusion_layer = str(ens_cfg.get("fusion_layer", "fixed")).lower()
        fixed_fusion_modes = ens_cfg.get(
            "fixed_fusion_modes",
            ["linear", "min", "product", "geometric", "alarm_only_gate"]
        )

        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("=" * 90)
            logger.info(f"ENSEMBLE (VAL→TEST) FOR LABEL: {label_name.upper()}")
            logger.info("=" * 90)

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

            y_train_lab = y_train[:, label_idx]
            y_val_lab = y_val[:, label_idx]
            y_trf_lab = y_trf[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            # ----------------------------------------------------------
            # 1) Select best alarm specialist on VAL
            # ----------------------------------------------------------
            model_alarm_sel, _, meta_alarm_sel = _train_single_model(
                x_train=x_train_alarm,
                x_test=x_val_alarm,
                y_train_lab=y_train_lab,
                y_test_lab=y_val_lab,
                cw_train=cw_train,
                model_block=alarm_block,
                cfg=cfg,
                label_name=label_name,
                suffix="_ALARM_SEL"
            )

            y_pred_alarm_val = model_alarm_sel.predict(x_val_alarm)
            cm_a = confusion_matrix(y_val_lab, y_pred_alarm_val, labels=[0, 1]).ravel()
            if cm_a.size == 4:
                tn_a, fp_a, fn_a, tp_a = cm_a
            elif cm_a.size == 1:
                tn_a, fp_a, fn_a, tp_a = cm_a[0], 0, 0, 0
            else:
                tn_a, fp_a, fn_a, tp_a = 0, 0, 0, 0

            beneficio_alarm_val = _beneficio_metric(y_val_lab, y_pred_alarm_val, costeN, costeP)

            logger.info(f"ALARM MODEL (VAL SELECTION) - {label_name.upper()}")
            print_results(tn_a, fp_a, fn_a, tp_a, beneficio_alarm_val)

            # ----------------------------------------------------------
            # 2) Select best context specialist on VAL
            # ----------------------------------------------------------
            model_ctx_sel, _, meta_ctx_sel = _train_single_model(
                x_train=x_train_ctx,
                x_test=x_val_ctx,
                y_train_lab=y_train_lab,
                y_test_lab=y_val_lab,
                cw_train=cw_train,
                model_block=context_block,
                cfg=cfg,
                label_name=label_name,
                suffix="_CTX_SEL"
            )

            y_pred_ctx_val = model_ctx_sel.predict(x_val_ctx)
            cm_c = confusion_matrix(y_val_lab, y_pred_ctx_val, labels=[0, 1]).ravel()
            if cm_c.size == 4:
                tn_c, fp_c, fn_c, tp_c = cm_c
            elif cm_c.size == 1:
                tn_c, fp_c, fn_c, tp_c = cm_c[0], 0, 0, 0
            else:
                tn_c, fp_c, fn_c, tp_c = 0, 0, 0, 0

            beneficio_ctx_val = _beneficio_metric(y_val_lab, y_pred_ctx_val, costeN, costeP)

            logger.info(f"CONTEXT MODEL (VAL SELECTION) - {label_name.upper()}")
            print_results(tn_c, fp_c, fn_c, tp_c, beneficio_ctx_val)

            # ----------------------------------------------------------
            # 3) Optimize fusion on VAL
            # ----------------------------------------------------------
            n_alarm_features_sel = x_val_alarm.shape[1]
            alarm_slice_sel = slice(0, n_alarm_features_sel)
            context_slice_sel = slice(n_alarm_features_sel, None)

            optimizer_sel = AlarmContextOptimizer(model_alarm_sel, model_ctx_sel)

            optimize_kwargs = {
                "X_test_full": np.hstack([x_val_alarm, x_val_ctx]),
                "y_test": y_val_lab,
                "alarm_cols": alarm_slice_sel,
                "context_cols": context_slice_sel,
                "alphas": alphas,
                "lambdas": lambdas,
                "thresholds": thresholds,
                "criteria": ens_cfg.get("selection_criteria", "max_beneficio"),
                "costeN": costeN,
                "costeP": costeP,
                "fusion_layer": fusion_layer,
                "base_weight": cw_val,
                "logreg_C": float(ens_cfg.get("logreg_C", 10.0)),
                "logreg_max_iter": int(ens_cfg.get("logreg_max_iter", 5000)),
                "logreg_solver": str(ens_cfg.get("logreg_solver", "lbfgs")),
                "mlp_hidden": tuple(ens_cfg.get("mlp_hidden", [4])),
                "mlp_alpha": float(ens_cfg.get("mlp_alpha", 1e-3)),
                "mlp_max_iter": int(ens_cfg.get("mlp_max_iter", 500)),
            }

            if fusion_layer == "fixed":
                optimize_kwargs["fixed_modes"] = fixed_fusion_modes

            _, best_benef_val, meta_fusion_val = optimizer_sel.optimize(**optimize_kwargs)

            _log_ensemble_selection(meta_fusion_val)

            # ----------------------------------------------------------
            # 4) Refit best alarm/context models on TRAIN+VAL
            # ----------------------------------------------------------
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
                alarm_block,
                best_params_alarm,
                X_fit=x_trf_alarm,
                y_fit=y_trf_lab,
                sample_weight=cw_trf_cs
            )

            model_ctx_final = _refit_best_model(
                context_block,
                best_params_ctx,
                X_fit=x_trf_ctx,
                y_fit=y_trf_lab,
                sample_weight=cw_trf_cs
            )

            # ----------------------------------------------------------
            # 5) Build final ensemble
            #
            # Methodological rule:
            # - fixed fusion is safely transferable from VAL to TEST after
            #   refitting specialists on TRAIN+VAL
            # - meta/logreg/mlp/em_gate are NOT transferred across spaces here
            #   to avoid unstable reuse of a fusion model fitted in a different
            #   representation space
            # ----------------------------------------------------------
            if str(meta_fusion_val.get("fusion_layer", "fixed")).lower() != "fixed":
                raise ValueError(
                    "In validation mode, only fusion_layer='fixed' is supported safely. "
                    "Meta fusion selected on VAL should not be transferred directly after specialist refit."
                )

            fusion_mode_star = str(meta_fusion_val.get("fusion_mode", "linear"))
            alpha_star = float(meta_fusion_val.get("alpha", 0.5))
            th_star = float(meta_fusion_val.get("threshold", 0.5))

            ensemble_final = AlarmContextEnsemble(
                model_alarm=model_alarm_final,
                model_context=model_ctx_final,
                weight_alarm=alpha_star,
                threshold=th_star,
                fusion_mode=fusion_mode_star,
            )

            meta_fusion_final = dict(meta_fusion_val)

            # ----------------------------------------------------------
            # 6) Final evaluation on TEST
            # ----------------------------------------------------------
            n_alarm_features_final = x_test_alarm.shape[1]
            alarm_slice_final = slice(0, n_alarm_features_final)
            context_slice_final = slice(n_alarm_features_final, None)

            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = ensemble_final.predict(
                X_full_test,
                alarm_cols=alarm_slice_final,
                context_cols=context_slice_final
            )

            cm = confusion_matrix(y_test_lab, y_pred_final, labels=[0, 1]).ravel()
            if cm.size == 4:
                tn, fp, fn, tp = cm
            elif cm.size == 1:
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, 0

            p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            p_d = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            bal_acc = (p_d + (1.0 - p_fa)) / 2.0
            final_beneficio = _beneficio_metric(y_test_lab, y_pred_final, costeN, costeP)

            logger.info(f"FINAL ENSEMBLE (TEST SET) - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
            logger.info(f"Ensemble Test Metrics → BalAcc: {bal_acc:.4f} | pFA: {p_fa:.4f} | pD: {p_d:.4f}")

            # ----------------------------------------------------------
            # 7) Persistence
            # ----------------------------------------------------------
            fusion_tag = _build_ensemble_filename_tag(meta_fusion_final)
            save_path = model_save_root / f"{label_name}_ENSEMBLE_FINAL_{fusion_tag}.joblib"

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
                    "bal_acc_test": float(bal_acc),
                    "pfa_test": float(p_fa),
                    "pd_test": float(p_d),
                    "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                },
                "config_snapshot": cfg
            }, save_path)

            logger.info(f"Ensemble successfully saved → {save_path.name}")

        return

    # ==================================================================
    # CASE B: ENSEMBLE WITHOUT VALIDATION (legacy)
    # coded_data = (coded_alarm, coded_context)
    # ==================================================================
    if _is_ensemble_pair(coded_data):
        coded_alarm, coded_context = coded_data
        ens_cfg = cfg["training"]["ensemble"]

        # Retrieve model architecture blocks for both specialists
        alarm_block = _get_model_block(ens_cfg["alarm_model_name"])
        context_block = _get_model_block(ens_cfg["context_model_name"])

        # Unpack preprocessed data lists
        x_train_list_a, x_test_list_a, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_alarm
        x_train_list_c, x_test_list_c = coded_context[0], coded_context[1]

        fold = 0

        # Cast arrays using the global NUMPY_DTYPE
        x_train_alarm = np.asarray(x_train_list_a[fold], dtype=NUMPY_DTYPE)
        x_test_alarm = np.asarray(x_test_list_a[fold], dtype=NUMPY_DTYPE)
        x_train_ctx = np.asarray(x_train_list_c[fold], dtype=NUMPY_DTYPE)
        x_test_ctx = np.asarray(x_test_list_c[fold], dtype=NUMPY_DTYPE)

        y_train = y_train_list[fold]
        y_test = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()

        # Fusion search grids
        alpha_cfg = ens_cfg.get("alpha", {})
        alphas = (
            np.linspace(
                alpha_cfg.get("start", 0.0),
                alpha_cfg.get("stop", 1.0),
                alpha_cfg.get("steps", 21)
            )
            if alpha_cfg.get("optimize", False)
            else np.array([float(alpha_cfg.get("value", 0.5))], dtype=NUMPY_DTYPE)
        )

        thresh_cfg = ens_cfg.get("threshold", {})
        thresholds = (
            np.linspace(
                thresh_cfg.get("start", 0.1),
                thresh_cfg.get("stop", 0.9),
                thresh_cfg.get("steps", 81)
            )
            if thresh_cfg.get("optimize", False)
            else np.array([float(thresh_cfg.get("value", 0.5))], dtype=NUMPY_DTYPE)
        )

        lambdas_cfg = ens_cfg.get("lambdas", None)
        if lambdas_cfg is None:
            lambdas = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0], dtype=NUMPY_DTYPE)
        else:
            lambdas = np.asarray(lambdas_cfg, dtype=NUMPY_DTYPE)

        fusion_layer = str(ens_cfg.get("fusion_layer", "fixed")).lower()
        fixed_fusion_modes = ens_cfg.get(
            "fixed_fusion_modes",
            ["linear", "min", "product", "geometric", "alarm_only_gate"]
        )

        logger.info("=" * 90)
        logger.info("ENSEMBLE MODE (legacy) → Fusion selected on TRAIN, reported on TEST")
        logger.info("=" * 90)

        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("=" * 90)
            logger.info(f"TRAINING ENSEMBLE FOR LABEL: {label_name.upper()}")
            logger.info("=" * 90)

            y_train_lab = y_train[:, label_idx]
            y_test_lab = y_test[:, label_idx]

            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]

            # ----------------------------------------------------------
            # 1) Train alarm specialist
            # ----------------------------------------------------------
            model_alarm, _, meta_alarm = _train_single_model(
                x_train=x_train_alarm,
                x_test=x_test_alarm,
                y_train_lab=y_train_lab,
                y_test_lab=y_test_lab,
                cw_train=cw_train,
                model_block=alarm_block,
                cfg=cfg,
                label_name=label_name,
                suffix="_ALARM"
            )

            y_pred_alarm = model_alarm.predict(x_test_alarm)
            cm_a = confusion_matrix(y_test_lab, y_pred_alarm, labels=[0, 1]).ravel()
            if cm_a.size == 4:
                tn_a, fp_a, fn_a, tp_a = cm_a
            elif cm_a.size == 1:
                tn_a, fp_a, fn_a, tp_a = cm_a[0], 0, 0, 0
            else:
                tn_a, fp_a, fn_a, tp_a = 0, 0, 0, 0

            beneficio_alarm = _beneficio_metric(y_test_lab, y_pred_alarm, costeN, costeP)

            logger.info(f"MODEL FOR ALARMS - {label_name.upper()}")
            print_results(tn_a, fp_a, fn_a, tp_a, beneficio_alarm)

            # ----------------------------------------------------------
            # 2) Train context specialist
            # ----------------------------------------------------------
            model_ctx, _, meta_ctx = _train_single_model(
                x_train=x_train_ctx,
                x_test=x_test_ctx,
                y_train_lab=y_train_lab,
                y_test_lab=y_test_lab,
                cw_train=cw_train,
                model_block=context_block,
                cfg=cfg,
                label_name=label_name,
                suffix="_CTX"
            )

            y_pred_ctx = model_ctx.predict(x_test_ctx)
            cm_c = confusion_matrix(y_test_lab, y_pred_ctx, labels=[0, 1]).ravel()
            if cm_c.size == 4:
                tn_c, fp_c, fn_c, tp_c = cm_c
            elif cm_c.size == 1:
                tn_c, fp_c, fn_c, tp_c = cm_c[0], 0, 0, 0
            else:
                tn_c, fp_c, fn_c, tp_c = 0, 0, 0, 0

            beneficio_ctx = _beneficio_metric(y_test_lab, y_pred_ctx, costeN, costeP)

            logger.info(f"MODEL FOR CONTEXT - {label_name.upper()}")
            print_results(tn_c, fp_c, fn_c, tp_c, beneficio_ctx)

            # ----------------------------------------------------------
            # 3) Optimize fusion on TRAIN only
            # ----------------------------------------------------------
            n_alarm_features = x_train_alarm.shape[1]
            alarm_slice = slice(0, n_alarm_features)
            context_slice = slice(n_alarm_features, None)

            optimizer = AlarmContextOptimizer(model_alarm, model_ctx)

            optimize_kwargs = {
                "X_test_full": np.hstack([x_train_alarm, x_train_ctx]),
                "y_test": y_train_lab,
                "alarm_cols": alarm_slice,
                "context_cols": context_slice,
                "alphas": alphas,
                "lambdas": lambdas,
                "thresholds": thresholds,
                "criteria": ens_cfg.get("selection_criteria", "max_beneficio"),
                "costeN": costeN,
                "costeP": costeP,
                "fusion_layer": fusion_layer,
                "base_weight": cw_train,
                "logreg_C": float(ens_cfg.get("logreg_C", 10.0)),
                "logreg_max_iter": int(ens_cfg.get("logreg_max_iter", 5000)),
                "logreg_solver": str(ens_cfg.get("logreg_solver", "lbfgs")),
                "mlp_hidden": tuple(ens_cfg.get("mlp_hidden", [4])),
                "mlp_alpha": float(ens_cfg.get("mlp_alpha", 1e-3)),
                "mlp_max_iter": int(ens_cfg.get("mlp_max_iter", 500)),
            }

            if fusion_layer == "fixed":
                optimize_kwargs["fixed_modes"] = fixed_fusion_modes

            ensemble_final, best_benef_train, meta = optimizer.optimize(**optimize_kwargs)

            _log_ensemble_selection(meta)

            # ----------------------------------------------------------
            # 4) Final evaluation on TEST
            # ----------------------------------------------------------
            X_full_test = np.hstack([x_test_alarm, x_test_ctx])
            y_pred_final = ensemble_final.predict(
                X_full_test,
                alarm_cols=alarm_slice,
                context_cols=context_slice
            )

            cm = confusion_matrix(y_test_lab, y_pred_final, labels=[0, 1]).ravel()
            if cm.size == 4:
                tn, fp, fn, tp = cm
            elif cm.size == 1:
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, 0

            p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            p_d = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            bal_acc = (p_d + (1.0 - p_fa)) / 2.0
            final_beneficio = _beneficio_metric(y_test_lab, y_pred_final, costeN, costeP)

            logger.info(f"FINAL ENSEMBLE PERFORMANCE - {label_name.upper()}")
            print_results(tn, fp, fn, tp, final_beneficio)
            logger.info(f"Ensemble Metrics → BalAcc: {bal_acc:.4f} | pFA: {p_fa:.4f} | pD: {p_d:.4f}")

            # ----------------------------------------------------------
            # 5) Persistence
            # ----------------------------------------------------------
            fusion_tag = _build_ensemble_filename_tag(meta)
            save_path = model_save_root / f"{label_name}_ENSEMBLE_FINAL_{fusion_tag}_{strategy.upper()}.joblib"

            joblib.dump({
                "model": ensemble_final,
                "model_alarm": model_alarm,
                "model_context": model_ctx,
                "metadata": {
                    **meta,
                    "label": label_name,
                    "costeN": int(costeN),
                    "costeP": int(costeP),
                    "beneficio_train_opt": float(best_benef_train),
                    "beneficio_test": float(final_beneficio),
                    "bal_acc_test": float(bal_acc),
                    "pfa_test": float(p_fa),
                    "pd_test": float(p_d),
                    "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                    "alarm_model_name": alarm_block["name"],
                    "context_model_name": context_block["name"],
                    "alarm_model_config": meta_alarm.get("config", {}),
                    "context_model_config": meta_ctx.get("config", {}),
                },
                "config_snapshot": cfg
            }, save_path)

            logger.info(f"Ensemble successfully saved → {save_path.name}")

        return

    # ==================================================================
    # CASE C: GLOBAL WITH VALIDATION
    # Workflow: Select on VAL -> Refit on TRAIN+VAL -> Report on TEST
    # coded_data = (coded_sel, coded_final)
    # ==================================================================
    if _is_global_sel_final(coded_data):
        coded_sel, coded_final = coded_data
    
        # Selection set: train/val
        x_train_list, x_val_list, y_train_list, y_val_list, _, _, _, df_train_list, df_val_list, _, _, _ = coded_sel
        # Final set: train+val (trf) / test
        x_trf_list, x_test_list, y_trf_list, y_test_list, _, _, _, df_trf_list, df_test_list, _, _, _ = coded_final
    
        fold = 0
        # Cast arrays using global NUMPY_DTYPE
        x_train = np.asarray(x_train_list[fold], dtype=NUMPY_DTYPE)
        x_val   = np.asarray(x_val_list[fold], dtype=NUMPY_DTYPE)
        y_train = y_train_list[fold]
        y_val   = y_val_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()
    
        x_trf = np.asarray(x_trf_list[fold], dtype=NUMPY_DTYPE)
        y_trf = y_trf_list[fold]
        cw_trf = df_trf_list[fold]["weight"].to_numpy()
    
        x_test = np.asarray(x_test_list[fold], dtype=NUMPY_DTYPE)
        y_test = y_test_list[fold]
    
        logger.info("=" * 90)
        logger.info("GLOBAL MODE + VALIDATION → Select on VAL, Refit on TRAIN+VAL, Report on TEST")
    
        for label_idx, label_name in enumerate(labels_cfg):
            logger.info(f"TARGET LABEL: {label_name.upper()}")
            logger.info("=" * 90)
    
            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]
    
            y_train_lab = y_train[:, label_idx]
            y_val_lab   = y_val[:, label_idx]
            y_trf_lab   = y_trf[:, label_idx]
            y_test_lab  = y_test[:, label_idx]
    
            for model_block in cfg["training"]["models"]:
                if not model_block.get("enabled", False):
                    continue
    
                # 1) Select best hyperparameters on VAL
                _, _, meta_sel = _train_single_model(
                    x_train=x_train, x_test=x_val,
                    y_train_lab=y_train_lab, y_test_lab=y_val_lab,
                    cw_train=cw_train, model_block=model_block,
                    cfg=cfg, label_name=label_name
                )
    
                best_params = meta_sel.get("config", {}) or {}
    
                # 2) Refit best model on TRAIN+VAL (FINAL train set)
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
    
                # 3) Final evaluation on TEST
                y_pred = model_final.predict(x_test)
                cm = confusion_matrix(y_test_lab, y_pred, labels=[0, 1]).ravel()
                tn, fp, fn, tp = cm if cm.size == 4 else (cm[0], 0, 0, cm[1])
                
                # Calculate standard metrics for consistency
                p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                p_d  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                bal_acc = (p_d + (1 - p_fa)) / 2
                final_beneficio = _beneficio_metric(y_test_lab, y_pred, costeN, costeP)
    
                logger.info(f"FINAL MODEL (TEST) - {label_name.upper()} - {model_block['name']}")
                print_results(tn, fp, fn, tp, final_beneficio)
                logger.info(f"Metrics → BalAcc: {bal_acc:.4f} | pFA: {p_fa:.4f} | pD: {p_d:.4f}")
    
                # 4) Persistent storage
                filename = model_save_root / f"{label_name}_{model_block['name']}_{strategy.upper()}_FINAL.joblib"
                joblib.dump({
                    "model": model_final,
                    "metadata": {
                        **meta_sel,
                        "beneficio_test": float(final_beneficio),
                        "bal_acc_test": float(bal_acc),
                        "pfa_test": float(p_fa),
                        "pd_test": float(p_d),
                        "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)],
                    }
                }, filename)
    
                logger.info(f"Saved {model_block['name']} → {filename.name}")
    
        logger.info("Global training (with validation) completed successfully")
        return

    # ==================================================================
    # CASE D: GLOBAL WITHOUT VALIDATION (legacy)
    # Direct training on train and evaluation on test
    # ==================================================================
    if _is_coded_data(coded_data):
        x_train_list, x_test_list, y_train_list, y_test_list, _, _, _, df_train_list, _, _, _, _ = coded_data
    
        fold = 0
        # Use global NUMPY_DTYPE for consistency
        x_train = np.asarray(x_train_list[fold], dtype=NUMPY_DTYPE)
        x_test  = np.asarray(x_test_list[fold], dtype=NUMPY_DTYPE)
        y_train = y_train_list[fold]
        y_test  = y_test_list[fold]
        cw_train = df_train_list[fold]["weight"].to_numpy()
    
        n_enabled = sum(1 for m in cfg['training']['models'] if m.get('enabled', False))
        logger.info(f"GLOBAL MODE (legacy) → Training {n_enabled} independent models")
    
        for label_idx, label_name in enumerate(labels_cfg):
            logger.info("=" * 70)
            logger.info(f"TARGET LABEL: {label_name.upper()}")
            logger.info("=" * 70)
    
            costeN = cfg["training"]["cost"].get(label_name, {"neg": 1})["neg"]
            costeP = cfg["training"]["cost"].get(label_name, {"pos": 3})["pos"]
    
            y_train_lab = y_train[:, label_idx]
            y_test_lab  = y_test[:, label_idx]
    
            for model_block in cfg["training"]["models"]:
                if not model_block.get("enabled", False):
                    continue
    
                # In legacy mode, _train_single_model does the heavy lifting
                best_model, beneficio, metadata = _train_single_model(
                    x_train=x_train, x_test=x_test,
                    y_train_lab=y_train_lab, y_test_lab=y_test_lab,
                    cw_train=cw_train, model_block=model_block,
                    cfg=cfg, label_name=label_name
                )
    
                # Extract metrics from the metadata returned by _train_single_model
                # (Assuming _train_single_model already computes these as per previous edits)
                tn, fp, fn, tp = metadata.get("confusion_matrix", [0,0,0,0])
                p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                p_d  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                bal_acc = (p_d + (1 - p_fa)) / 2
    
                # Ensure metadata dict is updated with consistent naming for the final file
                metadata.update({
                    "beneficio_test": float(beneficio),
                    "bal_acc_test": float(bal_acc),
                    "pfa_test": float(p_fa),
                    "pd_test": float(p_d),
                    "confusion_matrix_test": [int(tn), int(fp), int(fn), int(tp)]
                })
    
                filename = model_save_root / f"{label_name}_{metadata['model']}_{strategy.upper()}.joblib"
                joblib.dump({"model": best_model, "metadata": metadata}, filename)
                
                logger.info(f"Model: {metadata['model']} | Benefit: {beneficio:.5f} | BalAcc: {bal_acc:.4f}")
                logger.info(f"Saved → {filename.name}")
    
        logger.info("Global training (legacy) completed successfully")
        return

    raise ValueError("Formato de coded_data no reconocido (GLOBAL/ENSEMBLE, con o sin VAL).")
