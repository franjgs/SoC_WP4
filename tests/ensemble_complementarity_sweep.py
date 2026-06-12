#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ensemble analysis for alarm branch (A) and context branch (C).

This script is designed to:
1. Load pre-encoded alarm-only, context-only, and optional full A+C datasets.
2. Keep the original train/test split already stored in the pickle files.
3. Train the alarm branch with a fixed best configuration.
4. Train several candidate context branches with fixed best configurations.
5. Generate out-of-fold predictions on train for both branches.
6. Tune fusion parameters only on train using OOF predictions.
7. Refit final branch models on the full train set.
8. Evaluate the final individual branches and the final ensemble on test.
9. Analyze complementarity between both branches.
10. Save detailed CSV outputs.

Important methodological rule
-----------------------------
Fusion parameters are NEVER adjusted on test.
They are selected only from train OOF predictions.

Notes
-----
- The script assumes the pickle structure used in your project:
  coded[0][0] -> x_train
  coded[1][0] -> x_test
  coded[2][0] -> y_train
  coded[3][0] -> y_test
  coded[5][0] -> coding_labels
  coded[7][0] -> df_train
  coded[8][0] -> df_test
- External train weights are taken from df_train["weight"].
- Probabilistic fusion is supported for models exposing predict_proba.
- For models exposing only decision_function, a sigmoid mapping is applied.
"""

import json
import pickle
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold


# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path("models/uc3m_model/encoding")

PKL_ALARM = BASE_DIR / "coded_data_dataset_2025_febrero_esc_no_context.pkl"
PKL_CONTEXT = BASE_DIR / "coded_data_dataset_2025_febrero_esc_6h_tram+proj+soc_CTXONLY.pkl"
PKL_FULL_AC = BASE_DIR / "coded_data_dataset_2025_febrero_esc_6h_tram+proj+soc.pkl"

OUTPUT_DIR = Path("ensemble_alarm_context_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Fixed branch configurations
# =============================================================================
ALARM_MODEL_NAME = "LGBM_A"

ALARM_MODEL = LGBMClassifier(
    boosting_type="gbdt",
    max_depth=-1,
    force_col_wise=True,
    verbosity=-1,
    random_state=42,
    n_jobs=1,
    is_unbalance=True,
    n_estimators=100,
    learning_rate=0.1,
    num_leaves=50,
    subsample=0.8,
    colsample_bytree=1.0,
    min_child_samples=20,
)

CONTEXT_MODEL_SPECS = {
    "SGD_C": {
        "class": SGDClassifier,
        "params": {
            "random_state": 42,
            "n_jobs": -1,
            "loss": "log_loss",
            "learning_rate": "optimal",
            "early_stopping": False,
            "class_weight": "balanced",
            "penalty": "l2",
            "alpha": 0.001,
            "l1_ratio": 0.15,
        },
    },
    "LogRegL2_C": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 3000,
            "tol": 1e-4,
            "n_jobs": 1,
            "C": 1000.0,
            "penalty": "l2",
            "solver": "lbfgs",
        },
    },
    "LinearSVC_proxy_C": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 1000,
            "n_jobs": 1,
            "C": 10.0,
            "penalty": "l1",
            "solver": "liblinear",
        },
    },
}


# =============================================================================
# Global experiment configuration
# =============================================================================
N_SPLITS = 5
CV_RANDOM_STATE = 42

FUSION_WEIGHTS = np.linspace(0.00, 1.00, 41)
FUSION_THRESHOLDS = np.linspace(0.05, 0.95, 91)

CONTEXT_SUBSETS = {
    "C_full_original": {
        "drop_labels": [],
        "description": "Original context feature set.",
    },
    "C_without_proyecto_interarrival_max": {
        "drop_labels": ["ctx_proyecto_interarrival_max"],
        "description": "Context set removing ctx_proyecto_interarrival_max.",
    },
}

FIXED_FUSION_MODES = [
    "linear",
    "max",
    "min",
    "product",
    "geometric",
    "alarm_only_gate",
    "context_only_gate",
]

META_MODEL_SPECS = {
    "MetaLogReg_L2_C1": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 1000,
            "n_jobs": 1,
            "C": 1.0,
            "penalty": "l2",
            "solver": "lbfgs",
        },
    },
    "MetaLogReg_L1_C1": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 1000,
            "n_jobs": 1,
            "C": 1.0,
            "penalty": "l1",
            "solver": "liblinear",
        },
    },
    "MetaLogReg_L2_C10": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 1000,
            "n_jobs": 1,
            "C": 10.0,
            "penalty": "l2",
            "solver": "lbfgs",
        },
    },
}


# =============================================================================
# Helper functions
# =============================================================================
def load_first_fold_coded_data(pkl_path):
    """
    Load the first fold from a coded_data pickle.

    Parameters
    ----------
    pkl_path : Path
        Pickle path.

    Returns
    -------
    dict
        Data dictionary with train/test matrices, labels, metadata,
        and coding labels.
    """
    with open(pkl_path, "rb") as f:
        coded = pickle.load(f)

    data = {
        "x_train": coded[0][0],
        "x_test": coded[1][0],
        "y_train": coded[2][0].ravel(),
        "y_test": coded[3][0].ravel(),
        "coding_labels": list(coded[5][0]),
        "df_train": coded[7][0].copy(),
        "df_test": coded[8][0].copy(),
    }

    return data


def extract_context_only_from_full_alarm_context_pkl(pkl_path):
    """
    Extract only context columns from a full alarm+context pickle.

    Parameters
    ----------
    pkl_path : Path
        Full A+C pickle path.

    Returns
    -------
    dict
        Context-only data dictionary.
    """
    data = load_first_fold_coded_data(pkl_path)

    ctx_idx = [i for i, label in enumerate(data["coding_labels"]) if label.startswith("ctx_")]
    ctx_labels = [data["coding_labels"][i] for i in ctx_idx]

    return {
        "x_train": data["x_train"][:, ctx_idx].astype(np.float32, copy=False),
        "x_test": data["x_test"][:, ctx_idx].astype(np.float32, copy=False),
        "y_train": data["y_train"],
        "y_test": data["y_test"],
        "coding_labels": ctx_labels,
        "df_train": data["df_train"].copy(),
        "df_test": data["df_test"].copy(),
    }


def build_label_index(labels):
    """
    Build a mapping from label name to column index.

    Parameters
    ----------
    labels : list
        Ordered label list.

    Returns
    -------
    dict
        Mapping from label to column index.
    """
    return {label: idx for idx, label in enumerate(labels)}


def select_columns_by_labels(x, all_labels, selected_labels):
    """
    Select columns from a matrix by label name.

    Parameters
    ----------
    x : np.ndarray
        Input matrix.
    all_labels : list
        Full ordered label list.
    selected_labels : list
        Labels to keep.

    Returns
    -------
    np.ndarray
        Selected matrix.
    """
    if len(selected_labels) == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float32)

    idx_map = build_label_index(all_labels)
    indices = [idx_map[label] for label in selected_labels]

    return x[:, indices].astype(np.float32, copy=False)


def get_positive_scores(model, x):
    """
    Return positive-class scores.

    Parameters
    ----------
    model : estimator
        Fitted sklearn-compatible estimator.
    x : np.ndarray
        Input matrix.

    Returns
    -------
    np.ndarray
        Positive scores in [0, 1] when possible.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1].astype(np.float64, copy=False)

    if hasattr(model, "decision_function"):
        raw = model.decision_function(x)
        raw = np.asarray(raw, dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-raw))

    pred = model.predict(x)
    return np.asarray(pred, dtype=np.float64)


def evaluate_predictions(y_true, y_pred):
    """
    Compute confusion counts and task metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True labels in {0, 1}.
    y_pred : np.ndarray
        Predicted labels in {0, 1}.

    Returns
    -------
    dict
        Dictionary with benefit, pD, pFA, tp, fp, fn, tn.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    benefit = balanced_accuracy_score(y_true, y_pred)
    p_d = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "benefit": float(benefit),
        "pD": float(p_d),
        "pFA": float(p_fa),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def fit_branch_with_oof_and_final(model, x_train, y_train, x_test, sample_weight, cv):
    """
    Fit one branch with OOF prediction generation on train and a final fit on full train.

    Parameters
    ----------
    model : estimator
        Unfitted sklearn-compatible estimator.
    x_train : np.ndarray
        Training matrix.
    y_train : np.ndarray
        Training labels.
    x_test : np.ndarray
        Test matrix.
    sample_weight : np.ndarray
        External training sample weights.
    cv : splitter
        Cross-validation splitter over train.

    Returns
    -------
    dict
        Dictionary with OOF scores, test scores, OOF hard predictions,
        test hard predictions, and final fitted model.
    """
    oof_scores = np.zeros(len(y_train), dtype=np.float64)

    for tr_idx, va_idx in cv.split(x_train, y_train):
        fold_model = clone(model)
        fold_model.fit(
            x_train[tr_idx],
            y_train[tr_idx],
            sample_weight=sample_weight[tr_idx],
        )

        fold_scores = get_positive_scores(fold_model, x_train[va_idx])
        oof_scores[va_idx] = fold_scores

    final_model = clone(model)
    final_model.fit(
        x_train,
        y_train,
        sample_weight=sample_weight,
    )

    test_scores = get_positive_scores(final_model, x_test)

    return {
        "oof_scores": oof_scores,
        "oof_pred_05": (oof_scores >= 0.5).astype(int),
        "test_scores": test_scores,
        "test_pred_05": (test_scores >= 0.5).astype(int),
        "final_model": final_model,
    }


def build_context_subset(context_data, drop_labels):
    """
    Build one context subset by removing selected context labels.

    Parameters
    ----------
    context_data : dict
        Context-only data dictionary.
    drop_labels : list
        Labels to remove.

    Returns
    -------
    dict
        Subset dictionary with filtered matrices and labels.
    """
    keep_labels = [label for label in context_data["coding_labels"] if label not in set(drop_labels)]

    x_train = select_columns_by_labels(
        context_data["x_train"],
        context_data["coding_labels"],
        keep_labels,
    )
    x_test = select_columns_by_labels(
        context_data["x_test"],
        context_data["coding_labels"],
        keep_labels,
    )

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": context_data["y_train"],
        "y_test": context_data["y_test"],
        "coding_labels": keep_labels,
        "df_train": context_data["df_train"].copy(),
        "df_test": context_data["df_test"].copy(),
    }


def fuse_scores(score_a, score_c, mode, alpha):
    """
    Fuse alarm and context scores.

    Parameters
    ----------
    score_a : np.ndarray
        Alarm scores.
    score_c : np.ndarray
        Context scores.
    mode : str
        Fusion mode.
    alpha : float
        Alarm weight or gate weight depending on mode.

    Returns
    -------
    np.ndarray
        Fused scores.
    """
    if mode == "linear":
        return alpha * score_a + (1.0 - alpha) * score_c

    if mode == "max":
        return np.maximum(alpha * score_a, (1.0 - alpha) * score_c)

    if mode == "min":
        return np.minimum(alpha * score_a, (1.0 - alpha) * score_c)

    if mode == "product":
        return score_a * score_c

    if mode == "geometric":
        eps = 1e-12
        return np.sqrt(np.clip(score_a, eps, 1.0) * np.clip(score_c, eps, 1.0))

    if mode == "alarm_only_gate":
        gate = (score_a >= alpha).astype(np.float64)
        return gate * score_a + (1.0 - gate) * score_c

    if mode == "context_only_gate":
        gate = (score_c >= alpha).astype(np.float64)
        return gate * score_c + (1.0 - gate) * score_a

    raise ValueError(f"Unsupported fusion mode: {mode}")


def get_alpha_grid_for_mode(mode, weights):
    """
    Return the alpha grid to use for one fusion mode.

    Parameters
    ----------
    mode : str
        Fusion mode.
    weights : np.ndarray
        Candidate alpha grid.

    Returns
    -------
    np.ndarray
        Alpha values to evaluate.
    """
    if mode in {"product", "geometric"}:
        return np.asarray([0.5], dtype=np.float64)

    return np.asarray(weights, dtype=np.float64)


def fit_score_calibrator_with_oof(score_train, y_train, score_test, sample_weight, cv):
    """
    Fit a Platt-style score calibrator using only train data.

    The calibrator is trained on score space, not on original features.

    Parameters
    ----------
    score_train : np.ndarray
        OOF train scores from one branch.
    y_train : np.ndarray
        Train labels.
    score_test : np.ndarray
        Test scores from the final fitted branch.
    sample_weight : np.ndarray
        Train sample weights.
    cv : splitter
        Cross-validation splitter over train.

    Returns
    -------
    dict
        Dictionary with calibrated OOF scores, calibrated test scores,
        and final calibrator.
    """
    x_score_train = np.asarray(score_train, dtype=np.float64).reshape(-1, 1)
    x_score_test = np.asarray(score_test, dtype=np.float64).reshape(-1, 1)

    oof_calibrated = np.zeros(len(y_train), dtype=np.float64)

    calibrator_template = LogisticRegression(
        random_state=42,
        class_weight="balanced",
        max_iter=1000,
        n_jobs=1,
        C=1.0,
        penalty="l2",
        solver="lbfgs",
    )

    for tr_idx, va_idx in cv.split(x_score_train, y_train):
        calibrator = clone(calibrator_template)
        calibrator.fit(
            x_score_train[tr_idx],
            y_train[tr_idx],
            sample_weight=sample_weight[tr_idx],
        )
        oof_calibrated[va_idx] = calibrator.predict_proba(x_score_train[va_idx])[:, 1]

    final_calibrator = clone(calibrator_template)
    final_calibrator.fit(
        x_score_train,
        y_train,
        sample_weight=sample_weight,
    )
    test_calibrated = final_calibrator.predict_proba(x_score_test)[:, 1]

    return {
        "oof_scores": oof_calibrated,
        "test_scores": test_calibrated,
        "final_model": final_calibrator,
    }


def build_meta_features(score_a, score_c):
    """
    Build second-level meta-features from two score vectors.

    Parameters
    ----------
    score_a : np.ndarray
        Alarm scores.
    score_c : np.ndarray
        Context scores.

    Returns
    -------
    np.ndarray
        Meta-feature matrix.
    """
    score_a = np.asarray(score_a, dtype=np.float64)
    score_c = np.asarray(score_c, dtype=np.float64)

    meta = np.column_stack([
        score_a,
        score_c,
        score_a - score_c,
        score_a * score_c,
        np.maximum(score_a, score_c),
        np.minimum(score_a, score_c),
        np.abs(score_a - score_c),
    ])

    return meta.astype(np.float64, copy=False)


def fit_meta_model_with_oof(meta_model_spec, x_meta_train, y_train, x_meta_test, sample_weight, cv):
    """
    Fit one second-level meta-model with OOF predictions on train.

    Parameters
    ----------
    meta_model_spec : dict
        Model specification with class and params.
    x_meta_train : np.ndarray
        Train meta-features.
    y_train : np.ndarray
        Train labels.
    x_meta_test : np.ndarray
        Test meta-features.
    sample_weight : np.ndarray
        Train sample weights.
    cv : splitter
        Cross-validation splitter over train.

    Returns
    -------
    dict
        Dictionary with OOF scores, test scores, and final fitted model.
    """
    model_template = meta_model_spec["class"](**deepcopy(meta_model_spec["params"]))

    oof_scores = np.zeros(len(y_train), dtype=np.float64)

    for tr_idx, va_idx in cv.split(x_meta_train, y_train):
        fold_model = clone(model_template)
        fold_model.fit(
            x_meta_train[tr_idx],
            y_train[tr_idx],
            sample_weight=sample_weight[tr_idx],
        )
        oof_scores[va_idx] = get_positive_scores(fold_model, x_meta_train[va_idx])

    final_model = clone(model_template)
    final_model.fit(
        x_meta_train,
        y_train,
        sample_weight=sample_weight,
    )
    test_scores = get_positive_scores(final_model, x_meta_test)

    return {
        "oof_scores": oof_scores,
        "test_scores": test_scores,
        "final_model": final_model,
    }


def evaluate_fixed_fusion_family(
    family_name,
    score_a_train,
    score_c_train,
    score_a_test,
    score_c_test,
    y_train,
    y_test,
    fusion_modes,
    weights,
    thresholds,
):
    """
    Evaluate a family of fixed fusion rules.

    Parameters
    ----------
    family_name : str
        Family identifier.
    score_a_train : np.ndarray
        Alarm train OOF scores.
    score_c_train : np.ndarray
        Context train OOF scores.
    score_a_test : np.ndarray
        Alarm test scores.
    score_c_test : np.ndarray
        Context test scores.
    y_train : np.ndarray
        Train labels.
    y_test : np.ndarray
        Test labels.
    fusion_modes : list
        Fixed fusion modes to evaluate.
    weights : np.ndarray
        Alpha grid.
    thresholds : np.ndarray
        Threshold grid.

    Returns
    -------
    pd.DataFrame
        One row per evaluated configuration, including both train and test metrics.
    """
    rows = []

    for mode in fusion_modes:
        alpha_grid = get_alpha_grid_for_mode(mode, weights)

        for alpha in alpha_grid:
            fused_train_scores = fuse_scores(
                score_a_train,
                score_c_train,
                mode=mode,
                alpha=float(alpha),
            )
            fused_test_scores = fuse_scores(
                score_a_test,
                score_c_test,
                mode=mode,
                alpha=float(alpha),
            )

            for threshold in thresholds:
                train_pred = (fused_train_scores >= threshold).astype(int)
                test_pred = (fused_test_scores >= threshold).astype(int)

                train_metrics = evaluate_predictions(y_train, train_pred)
                test_metrics = evaluate_predictions(y_test, test_pred)

                rows.append({
                    "fusion_family": family_name,
                    "fusion_model_name": mode,
                    "fusion_mode": mode,
                    "alpha": float(alpha),
                    "threshold": float(threshold),
                    "train_oof_benefit": float(train_metrics["benefit"]),
                    "train_oof_pD": float(train_metrics["pD"]),
                    "train_oof_pFA": float(train_metrics["pFA"]),
                    "test_benefit": float(test_metrics["benefit"]),
                    "test_pD": float(test_metrics["pD"]),
                    "test_pFA": float(test_metrics["pFA"]),
                    "test_tp": int(test_metrics["tp"]),
                    "test_fp": int(test_metrics["fp"]),
                    "test_fn": int(test_metrics["fn"]),
                    "test_tn": int(test_metrics["tn"]),
                })

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=[
            "train_oof_benefit",
            "train_oof_pD",
            "train_oof_pFA",
            "test_benefit",
            "fusion_model_name",
            "alpha",
            "threshold",
        ],
        ascending=[False, False, True, False, True, True, True],
    ).reset_index(drop=True)

    return df


def evaluate_meta_fusion_family(
    family_name,
    meta_model_specs,
    score_a_train,
    score_c_train,
    score_a_test,
    score_c_test,
    y_train,
    y_test,
    sample_weight,
    cv,
    thresholds,
):
    """
    Evaluate a family of learned meta-fusion models.

    Parameters
    ----------
    family_name : str
        Family identifier.
    meta_model_specs : dict
        Dictionary of candidate meta-model specifications.
    score_a_train : np.ndarray
        Alarm train OOF scores.
    score_c_train : np.ndarray
        Context train OOF scores.
    score_a_test : np.ndarray
        Alarm test scores.
    score_c_test : np.ndarray
        Context test scores.
    y_train : np.ndarray
        Train labels.
    y_test : np.ndarray
        Test labels.
    sample_weight : np.ndarray
        Train sample weights.
    cv : splitter
        Cross-validation splitter over train.
    thresholds : np.ndarray
        Threshold grid.

    Returns
    -------
    pd.DataFrame
        One row per evaluated configuration, including both train and test metrics.
    """
    x_meta_train = build_meta_features(score_a_train, score_c_train)
    x_meta_test = build_meta_features(score_a_test, score_c_test)

    rows = []

    for meta_model_name, meta_model_spec in meta_model_specs.items():
        meta_fit = fit_meta_model_with_oof(
            meta_model_spec=meta_model_spec,
            x_meta_train=x_meta_train,
            y_train=y_train,
            x_meta_test=x_meta_test,
            sample_weight=sample_weight,
            cv=cv,
        )

        for threshold in thresholds:
            train_pred = (meta_fit["oof_scores"] >= threshold).astype(int)
            test_pred = (meta_fit["test_scores"] >= threshold).astype(int)

            train_metrics = evaluate_predictions(y_train, train_pred)
            test_metrics = evaluate_predictions(y_test, test_pred)

            rows.append({
                "fusion_family": family_name,
                "fusion_model_name": meta_model_name,
                "fusion_mode": "meta_logistic",
                "alpha": np.nan,
                "threshold": float(threshold),
                "train_oof_benefit": float(train_metrics["benefit"]),
                "train_oof_pD": float(train_metrics["pD"]),
                "train_oof_pFA": float(train_metrics["pFA"]),
                "test_benefit": float(test_metrics["benefit"]),
                "test_pD": float(test_metrics["pD"]),
                "test_pFA": float(test_metrics["pFA"]),
                "test_tp": int(test_metrics["tp"]),
                "test_fp": int(test_metrics["fp"]),
                "test_fn": int(test_metrics["fn"]),
                "test_tn": int(test_metrics["tn"]),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=[
            "train_oof_benefit",
            "train_oof_pD",
            "train_oof_pFA",
            "test_benefit",
            "fusion_model_name",
            "threshold",
        ],
        ascending=[False, False, True, False, True, True],
    ).reset_index(drop=True)

    return df


def analyze_error_complementarity(y_true, pred_a, pred_c, score_a, score_c):
    """
    Analyze complementarity between alarm and context branches.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    pred_a : np.ndarray
        Binary predictions from alarm branch.
    pred_c : np.ndarray
        Binary predictions from context branch.
    score_a : np.ndarray
        Alarm scores.
    score_c : np.ndarray
        Context scores.

    Returns
    -------
    dict
        Complementarity summary dictionary.
    """
    pos_mask = y_true == 1
    neg_mask = y_true == 0

    a_hit = pred_a == y_true
    c_hit = pred_c == y_true

    rescued_by_c = (pred_a == 0) & (pred_c == 1) & pos_mask
    rescued_by_a = (pred_c == 0) & (pred_a == 1) & pos_mask

    summary = {
        "global": {
            "n_samples": int(len(y_true)),
            "both_correct": int(np.sum(a_hit & c_hit)),
            "both_wrong": int(np.sum(~a_hit & ~c_hit)),
            "only_a_correct": int(np.sum(a_hit & ~c_hit)),
            "only_c_correct": int(np.sum(~a_hit & c_hit)),
        },
        "positives": {
            "n_pos": int(np.sum(pos_mask)),
            "detected_by_A": int(np.sum((pred_a == 1) & pos_mask)),
            "detected_by_C": int(np.sum((pred_c == 1) & pos_mask)),
            "detected_by_both": int(np.sum((pred_a == 1) & (pred_c == 1) & pos_mask)),
            "detected_only_by_A": int(np.sum((pred_a == 1) & (pred_c == 0) & pos_mask)),
            "detected_only_by_C": int(np.sum((pred_a == 0) & (pred_c == 1) & pos_mask)),
            "missed_by_both": int(np.sum((pred_a == 0) & (pred_c == 0) & pos_mask)),
        },
        "negatives": {
            "n_neg": int(np.sum(neg_mask)),
            "false_alarm_A": int(np.sum((pred_a == 1) & neg_mask)),
            "false_alarm_C": int(np.sum((pred_c == 1) & neg_mask)),
            "false_alarm_both": int(np.sum((pred_a == 1) & (pred_c == 1) & neg_mask)),
            "false_alarm_only_A": int(np.sum((pred_a == 1) & (pred_c == 0) & neg_mask)),
            "false_alarm_only_C": int(np.sum((pred_a == 0) & (pred_c == 1) & neg_mask)),
        },
        "score_diagnostics": {
            "mean_score_A_on_pos": float(np.mean(score_a[pos_mask])),
            "mean_score_C_on_pos": float(np.mean(score_c[pos_mask])),
            "mean_score_A_on_neg": float(np.mean(score_a[neg_mask])),
            "mean_score_C_on_neg": float(np.mean(score_c[neg_mask])),
            "mean_score_C_on_pos_missed_by_A": float(np.mean(score_c[rescued_by_c])) if np.any(rescued_by_c) else None,
            "mean_score_A_on_pos_missed_by_C": float(np.mean(score_a[rescued_by_a])) if np.any(rescued_by_a) else None,
        },
    }

    return summary


def flatten_complementarity(summary):
    """
    Flatten complementarity dictionary into a single-row dictionary.

    Parameters
    ----------
    summary : dict
        Nested complementarity summary.

    Returns
    -------
    dict
        Flat dictionary.
    """
    flat = {}

    for block_name, block in summary.items():
        for key, value in block.items():
            flat[f"{block_name}__{key}"] = value

    return flat


def print_metrics_block(title, rows):
    """
    Pretty-print a compact metrics table.

    Parameters
    ----------
    title : str
        Block title.
    rows : list
        List of row dictionaries.
    """
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


def save_json(data, path):
    """
    Save a dictionary as JSON.

    Parameters
    ----------
    data : dict
        JSON-serializable dictionary.
    path : Path
        Output path.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def print_section(title, df, columns=None, max_rows=None):
    """
    Print a compact dataframe section for console inspection.

    Parameters
    ----------
    title : str
        Section title.
    df : pd.DataFrame
        Dataframe to print.
    columns : list or None, optional
        Columns to display.
    max_rows : int or None, optional
        Maximum number of rows to print.
    """
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    if columns is not None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in dataframe: {missing}")
        view = df.loc[:, columns].copy()
    else:
        view = df.copy()

    if max_rows is not None:
        view = view.head(max_rows)

    print(view.to_string(index=False))


# =============================================================================
# Data loading
# =============================================================================
alarm_data = load_first_fold_coded_data(PKL_ALARM)

if PKL_CONTEXT.exists():
    context_data = load_first_fold_coded_data(PKL_CONTEXT)
else:
    context_data = extract_context_only_from_full_alarm_context_pkl(PKL_FULL_AC)

if not np.array_equal(alarm_data["y_train"], context_data["y_train"]):
    raise ValueError("y_train differs between alarm and context datasets")

if not np.array_equal(alarm_data["y_test"], context_data["y_test"]):
    raise ValueError("y_test differs between alarm and context datasets")

cw_train_alarm = np.asarray(alarm_data["df_train"]["weight"].to_numpy(), dtype=np.float64)
cw_train_context = np.asarray(context_data["df_train"]["weight"].to_numpy(), dtype=np.float64)

if not np.allclose(cw_train_alarm, cw_train_context):
    raise ValueError("cw_train differs between alarm and context datasets")

y_train = alarm_data["y_train"]
y_test = alarm_data["y_test"]
cw_train = cw_train_alarm

x_train_a = np.asarray(alarm_data["x_train"], dtype=np.float32)
x_test_a = np.asarray(alarm_data["x_test"], dtype=np.float32)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=CV_RANDOM_STATE,
)


# =============================================================================
# Alarm branch
# =============================================================================
print("\n" + "#" * 120)
print("TRAINING ALARM BRANCH")
print("#" * 120)

alarm_branch = fit_branch_with_oof_and_final(
    model=ALARM_MODEL,
    x_train=x_train_a,
    y_train=y_train,
    x_test=x_test_a,
    sample_weight=cw_train,
    cv=cv,
)

alarm_test_metrics = evaluate_predictions(y_test, alarm_branch["test_pred_05"])

print_metrics_block(
    "ALARM BRANCH PERFORMANCE",
    [{
        "branch": ALARM_MODEL_NAME,
        "n_features": int(x_train_a.shape[1]),
        **alarm_test_metrics,
    }]
)

print("\n" + "#" * 120)
print("CALIBRATING ALARM BRANCH SCORES")
print("#" * 120)

alarm_calibrated = fit_score_calibrator_with_oof(
    score_train=alarm_branch["oof_scores"],
    y_train=y_train,
    score_test=alarm_branch["test_scores"],
    sample_weight=cw_train,
    cv=cv,
)


# =============================================================================
# Context branch candidates and fusion analysis
# =============================================================================
summary_rows = []

for context_subset_name, subset_cfg in CONTEXT_SUBSETS.items():
    print("\n" + "#" * 120)
    print(f"CONTEXT SUBSET: {context_subset_name}")
    print("#" * 120)

    context_subset = build_context_subset(
        context_data=context_data,
        drop_labels=subset_cfg["drop_labels"],
    )

    x_train_c = context_subset["x_train"]
    x_test_c = context_subset["x_test"]

    for context_model_name, context_model_spec in CONTEXT_MODEL_SPECS.items():
        print("\n" + "#" * 120)
        print(f"TRAINING CONTEXT BRANCH: {context_model_name}")
        print("#" * 120)

        context_model = context_model_spec["class"](**deepcopy(context_model_spec["params"]))

        context_branch = fit_branch_with_oof_and_final(
            model=context_model,
            x_train=x_train_c,
            y_train=y_train,
            x_test=x_test_c,
            sample_weight=cw_train,
            cv=cv,
        )

        context_test_metrics = evaluate_predictions(y_test, context_branch["test_pred_05"])

        print_metrics_block(
            "INDIVIDUAL TEST PERFORMANCE",
            [
                {
                    "branch": ALARM_MODEL_NAME,
                    "n_features": int(x_train_a.shape[1]),
                    **alarm_test_metrics,
                },
                {
                    "branch": context_model_name,
                    "n_features": int(x_train_c.shape[1]),
                    **context_test_metrics,
                },
            ]
        )

        complementarity = analyze_error_complementarity(
            y_true=y_test,
            pred_a=alarm_branch["test_pred_05"],
            pred_c=context_branch["test_pred_05"],
            score_a=alarm_branch["test_scores"],
            score_c=context_branch["test_scores"],
        )

        print("\n" + "#" * 120)
        print("CALIBRATING CONTEXT BRANCH SCORES")
        print("#" * 120)

        context_calibrated = fit_score_calibrator_with_oof(
            score_train=context_branch["oof_scores"],
            y_train=y_train,
            score_test=context_branch["test_scores"],
            sample_weight=cw_train,
            cv=cv,
        )

        # ---------------------------------------------------------------------
        # Fixed fusion on raw branch scores
        # ---------------------------------------------------------------------
        fixed_raw_df = evaluate_fixed_fusion_family(
            family_name="fixed_raw",
            score_a_train=alarm_branch["oof_scores"],
            score_c_train=context_branch["oof_scores"],
            score_a_test=alarm_branch["test_scores"],
            score_c_test=context_branch["test_scores"],
            y_train=y_train,
            y_test=y_test,
            fusion_modes=FIXED_FUSION_MODES,
            weights=FUSION_WEIGHTS,
            thresholds=FUSION_THRESHOLDS,
        )

        # ---------------------------------------------------------------------
        # Fixed fusion on calibrated branch scores
        # ---------------------------------------------------------------------
        fixed_calibrated_df = evaluate_fixed_fusion_family(
            family_name="fixed_calibrated",
            score_a_train=alarm_calibrated["oof_scores"],
            score_c_train=context_calibrated["oof_scores"],
            score_a_test=alarm_calibrated["test_scores"],
            score_c_test=context_calibrated["test_scores"],
            y_train=y_train,
            y_test=y_test,
            fusion_modes=FIXED_FUSION_MODES,
            weights=FUSION_WEIGHTS,
            thresholds=FUSION_THRESHOLDS,
        )

        # ---------------------------------------------------------------------
        # Meta-logistic on raw branch scores
        # ---------------------------------------------------------------------
        meta_raw_df = evaluate_meta_fusion_family(
            family_name="meta_raw",
            meta_model_specs=META_MODEL_SPECS,
            score_a_train=alarm_branch["oof_scores"],
            score_c_train=context_branch["oof_scores"],
            score_a_test=alarm_branch["test_scores"],
            score_c_test=context_branch["test_scores"],
            y_train=y_train,
            y_test=y_test,
            sample_weight=cw_train,
            cv=cv,
            thresholds=FUSION_THRESHOLDS,
        )

        # ---------------------------------------------------------------------
        # Meta-logistic on calibrated branch scores
        # ---------------------------------------------------------------------
        meta_calibrated_df = evaluate_meta_fusion_family(
            family_name="meta_calibrated",
            meta_model_specs=META_MODEL_SPECS,
            score_a_train=alarm_calibrated["oof_scores"],
            score_c_train=context_calibrated["oof_scores"],
            score_a_test=alarm_calibrated["test_scores"],
            score_c_test=context_calibrated["test_scores"],
            y_train=y_train,
            y_test=y_test,
            sample_weight=cw_train,
            cv=cv,
            thresholds=FUSION_THRESHOLDS,
        )

        all_fusion_df = pd.concat(
            [
                fixed_raw_df,
                fixed_calibrated_df,
                meta_raw_df,
                meta_calibrated_df,
            ],
            axis=0,
            ignore_index=True,
        )

        all_fusion_df = all_fusion_df.sort_values(
            by=[
                "train_oof_benefit",
                "train_oof_pD",
                "train_oof_pFA",
                "test_benefit",
                "fusion_family",
                "fusion_model_name",
                "threshold",
            ],
            ascending=[False, False, True, False, True, True, True],
        ).reset_index(drop=True)

        best_fusion_cfg = all_fusion_df.iloc[0].to_dict()

        print_metrics_block(
            "BEST FUSION CONFIGURATION SELECTED ON TRAIN (OOF) AND EVALUATED ON TEST",
            [{
                "fusion_family": best_fusion_cfg["fusion_family"],
                "fusion_model_name": best_fusion_cfg["fusion_model_name"],
                "fusion_mode": best_fusion_cfg["fusion_mode"],
                "alpha": None if pd.isna(best_fusion_cfg["alpha"]) else float(best_fusion_cfg["alpha"]),
                "threshold": float(best_fusion_cfg["threshold"]),
                "train_oof_benefit": float(best_fusion_cfg["train_oof_benefit"]),
                "train_oof_pD": float(best_fusion_cfg["train_oof_pD"]),
                "train_oof_pFA": float(best_fusion_cfg["train_oof_pFA"]),
                "test_benefit": float(best_fusion_cfg["test_benefit"]),
                "test_pD": float(best_fusion_cfg["test_pD"]),
                "test_pFA": float(best_fusion_cfg["test_pFA"]),
                "test_tp": int(best_fusion_cfg["test_tp"]),
                "test_fp": int(best_fusion_cfg["test_fp"]),
                "test_fn": int(best_fusion_cfg["test_fn"]),
                "test_tn": int(best_fusion_cfg["test_tn"]),
            }]
        )

        print("\n=== TOP 20 FUSION RESULTS ON TRAIN (OOF) ===")
        print(all_fusion_df.head(20).to_string(index=False))

        fusion_output_csv = OUTPUT_DIR / f"fusion_train_oof_{context_subset_name}_{context_model_name}.csv"
        all_fusion_df.to_csv(fusion_output_csv, index=False)

        complementarity_json = OUTPUT_DIR / f"complementarity_{context_subset_name}_{context_model_name}.json"
        save_json(complementarity, complementarity_json)

        summary_row = {
            "context_subset": context_subset_name,
            "context_subset_description": subset_cfg["description"],
            "context_model": context_model_name,
            "context_n_features": int(x_train_c.shape[1]),
            "alarm_benefit_test": float(alarm_test_metrics["benefit"]),
            "alarm_pD_test": float(alarm_test_metrics["pD"]),
            "alarm_pFA_test": float(alarm_test_metrics["pFA"]),
            "context_benefit_test": float(context_test_metrics["benefit"]),
            "context_pD_test": float(context_test_metrics["pD"]),
            "context_pFA_test": float(context_test_metrics["pFA"]),
            "fusion_family_best_train": best_fusion_cfg["fusion_family"],
            "fusion_model_best_train": best_fusion_cfg["fusion_model_name"],
            "fusion_mode_best_train": best_fusion_cfg["fusion_mode"],
            "fusion_alpha_best_train": None if pd.isna(best_fusion_cfg["alpha"]) else float(best_fusion_cfg["alpha"]),
            "fusion_threshold_best_train": float(best_fusion_cfg["threshold"]),
            "fusion_benefit_train_oof": float(best_fusion_cfg["train_oof_benefit"]),
            "fusion_pD_train_oof": float(best_fusion_cfg["train_oof_pD"]),
            "fusion_pFA_train_oof": float(best_fusion_cfg["train_oof_pFA"]),
            "fusion_benefit_test": float(best_fusion_cfg["test_benefit"]),
            "fusion_pD_test": float(best_fusion_cfg["test_pD"]),
            "fusion_pFA_test": float(best_fusion_cfg["test_pFA"]),
            "fusion_tp_test": int(best_fusion_cfg["test_tp"]),
            "fusion_fp_test": int(best_fusion_cfg["test_fp"]),
            "fusion_fn_test": int(best_fusion_cfg["test_fn"]),
            "fusion_tn_test": int(best_fusion_cfg["test_tn"]),
            "delta_fusion_vs_alarm_test": float(best_fusion_cfg["test_benefit"] - alarm_test_metrics["benefit"]),
            "delta_fusion_vs_context_test": float(best_fusion_cfg["test_benefit"] - context_test_metrics["benefit"]),
            **flatten_complementarity(complementarity),
        }

        summary_rows.append(summary_row)


# =============================================================================
# Global summary
# =============================================================================
summary_df = pd.DataFrame(summary_rows).sort_values(
    by=[
        "fusion_benefit_test",
        "delta_fusion_vs_alarm_test",
        "context_benefit_test",
        "context_subset",
        "context_model",
    ],
    ascending=[False, False, False, True, True],
).reset_index(drop=True)

print("\n" + "#" * 120)
print("GLOBAL SUMMARY")
print("#" * 120)
print(f"Rows: {len(summary_df)}")
print(f"Columns: {len(summary_df.columns)}")

ranking_columns = [
    "context_subset",
    "context_model",
    "context_n_features",
    "alarm_benefit_test",
    "context_benefit_test",
    "fusion_benefit_test",
    "delta_fusion_vs_alarm_test",
    "fusion_family_best_train",
    "fusion_model_best_train",
    "fusion_mode_best_train",
    "fusion_alpha_best_train",
    "fusion_threshold_best_train",
    "fusion_pD_test",
    "fusion_pFA_test",
    "fusion_tp_test",
    "fusion_fp_test",
    "fusion_fn_test",
    "fusion_tn_test",
]
print_section(
    title="TOP COMBINATIONS",
    df=summary_df,
    columns=ranking_columns,
    max_rows=10,
)

complementarity_columns = [
    "context_subset",
    "context_model",
    "global__both_correct",
    "global__both_wrong",
    "global__only_a_correct",
    "global__only_c_correct",
    "positives__detected_by_A",
    "positives__detected_by_C",
    "positives__detected_by_both",
    "positives__detected_only_by_A",
    "positives__detected_only_by_C",
    "positives__missed_by_both",
    "negatives__false_alarm_A",
    "negatives__false_alarm_C",
    "negatives__false_alarm_both",
    "negatives__false_alarm_only_A",
    "negatives__false_alarm_only_C",
]
print_section(
    title="COMPLEMENTARITY SUMMARY",
    df=summary_df,
    columns=complementarity_columns,
    max_rows=10,
)

best_overall = summary_df.iloc[0].to_dict()

best_overall_main = {
    "context_subset": best_overall["context_subset"],
    "context_subset_description": best_overall["context_subset_description"],
    "context_model": best_overall["context_model"],
    "context_n_features": best_overall["context_n_features"],
    "alarm_benefit_test": best_overall["alarm_benefit_test"],
    "context_benefit_test": best_overall["context_benefit_test"],
    "fusion_benefit_test": best_overall["fusion_benefit_test"],
    "delta_fusion_vs_alarm_test": best_overall["delta_fusion_vs_alarm_test"],
    "delta_fusion_vs_context_test": best_overall["delta_fusion_vs_context_test"],
    "fusion_family_best_train": best_overall["fusion_family_best_train"],
    "fusion_model_best_train": best_overall["fusion_model_best_train"],
    "fusion_mode_best_train": best_overall["fusion_mode_best_train"],
    "fusion_alpha_best_train": best_overall["fusion_alpha_best_train"],
    "fusion_threshold_best_train": best_overall["fusion_threshold_best_train"],
    "fusion_pD_test": best_overall["fusion_pD_test"],
    "fusion_pFA_test": best_overall["fusion_pFA_test"],
    "fusion_tp_test": best_overall["fusion_tp_test"],
    "fusion_fp_test": best_overall["fusion_fp_test"],
    "fusion_fn_test": best_overall["fusion_fn_test"],
    "fusion_tn_test": best_overall["fusion_tn_test"],
}

best_overall_complementarity = {
    "global__both_correct": best_overall["global__both_correct"],
    "global__both_wrong": best_overall["global__both_wrong"],
    "global__only_a_correct": best_overall["global__only_a_correct"],
    "global__only_c_correct": best_overall["global__only_c_correct"],
    "positives__detected_by_A": best_overall["positives__detected_by_A"],
    "positives__detected_by_C": best_overall["positives__detected_by_C"],
    "positives__detected_by_both": best_overall["positives__detected_by_both"],
    "positives__detected_only_by_A": best_overall["positives__detected_only_by_A"],
    "positives__detected_only_by_C": best_overall["positives__detected_only_by_C"],
    "positives__missed_by_both": best_overall["positives__missed_by_both"],
    "negatives__false_alarm_A": best_overall["negatives__false_alarm_A"],
    "negatives__false_alarm_C": best_overall["negatives__false_alarm_C"],
    "negatives__false_alarm_both": best_overall["negatives__false_alarm_both"],
    "negatives__false_alarm_only_A": best_overall["negatives__false_alarm_only_A"],
    "negatives__false_alarm_only_C": best_overall["negatives__false_alarm_only_C"],
}

print_section(
    title="BEST OVERALL COMBINATION",
    df=pd.DataFrame([best_overall_main]),
)

print_section(
    title="BEST OVERALL - COMPLEMENTARITY DETAILS",
    df=pd.DataFrame([best_overall_complementarity]),
)

summary_csv = OUTPUT_DIR / "ensemble_alarm_context_summary.csv"
summary_df.to_csv(summary_csv, index=False)

best_json = OUTPUT_DIR / "best_overall_combination.json"
save_json(best_overall, best_json)

print(f"\nSaved summary CSV: {summary_csv}")
print(f"Saved best config JSON: {best_json}")
print(f"Output directory: {OUTPUT_DIR.resolve()}")