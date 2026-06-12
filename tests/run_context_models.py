#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Short battery to compare alarm features, context features, and mixed subsets
across several fixed model configurations.

Supported subset modes
----------------------
- A: alarm-only features
- C: context-only features
- A+...: alarm base plus selected context features

This script assumes:
- one pickle with alarm-only encoded data
- one pickle with full alarm+context encoded data

The script evaluates each subset with a fixed set of models and saves the
complete results to CSV.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE_DIR = Path("models/uc3m_model/encoding")
PKL_NO_CONTEXT = BASE_DIR / "coded_data_dataset_2025_febrero_esc_no_context.pkl"
PKL_FULL_CONTEXT = BASE_DIR / "coded_data_dataset_2025_febrero_esc_6h_tram+proj+soc.pkl"


# ---------------------------------------------------------------------
# Fixed model configurations
# ---------------------------------------------------------------------
IR_TRAIN = 48731 / 230

MODEL_CONFIGS = {
    "LGBM": {
        "class": LGBMClassifier,
        "params": {
            "boosting_type": "gbdt",
            "max_depth": -1,
            "force_col_wise": True,
            "verbosity": -1,
            "random_state": 42,
            "n_jobs": 1,
            "is_unbalance": True,
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 50,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "min_child_samples": 20,
        },
    },
    "XGB": {
        "class": XGBClassifier,
        "params": {
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": 1,
            "tree_method": "hist",
            "scale_pos_weight": IR_TRAIN,
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 6,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "min_child_weight": 1,
            "gamma": 0.1,
        },
    },
    "LogRegL2": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 3000,
            "tol": 1e-4,
            "n_jobs": 1,
            "C": 10.0,
            "penalty": "l2",
            "solver": "lbfgs",
        },
    },
    "SGDClassifier_LR": {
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
    "RF": {
        "class": RandomForestClassifier,
        "params": {
            "n_estimators": 200,
            "max_depth": 30,
            "min_samples_split": 2,
            "n_jobs": 1,
            "class_weight": "balanced",
            "random_state": 42,
        },
    },
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def load_coded_data(pkl_path):
    """
    Load the first fold from a coded_data pickle, including external sample weights.

    Parameters
    ----------
    pkl_path : Path
        Path to the coded_data pickle.

    Returns
    -------
    dict
        Dictionary containing train/test matrices, labels, coding labels,
        and train/test metadata dataframes.
    """
    with open(pkl_path, "rb") as f:
        coded = pickle.load(f)

    return {
        "x_train": coded[0][0],
        "x_test": coded[1][0],
        "y_train": coded[2][0].ravel(),
        "y_test": coded[3][0].ravel(),
        "coding_labels": list(coded[5][0]),
        "df_train": coded[7][0].copy(),
        "df_test": coded[8][0].copy(),
    }


def build_label_index(labels):
    """
    Build a mapping from label name to column index.

    Parameters
    ----------
    labels : list
        Ordered feature labels.

    Returns
    -------
    dict
        Mapping label -> column index.
    """
    return {label: idx for idx, label in enumerate(labels)}


def extract_columns(x, labels, selected_labels):
    """
    Extract selected columns from a feature matrix in the requested order.

    Parameters
    ----------
    x : np.ndarray
        Feature matrix.
    labels : list
        Full ordered label list.
    selected_labels : list
        Labels to extract.

    Returns
    -------
    np.ndarray
        Matrix with selected columns.
    """
    if len(selected_labels) == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float32)

    idx_map = build_label_index(labels)
    indices = [idx_map[label] for label in selected_labels]
    return x[:, indices]


def get_non_context_labels(labels):
    """
    Return all non-context labels.

    Parameters
    ----------
    labels : list
        Full ordered label list.

    Returns
    -------
    list
        Labels that do not start with 'ctx_'.
    """
    return [label for label in labels if not label.startswith("ctx_")]


def get_context_labels(labels):
    """
    Return all context labels.

    Parameters
    ----------
    labels : list
        Full ordered label list.

    Returns
    -------
    list
        Labels that start with 'ctx_'.
    """
    return [label for label in labels if label.startswith("ctx_")]


def build_alarm_only_matrix(no_ctx_data):
    """
    Build the alarm-only matrix.

    Parameters
    ----------
    no_ctx_data : dict
        Loaded alarm-only coded data.

    Returns
    -------
    tuple
        x_train, x_test, final_labels
    """
    non_ctx_labels = get_non_context_labels(no_ctx_data["coding_labels"])

    x_train = extract_columns(
        no_ctx_data["x_train"],
        no_ctx_data["coding_labels"],
        non_ctx_labels,
    )
    x_test = extract_columns(
        no_ctx_data["x_test"],
        no_ctx_data["coding_labels"],
        non_ctx_labels,
    )

    return (
        x_train.astype(np.float32, copy=False),
        x_test.astype(np.float32, copy=False),
        list(non_ctx_labels),
    )


def build_context_only_matrix(full_ctx_data, selected_ctx_labels):
    """
    Build a context-only matrix.

    Parameters
    ----------
    full_ctx_data : dict
        Loaded full alarm+context coded data.
    selected_ctx_labels : list
        Context labels to keep.

    Returns
    -------
    tuple
        x_train, x_test, final_labels
    """
    x_train = extract_columns(
        full_ctx_data["x_train"],
        full_ctx_data["coding_labels"],
        selected_ctx_labels,
    )
    x_test = extract_columns(
        full_ctx_data["x_test"],
        full_ctx_data["coding_labels"],
        selected_ctx_labels,
    )

    return (
        x_train.astype(np.float32, copy=False),
        x_test.astype(np.float32, copy=False),
        list(selected_ctx_labels),
    )


def build_mixed_matrix(no_ctx_data, full_ctx_data, selected_ctx_labels):
    """
    Build a matrix with alarm-only base features plus selected context features.

    Parameters
    ----------
    no_ctx_data : dict
        Loaded alarm-only coded data.
    full_ctx_data : dict
        Loaded full alarm+context coded data.
    selected_ctx_labels : list
        Context labels to append to the alarm base.

    Returns
    -------
    tuple
        x_train, x_test, final_labels
    """
    x_train_base, x_test_base, non_ctx_labels = build_alarm_only_matrix(no_ctx_data)

    if not selected_ctx_labels:
        return x_train_base, x_test_base, list(non_ctx_labels)

    x_train_ctx, x_test_ctx, _ = build_context_only_matrix(full_ctx_data, selected_ctx_labels)

    x_train = np.hstack([x_train_base, x_train_ctx]).astype(np.float32, copy=False)
    x_test = np.hstack([x_test_base, x_test_ctx]).astype(np.float32, copy=False)
    final_labels = list(non_ctx_labels) + list(selected_ctx_labels)

    return x_train, x_test, final_labels


def build_subset_matrix(no_ctx_data, full_ctx_data, subset_name, selected_ctx_labels):
    """
    Build the feature matrix for one subset specification.

    Rules
    -----
    - 'A' prefix    -> alarm base + optional context
    - 'C' prefix    -> context only

    Parameters
    ----------
    no_ctx_data : dict
        Loaded alarm-only coded data.
    full_ctx_data : dict
        Loaded full alarm+context coded data.
    subset_name : str
        Subset identifier.
    selected_ctx_labels : list
        Context labels for that subset.

    Returns
    -------
    tuple
        x_train, x_test, final_labels
    """
    if subset_name == "A":
        return build_alarm_only_matrix(no_ctx_data)

    if subset_name.startswith("A+"):
        return build_mixed_matrix(no_ctx_data, full_ctx_data, selected_ctx_labels)

    if subset_name.startswith("C"):
        return build_context_only_matrix(full_ctx_data, selected_ctx_labels)

    raise ValueError(f"Unsupported subset name: {subset_name}")


def evaluate_model(model_name, model_spec, x_train, x_test, y_train, y_test, cw_train, subset_name):
    """
    Train and evaluate one model on one feature subset using external sample weights.

    Parameters
    ----------
    model_name : str
        Model identifier.
    model_spec : dict
        Dictionary with estimator class and fixed parameters.
    x_train : np.ndarray
        Training matrix.
    x_test : np.ndarray
        Test matrix.
    y_train : np.ndarray
        Training labels.
    y_test : np.ndarray
        Test labels.
    cw_train : np.ndarray
        External sample weights for training instances.
    subset_name : str
        Subset identifier.

    Returns
    -------
    dict
        Evaluation row with metrics and confusion counts.
    """
    model = model_spec["class"](**model_spec["params"])
    model.fit(x_train, y_train, sample_weight=cw_train)

    y_pred = model.predict(x_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    benefit = balanced_accuracy_score(y_test, y_pred)
    p_d = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    p_fa = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "model": model_name,
        "subset": subset_name,
        "n_features": int(x_train.shape[1]),
        "benefit": float(benefit),
        "pD": float(p_d),
        "pFA": float(p_fa),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------
no_ctx_data = load_coded_data(PKL_NO_CONTEXT)
full_ctx_data = load_coded_data(PKL_FULL_CONTEXT)

cw_train = np.asarray(no_ctx_data["df_train"]["weight"].to_numpy(), dtype=np.float64)
cw_train_full = np.asarray(full_ctx_data["df_train"]["weight"].to_numpy(), dtype=np.float64)

if not np.allclose(cw_train, cw_train_full):
    raise ValueError("cw_train differs between pickles")

if not np.array_equal(no_ctx_data["y_train"], full_ctx_data["y_train"]):
    raise ValueError("y_train differs between pickles")
if not np.array_equal(no_ctx_data["y_test"], full_ctx_data["y_test"]):
    raise ValueError("y_test differs between pickles")

y_train = no_ctx_data["y_train"]
y_test = no_ctx_data["y_test"]

ctx_labels = get_context_labels(full_ctx_data["coding_labels"])

ctx_soc = [c for c in ctx_labels if c.startswith("ctx_soc_")]
ctx_proj = [c for c in ctx_labels if c.startswith("ctx_proyecto_")]
ctx_tram = [c for c in ctx_labels if c.startswith("ctx_tramitador_")]

# ---------------------------------------------------------------------
# Subsets to compare
# ---------------------------------------------------------------------
subsets = {
    # Alarm-only and alarm+context
    "A": [],
    "A+FULL_CTX": ctx_labels,
    "A+SOC_ONLY": ctx_soc,
    "A+PROY_ONLY": ctx_proj,
    "A+TRAM_ONLY": ctx_tram,
    "A+ctx_proyecto_interarrival_max": ["ctx_proyecto_interarrival_max"],
    "A+ctx_proyecto_interarrival_median": ["ctx_proyecto_interarrival_median"],
    "A+ctx_tramitador_interarrival_max": ["ctx_tramitador_interarrival_max"],
    "A+ctx_proj_max+median": [
        "ctx_proyecto_interarrival_max",
        "ctx_proyecto_interarrival_median",
    ],
    "A+ctx_proj_max+tram_max": [
        "ctx_proyecto_interarrival_max",
        "ctx_tramitador_interarrival_max",
    ],
    "A+ctx_proj_max+proj_median+tram_max": [
        "ctx_proyecto_interarrival_max",
        "ctx_proyecto_interarrival_median",
        "ctx_tramitador_interarrival_max",
    ],

    # Context-only blocks
    "C+FULL_CTX": ctx_labels,
    "C+SOC_ONLY": ctx_soc,
    "C+PROY_ONLY": ctx_proj,
    "C+TRAM_ONLY": ctx_tram,

    # Context-only isolated variables
    "C+ctx_soc_alarm_count": ["ctx_soc_alarm_count"],
    "C+ctx_soc_count_mean": ["ctx_soc_count_mean"],
    "C+ctx_soc_count_max": ["ctx_soc_count_max"],
    "C+ctx_soc_count_min": ["ctx_soc_count_min"],
    "C+ctx_soc_count_std": ["ctx_soc_count_std"],
    "C+ctx_soc_count_median": ["ctx_soc_count_median"],

    "C+ctx_proyecto_interarrival_mean": ["ctx_proyecto_interarrival_mean"],
    "C+ctx_proyecto_interarrival_max": ["ctx_proyecto_interarrival_max"],
    "C+ctx_proyecto_interarrival_min": ["ctx_proyecto_interarrival_min"],
    "C+ctx_proyecto_interarrival_std": ["ctx_proyecto_interarrival_std"],
    "C+ctx_proyecto_interarrival_median": ["ctx_proyecto_interarrival_median"],

    "C+ctx_tramitador_interarrival_mean": ["ctx_tramitador_interarrival_mean"],
    "C+ctx_tramitador_interarrival_max": ["ctx_tramitador_interarrival_max"],
    "C+ctx_tramitador_interarrival_min": ["ctx_tramitador_interarrival_min"],
    "C+ctx_tramitador_interarrival_std": ["ctx_tramitador_interarrival_std"],
    "C+ctx_tramitador_interarrival_median": ["ctx_tramitador_interarrival_median"],
}

results = []

for subset_name, selected_ctx in subsets.items():
    x_train, x_test, _ = build_subset_matrix(
        no_ctx_data=no_ctx_data,
        full_ctx_data=full_ctx_data,
        subset_name=subset_name,
        selected_ctx_labels=selected_ctx,
    )

    for model_name, model_spec in MODEL_CONFIGS.items():
        row = evaluate_model(
            model_name=model_name,
            model_spec=model_spec,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            cw_train=cw_train,
            subset_name=subset_name,
        )
        results.append(row)

        print(
            f"{model_name:16s} | {subset_name:35s} | "
            f"benefit={row['benefit']:.6f} | pD={row['pD']:.4f} | pFA={row['pFA']:.4f}"
        )

results_df = pd.DataFrame(results)

# ---------------------------------------------------------------------
# Deltas versus baseline inside each model
# ---------------------------------------------------------------------
baseline_a_df = results_df[results_df["subset"] == "A"][["model", "benefit"]].rename(
    columns={"benefit": "benefit_A"}
)
results_df = results_df.merge(baseline_a_df, on="model", how="left")
results_df["delta_vs_A"] = results_df["benefit"] - results_df["benefit_A"]

baseline_c_df = results_df[results_df["subset"] == "C+FULL_CTX"][["model", "benefit"]].rename(
    columns={"benefit": "benefit_C_full"}
)
results_df = results_df.merge(baseline_c_df, on="model", how="left")
results_df["delta_vs_C_full"] = results_df["benefit"] - results_df["benefit_C_full"]

results_df = results_df.sort_values(
    by=["model", "benefit", "subset"],
    ascending=[True, False, True],
).reset_index(drop=True)

print("\n=== FULL RESULTS ===")
print(results_df.to_string(index=False))

print("\n=== BEST SUBSET PER MODEL ===")
best_per_model = results_df.groupby("model", as_index=False).first()
print(best_per_model.to_string(index=False))

print("\n=== BEST CONTEXT-ONLY SUBSET PER MODEL ===")
ctx_only_df = results_df[results_df["subset"].str.startswith("C+")].copy()
best_ctx_per_model = ctx_only_df.groupby("model", as_index=False).first()
print(best_ctx_per_model.to_string(index=False))

results_df.to_csv("context_short_battery_models_extended.csv", index=False)
print("\nSaved: context_short_battery_models_extended.csv")