#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multimodel context ablation study for alarm-only, context-only, and mixed inputs.

This script evaluates contextual utility using two already encoded pickles:

- no-context pickle: intrinsic alarm features only (A)
- context-only pickle: contextual features only (C)

The mixed representation (A+C) is built in memory to avoid generating an
additional merged pickle.

Study design
------------
For each selected model, the script evaluates:

1) Base representations
   - A_only
   - C_only_all
   - AC_all

2) Context ablation by entity
   - C_only_soc
   - C_only_proyecto
   - C_only_tramitador
   - C_only_tram_proj
   - C_only_tram_soc
   - C_only_proj_soc
   - AC_soc
   - AC_proyecto
   - AC_tramitador
   - AC_tram_proj
   - AC_tram_soc
   - AC_proj_soc

3) Context ablation by statistic family
   - C_only_count
   - C_only_interarrival
   - C_only_severity
   - C_only_no_severity
   - AC_count
   - AC_interarrival
   - AC_severity
   - AC_no_severity

4) Fine-grained variable analysis
   - AC_add_<ctx_var>
   - C_drop_<ctx_var>
   - AC_drop_<ctx_var>

Methodological safeguards
-------------------------
- Explicit alignment validation between both pickles.
- Alarm columns are always taken from the no-context pickle.
- Context columns are always taken from the context-only pickle.
- External training sample weights are always used.
- Feature subsets preserve original column order.

Outputs
-------
- context_ablation_multimodel_detailed.csv
- context_ablation_multimodel_summary.csv
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier

from sklearn.metrics import balanced_accuracy_score, confusion_matrix


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
BASE_DIR = Path("models/uc3m_model/encoding")
PKL_NO_CONTEXT = BASE_DIR / "coded_data_dataset_2025_febrero_esc_no_context.pkl"
PKL_CONTEXT_ONLY = BASE_DIR / "coded_data_dataset_2025_febrero_esc_4h_tram+proj+soc_CTXONLY.pkl"


# ---------------------------------------------------------------------
# Fixed model configurations
# ---------------------------------------------------------------------
MODEL_CONFIGS = {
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
    "LogisticRegression_L2": {
        "class": LogisticRegression,
        "params": {
            "random_state": 42,
            "class_weight": "balanced",
            "max_iter": 3000,
            "tol": 1e-4,
            "n_jobs": 1,
            "C": 100.0,
            "penalty": "l2",
            "solver": "lbfgs",
        },
    },
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def load_coded_data(pkl_path):
    """
    Load the first fold from a coded_data pickle.

    Parameters
    ----------
    pkl_path : Path
        Path to the coded_data pickle.

    Returns
    -------
    dict
        Dictionary containing train/test matrices, labels, coding labels,
        train/test metadata, and external sample weights.
    """
    with open(pkl_path, "rb") as f:
        coded = pickle.load(f)

    df_train = coded[7][0].copy()
    df_test = coded[8][0].copy()

    if "weight" not in df_train.columns:
        raise ValueError(f"'weight' column not found in training metadata: {pkl_path}")

    return {
        "x_train": np.asarray(coded[0][0], dtype=np.float32),
        "x_test": np.asarray(coded[1][0], dtype=np.float32),
        "y_train": np.asarray(coded[2][0]).ravel(),
        "y_test": np.asarray(coded[3][0]).ravel(),
        "coding_labels": list(coded[5][0]),
        "df_train": df_train,
        "df_test": df_test,
        "w_train": df_train["weight"].to_numpy(dtype=np.float64, copy=True),
    }


def validate_alignment(alarm_data, ctx_data):
    """
    Validate row alignment between alarm-only and context-only coded datasets.

    Parameters
    ----------
    alarm_data : dict
        Loaded alarm-only dataset.
    ctx_data : dict
        Loaded context-only dataset.

    Raises
    ------
    ValueError
        If labels, rows, timestamps, ids, or weights are not aligned.
    """
    if not np.array_equal(alarm_data["y_train"], ctx_data["y_train"]):
        raise ValueError("y_train differs between alarm and context pickles")

    if not np.array_equal(alarm_data["y_test"], ctx_data["y_test"]):
        raise ValueError("y_test differs between alarm and context pickles")

    train_cols = ["id_alerta", "@timestamp0", "weight"]
    test_cols = ["id_alerta", "@timestamp0"]

    for col in train_cols:
        if col not in alarm_data["df_train"].columns or col not in ctx_data["df_train"].columns:
            raise ValueError(f"Missing alignment column '{col}' in df_train")

    for col in test_cols:
        if col not in alarm_data["df_test"].columns or col not in ctx_data["df_test"].columns:
            raise ValueError(f"Missing alignment column '{col}' in df_test")

    train_a = alarm_data["df_train"][train_cols].reset_index(drop=True).copy()
    train_c = ctx_data["df_train"][train_cols].reset_index(drop=True).copy()

    test_a = alarm_data["df_test"][test_cols].reset_index(drop=True).copy()
    test_c = ctx_data["df_test"][test_cols].reset_index(drop=True).copy()

    train_a["@timestamp0"] = pd.to_datetime(train_a["@timestamp0"])
    train_c["@timestamp0"] = pd.to_datetime(train_c["@timestamp0"])
    test_a["@timestamp0"] = pd.to_datetime(test_a["@timestamp0"])
    test_c["@timestamp0"] = pd.to_datetime(test_c["@timestamp0"])

    if not train_a.equals(train_c):
        mismatch_mask = (
            (train_a["id_alerta"] != train_c["id_alerta"]) |
            (train_a["@timestamp0"] != train_c["@timestamp0"]) |
            (~np.isclose(train_a["weight"].to_numpy(), train_c["weight"].to_numpy()))
        )
        mismatch_idx = np.where(mismatch_mask.to_numpy())[0][:10]
        raise ValueError(
            "Train alignment differs between alarm and context pickles. "
            f"First mismatch positions: {mismatch_idx.tolist()}"
        )

    if not test_a.equals(test_c):
        mismatch_mask = (
            (test_a["id_alerta"] != test_c["id_alerta"]) |
            (test_a["@timestamp0"] != test_c["@timestamp0"])
        )
        mismatch_idx = np.where(mismatch_mask.to_numpy())[0][:10]
        raise ValueError(
            "Test alignment differs between alarm and context pickles. "
            f"First mismatch positions: {mismatch_idx.tolist()}"
        )

    if not np.allclose(alarm_data["w_train"], ctx_data["w_train"]):
        raise ValueError("w_train differs between alarm and context pickles")


def build_label_index(coding_labels):
    """
    Build a dictionary from feature label to column index.

    Parameters
    ----------
    coding_labels : list
        Ordered feature labels.

    Returns
    -------
    dict
        Mapping from label to column index.
    """
    return {label: idx for idx, label in enumerate(coding_labels)}


def extract_columns(x, labels, selected_labels):
    """
    Extract selected columns from a matrix preserving the requested order.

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
    missing = [label for label in selected_labels if label not in idx_map]
    if missing:
        raise ValueError(f"Requested labels not found: {missing[:10]}")

    indices = [idx_map[label] for label in selected_labels]
    return x[:, indices].astype(np.float32, copy=False)


def get_alarm_labels(labels):
    """
    Return intrinsic alarm labels.

    Parameters
    ----------
    labels : list
        Full ordered label list.

    Returns
    -------
    list
        Ordered alarm feature labels.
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
        Ordered context labels.
    """
    return [label for label in labels if label.startswith("ctx_")]


def build_alarm_only_matrix(alarm_data):
    """
    Build alarm-only matrices.

    Parameters
    ----------
    alarm_data : dict
        Loaded alarm-only dataset.

    Returns
    -------
    tuple
        x_train, x_test, labels, w_train
    """
    alarm_labels = get_alarm_labels(alarm_data["coding_labels"])

    x_train = extract_columns(
        alarm_data["x_train"],
        alarm_data["coding_labels"],
        alarm_labels,
    )
    x_test = extract_columns(
        alarm_data["x_test"],
        alarm_data["coding_labels"],
        alarm_labels,
    )

    return x_train, x_test, list(alarm_labels), alarm_data["w_train"]


def build_context_only_matrix(ctx_data, selected_ctx_labels):
    """
    Build context-only matrices.

    Parameters
    ----------
    ctx_data : dict
        Loaded context-only dataset.
    selected_ctx_labels : list
        Context labels to keep.

    Returns
    -------
    tuple
        x_train, x_test, labels, w_train
    """
    x_train = extract_columns(
        ctx_data["x_train"],
        ctx_data["coding_labels"],
        selected_ctx_labels,
    )
    x_test = extract_columns(
        ctx_data["x_test"],
        ctx_data["coding_labels"],
        selected_ctx_labels,
    )

    return x_train, x_test, list(selected_ctx_labels), ctx_data["w_train"]


def build_mixed_matrix(alarm_data, ctx_data, selected_ctx_labels):
    """
    Build a mixed matrix from alarm features plus selected context columns.

    Parameters
    ----------
    alarm_data : dict
        Loaded alarm-only dataset.
    ctx_data : dict
        Loaded context-only dataset.
    selected_ctx_labels : list
        Context labels to append.

    Returns
    -------
    tuple
        x_train, x_test, labels, w_train
    """
    x_train_alarm, x_test_alarm, alarm_labels, w_train = build_alarm_only_matrix(alarm_data)

    if len(selected_ctx_labels) == 0:
        return x_train_alarm, x_test_alarm, list(alarm_labels), w_train

    x_train_ctx = extract_columns(
        ctx_data["x_train"],
        ctx_data["coding_labels"],
        selected_ctx_labels,
    )
    x_test_ctx = extract_columns(
        ctx_data["x_test"],
        ctx_data["coding_labels"],
        selected_ctx_labels,
    )

    x_train = np.hstack([x_train_alarm, x_train_ctx]).astype(np.float32, copy=False)
    x_test = np.hstack([x_test_alarm, x_test_ctx]).astype(np.float32, copy=False)
    labels = list(alarm_labels) + list(selected_ctx_labels)

    return x_train, x_test, labels, w_train


def evaluate_subset(model_name, model_spec, x_train, x_test, y_train, y_test, w_train, subset_name):
    """
    Train and evaluate one model on one feature subset.

    Parameters
    ----------
    model_name : str
        Model identifier.
    model_spec : dict
        Dictionary with estimator class and parameters.
    x_train : np.ndarray
        Training matrix.
    x_test : np.ndarray
        Test matrix.
    y_train : np.ndarray
        Training labels.
    y_test : np.ndarray
        Test labels.
    w_train : np.ndarray
        External training sample weights.
    subset_name : str
        Human-readable subset name.

    Returns
    -------
    dict
        Evaluation summary.
    """
    model = model_spec["class"](**model_spec["params"])
    model.fit(x_train, y_train, sample_weight=w_train)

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


def print_result_row(row):
    """
    Print one compact result row.

    Parameters
    ----------
    row : dict
        Result dictionary.
    """
    print(
        f"{row['model']:22s} | {row['subset']:28s} | "
        f"n={row['n_features']:4d} | benefit={row['benefit']:.6f} | "
        f"pD={row['pD']:.4f} | pFA={row['pFA']:.4f}"
    )


def get_entity_groups(ctx_labels):
    """
    Build context groups by entity prefix.

    Parameters
    ----------
    ctx_labels : list
        Ordered context labels.

    Returns
    -------
    dict
        Mapping from group name to ordered label list.
    """
    groups = {
        "soc": [c for c in ctx_labels if c.startswith("ctx_soc_")],
        "proyecto": [c for c in ctx_labels if c.startswith("ctx_proyecto_")],
        "tramitador": [c for c in ctx_labels if c.startswith("ctx_tramitador_")],
    }

    groups["tram_proj"] = groups["tramitador"] + groups["proyecto"]
    groups["tram_soc"] = groups["tramitador"] + groups["soc"]
    groups["proj_soc"] = groups["proyecto"] + groups["soc"]

    return groups


def get_stat_groups(ctx_labels):
    """
    Build context groups by statistic family using feature name patterns.

    Parameters
    ----------
    ctx_labels : list
        Ordered context labels.

    Returns
    -------
    dict
        Mapping from group name to ordered label list.
    """
    count_cols = [c for c in ctx_labels if "_count" in c]
    interarrival_cols = [c for c in ctx_labels if "_interarrival_" in c]
    severity_cols = [c for c in ctx_labels if "_severity_" in c]
    no_severity_cols = [c for c in ctx_labels if "_severity_" not in c]

    groups = {
        "count": count_cols,
        "interarrival": interarrival_cols,
        "severity": severity_cols,
        "no_severity": no_severity_cols,
    }

    return groups


def run_one_experiment(results, mode, subset_name, model_name, model_spec,
                       alarm_data, ctx_data, y_train, y_test, selected_ctx_labels):
    """
    Run one experiment and append its result.

    Parameters
    ----------
    results : list
        Accumulator of result dictionaries.
    mode : str
        One of 'A', 'C', or 'AC'.
    subset_name : str
        Human-readable subset name.
    model_name : str
        Model identifier.
    model_spec : dict
        Model class and parameters.
    alarm_data : dict
        Alarm-only dataset.
    ctx_data : dict
        Context-only dataset.
    y_train : np.ndarray
        Training labels.
    y_test : np.ndarray
        Test labels.
    selected_ctx_labels : list
        Context labels used in this experiment.
    """
    if mode == "A":
        xtr, xte, _, wtr = build_alarm_only_matrix(alarm_data)
    elif mode == "C":
        xtr, xte, _, wtr = build_context_only_matrix(ctx_data, selected_ctx_labels)
    elif mode == "AC":
        xtr, xte, _, wtr = build_mixed_matrix(alarm_data, ctx_data, selected_ctx_labels)
    else:
        raise ValueError(f"Unsupported mode '{mode}'")

    row = evaluate_subset(
        model_name=model_name,
        model_spec=model_spec,
        x_train=xtr,
        x_test=xte,
        y_train=y_train,
        y_test=y_test,
        w_train=wtr,
        subset_name=subset_name,
    )
    results.append(row)
    print_result_row(row)


def build_summary_tables(results_df):
    """
    Build compact summary tables from the full ablation results.

    Parameters
    ----------
    results_df : pd.DataFrame
        Full ablation results.

    Returns
    -------
    dict
        Dictionary of summary dataframes.
    """
    sort_cols = ["model", "benefit", "pD", "pFA", "subset"]
    sort_orders = [True, False, False, True, True]

    best_overall = (
        results_df.sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    best_c_only = (
        results_df[results_df["subset"].str.startswith("C_only_")]
        .sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    best_ac = (
        results_df[results_df["subset"].str.startswith("AC_")]
        .sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    best_ac_add = (
        results_df[results_df["subset"].str.startswith("AC_add_")]
        .sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    best_c_drop = (
        results_df[results_df["subset"].str.startswith("C_drop_")]
        .sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    best_ac_drop = (
        results_df[results_df["subset"].str.startswith("AC_drop_")]
        .sort_values(by=sort_cols, ascending=sort_orders)
        .groupby("model", as_index=False)
        .first()
    )

    return {
        "best_overall": best_overall,
        "best_c_only": best_c_only,
        "best_ac": best_ac,
        "best_ac_add": best_ac_add,
        "best_c_drop": best_c_drop,
        "best_ac_drop": best_ac_drop,
    }


def print_model_sections(results_df, model_name, top_k=15):
    """
    Print detailed ranked sections for one model.

    Parameters
    ----------
    results_df : pd.DataFrame
        Full ablation results.
    model_name : str
        Model to display.
    top_k : int
        Number of rows to show in ranked sections.
    """
    model_df = results_df[results_df["model"] == model_name].copy()

    print(f"\n{'=' * 110}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 110}")

    print("\n=== TOP RESULTS ===")
    print(model_df.head(top_k).to_string(index=False))

    print("\n=== BASE REPRESENTATIONS ===")
    base_mask = model_df["subset"].isin(["A_only", "C_only_all", "AC_all"])
    print(model_df.loc[base_mask].sort_values(
        by=["benefit", "pD", "pFA", "subset"],
        ascending=[False, False, True, True]
    ).to_string(index=False))

    print("\n=== ENTITY ABLATION ===")
    entity_mask = (
        model_df["subset"].str.startswith("C_only_soc") |
        model_df["subset"].str.startswith("C_only_proyecto") |
        model_df["subset"].str.startswith("C_only_tramitador") |
        model_df["subset"].str.startswith("C_only_tram_") |
        model_df["subset"].str.startswith("C_only_proj_") |
        model_df["subset"].str.startswith("AC_soc") |
        model_df["subset"].str.startswith("AC_proyecto") |
        model_df["subset"].str.startswith("AC_tramitador") |
        model_df["subset"].str.startswith("AC_tram_") |
        model_df["subset"].str.startswith("AC_proj_")
    )
    entity_df = model_df.loc[entity_mask].sort_values(
        by=["benefit", "pD", "pFA", "subset"],
        ascending=[False, False, True, True]
    )
    if len(entity_df) > 0:
        print(entity_df.to_string(index=False))

    print("\n=== STATISTIC FAMILY ABLATION ===")
    stat_mask = (
        model_df["subset"].str.startswith("C_only_count") |
        model_df["subset"].str.startswith("C_only_interarrival") |
        model_df["subset"].str.startswith("C_only_severity") |
        model_df["subset"].str.startswith("C_only_no_severity") |
        model_df["subset"].str.startswith("AC_count") |
        model_df["subset"].str.startswith("AC_interarrival") |
        model_df["subset"].str.startswith("AC_severity") |
        model_df["subset"].str.startswith("AC_no_severity")
    )
    stat_df = model_df.loc[stat_mask].sort_values(
        by=["benefit", "pD", "pFA", "subset"],
        ascending=[False, False, True, True]
    )
    if len(stat_df) > 0:
        print(stat_df.to_string(index=False))

    print("\n=== BEST INDIVIDUAL ADDITIONS TO A ===")
    add_mask = model_df["subset"].str.startswith("AC_add_")
    print(model_df.loc[add_mask].head(top_k).to_string(index=False))

    print("\n=== BEST DROPS FROM C ===")
    c_drop_mask = model_df["subset"].str.startswith("C_drop_")
    print(model_df.loc[c_drop_mask].head(top_k).to_string(index=False))

    print("\n=== BEST DROPS FROM A+C ===")
    ac_drop_mask = model_df["subset"].str.startswith("AC_drop_")
    print(model_df.loc[ac_drop_mask].head(top_k).to_string(index=False))


def run_ablation_study():
    """
    Run the multimodel context ablation study.

    Returns
    -------
    pd.DataFrame
        Results table with deltas against A_only, C_only_all, and AC_all.
    """
    alarm_data = load_coded_data(PKL_NO_CONTEXT)
    ctx_data = load_coded_data(PKL_CONTEXT_ONLY)

    validate_alignment(alarm_data, ctx_data)

    y_train = alarm_data["y_train"]
    y_test = alarm_data["y_test"]

    alarm_labels = get_alarm_labels(alarm_data["coding_labels"])
    ctx_labels = get_context_labels(ctx_data["coding_labels"])

    if len(alarm_labels) == 0:
        raise ValueError("No alarm labels found in alarm-only pickle")

    if len(ctx_labels) == 0:
        raise ValueError("No context labels found in context-only pickle")

    entity_groups = get_entity_groups(ctx_labels)
    stat_groups = get_stat_groups(ctx_labels)

    results = []

    for model_name, model_spec in MODEL_CONFIGS.items():
        print(f"\n{'#' * 120}")
        print(f"RUNNING MODEL: {model_name}")
        print(f"{'#' * 120}")

        # -------------------------------------------------------------
        # Base representations
        # -------------------------------------------------------------
        run_one_experiment(
            results=results,
            mode="A",
            subset_name="A_only",
            model_name=model_name,
            model_spec=model_spec,
            alarm_data=alarm_data,
            ctx_data=ctx_data,
            y_train=y_train,
            y_test=y_test,
            selected_ctx_labels=[],
        )

        run_one_experiment(
            results=results,
            mode="C",
            subset_name="C_only_all",
            model_name=model_name,
            model_spec=model_spec,
            alarm_data=alarm_data,
            ctx_data=ctx_data,
            y_train=y_train,
            y_test=y_test,
            selected_ctx_labels=ctx_labels,
        )

        run_one_experiment(
            results=results,
            mode="AC",
            subset_name="AC_all",
            model_name=model_name,
            model_spec=model_spec,
            alarm_data=alarm_data,
            ctx_data=ctx_data,
            y_train=y_train,
            y_test=y_test,
            selected_ctx_labels=ctx_labels,
        )

        # -------------------------------------------------------------
        # Entity ablation
        # -------------------------------------------------------------
        for group_name, group_cols in entity_groups.items():
            if len(group_cols) == 0:
                continue

            run_one_experiment(
                results=results,
                mode="C",
                subset_name=f"C_only_{group_name}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=group_cols,
            )

            run_one_experiment(
                results=results,
                mode="AC",
                subset_name=f"AC_{group_name}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=group_cols,
            )

        # -------------------------------------------------------------
        # Statistic-family ablation
        # -------------------------------------------------------------
        for group_name, group_cols in stat_groups.items():
            if len(group_cols) == 0:
                continue

            run_one_experiment(
                results=results,
                mode="C",
                subset_name=f"C_only_{group_name}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=group_cols,
            )

            run_one_experiment(
                results=results,
                mode="AC",
                subset_name=f"AC_{group_name}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=group_cols,
            )

        # -------------------------------------------------------------
        # Individual addition of one context variable to A
        # -------------------------------------------------------------
        for ctx in ctx_labels:
            run_one_experiment(
                results=results,
                mode="AC",
                subset_name=f"AC_add_{ctx}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=[ctx],
            )

        # -------------------------------------------------------------
        # Leave-one-out from full context-only
        # -------------------------------------------------------------
        for ctx in ctx_labels:
            subset = [c for c in ctx_labels if c != ctx]
            run_one_experiment(
                results=results,
                mode="C",
                subset_name=f"C_drop_{ctx}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=subset,
            )

        # -------------------------------------------------------------
        # Leave-one-out from full mixed A+C
        # -------------------------------------------------------------
        for ctx in ctx_labels:
            subset = [c for c in ctx_labels if c != ctx]
            run_one_experiment(
                results=results,
                mode="AC",
                subset_name=f"AC_drop_{ctx}",
                model_name=model_name,
                model_spec=model_spec,
                alarm_data=alarm_data,
                ctx_data=ctx_data,
                y_train=y_train,
                y_test=y_test,
                selected_ctx_labels=subset,
            )

    results_df = pd.DataFrame(results)

    # Baseline references for delta analysis
    a_ref = results_df[results_df["subset"] == "A_only"][["model", "benefit"]].rename(
        columns={"benefit": "benefit_A_only"}
    )
    c_ref = results_df[results_df["subset"] == "C_only_all"][["model", "benefit"]].rename(
        columns={"benefit": "benefit_C_only_all"}
    )
    ac_ref = results_df[results_df["subset"] == "AC_all"][["model", "benefit"]].rename(
        columns={"benefit": "benefit_AC_all"}
    )

    results_df = results_df.merge(a_ref, on="model", how="left")
    results_df = results_df.merge(c_ref, on="model", how="left")
    results_df = results_df.merge(ac_ref, on="model", how="left")

    results_df["delta_vs_A_only"] = results_df["benefit"] - results_df["benefit_A_only"]
    results_df["delta_vs_C_only_all"] = results_df["benefit"] - results_df["benefit_C_only_all"]
    results_df["delta_vs_AC_all"] = results_df["benefit"] - results_df["benefit_AC_all"]

    results_df = results_df.sort_values(
        by=["model", "benefit", "pD", "pFA", "subset"],
        ascending=[True, False, False, True, True],
    ).reset_index(drop=True)

    return results_df


results_df = run_ablation_study()

print("\n=== FULL RESULTS ===")
print(results_df.to_string(index=False))

for current_model in MODEL_CONFIGS:
    print_model_sections(results_df, current_model, top_k=15)

summary_tables = build_summary_tables(results_df)

print("\n=== BEST RESULT PER MODEL ===")
print(summary_tables["best_overall"].to_string(index=False))

print("\n=== BEST CONTEXT-ONLY RESULT PER MODEL ===")
print(summary_tables["best_c_only"].to_string(index=False))

print("\n=== BEST A+C RESULT PER MODEL ===")
print(summary_tables["best_ac"].to_string(index=False))

print("\n=== BEST INDIVIDUAL ADDITION TO A PER MODEL ===")
print(summary_tables["best_ac_add"].to_string(index=False))

print("\n=== BEST DROP FROM C PER MODEL ===")
print(summary_tables["best_c_drop"].to_string(index=False))

print("\n=== BEST DROP FROM A+C PER MODEL ===")
print(summary_tables["best_ac_drop"].to_string(index=False))

results_df.to_csv("context_ablation_multimodel_detailed.csv", index=False)

summary_df = summary_tables["best_overall"][["model", "subset", "benefit", "pD", "pFA"]].copy()
summary_df = summary_df.rename(
    columns={
        "subset": "best_subset",
        "benefit": "best_benefit",
        "pD": "best_pD",
        "pFA": "best_pFA",
    }
)

summary_df = summary_df.merge(
    summary_tables["best_c_only"][["model", "subset", "benefit", "pD", "pFA"]].rename(
        columns={
            "subset": "best_c_only_subset",
            "benefit": "best_c_only_benefit",
            "pD": "best_c_only_pD",
            "pFA": "best_c_only_pFA",
        }
    ),
    on="model",
    how="left",
)

summary_df = summary_df.merge(
    summary_tables["best_ac"][["model", "subset", "benefit", "pD", "pFA"]].rename(
        columns={
            "subset": "best_ac_subset",
            "benefit": "best_ac_benefit",
            "pD": "best_ac_pD",
            "pFA": "best_ac_pFA",
        }
    ),
    on="model",
    how="left",
)

summary_df = summary_df.merge(
    summary_tables["best_ac_add"][["model", "subset", "benefit", "pD", "pFA"]].rename(
        columns={
            "subset": "best_ac_add_subset",
            "benefit": "best_ac_add_benefit",
            "pD": "best_ac_add_pD",
            "pFA": "best_ac_add_pFA",
        }
    ),
    on="model",
    how="left",
)

summary_df = summary_df.merge(
    summary_tables["best_c_drop"][["model", "subset", "benefit", "pD", "pFA"]].rename(
        columns={
            "subset": "best_c_drop_subset",
            "benefit": "best_c_drop_benefit",
            "pD": "best_c_drop_pD",
            "pFA": "best_c_drop_pFA",
        }
    ),
    on="model",
    how="left",
)

summary_df = summary_df.merge(
    summary_tables["best_ac_drop"][["model", "subset", "benefit", "pD", "pFA"]].rename(
        columns={
            "subset": "best_ac_drop_subset",
            "benefit": "best_ac_drop_benefit",
            "pD": "best_ac_drop_pD",
            "pFA": "best_ac_drop_pFA",
        }
    ),
    on="model",
    how="left",
)

summary_df.to_csv("context_ablation_multimodel_summary.csv", index=False)

print("\nSaved: context_ablation_multimodel_detailed.csv")
print("Saved: context_ablation_multimodel_summary.csv")