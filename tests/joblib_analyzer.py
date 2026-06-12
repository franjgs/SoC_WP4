import pickle
from pathlib import Path

import joblib
import numpy as np


# =============================================================================
# Paths
# =============================================================================
model_path = Path(
    "../models/uc3m_model/feb_6h/model_20251121-172455/"
    "escalada_LogisticRegression_A_C_orig_pkl_Fran_CONF.joblib"
)

pkl_path = Path(
    "../models/uc3m_model/encoding/"
    "coded_data_dataset_2025_febrero_esc_6h_tram_label_orig.pkl"
)


# =============================================================================
# Helper functions
# =============================================================================
def load_model_bundle(model_path):
    """
    Load a joblib model saved by the training pipeline.

    The project usually stores a dictionary with:
    - "model": fitted sklearn estimator.
    - "metadata": evaluation metadata and configuration.

    This function also supports plain sklearn estimators saved directly.

    Parameters
    ----------
    model_path : pathlib.Path
        Path to the joblib file.

    Returns
    -------
    tuple
        model, metadata.
    """
    model_bundle = joblib.load(model_path)

    if isinstance(model_bundle, dict) and "model" in model_bundle:
        model = model_bundle["model"]
        metadata = model_bundle.get("metadata", {})
    else:
        model = model_bundle
        metadata = {}

    return model, metadata


def load_coded_data(pkl_path):
    """
    Load the encoded dataset pkl.

    Parameters
    ----------
    pkl_path : pathlib.Path
        Path to the encoded dataset pkl.

    Returns
    -------
    object
        Encoded dataset container.
    """
    with open(pkl_path, "rb") as file:
        coded_data = pickle.load(file)

    return coded_data


def extract_test_data_from_project_pkl(coded_data):
    """
    Extract X_test and y_test from the known SOCTRA coded_data layout.

    Observed layout for this pkl:
    - coded_data[0][0] : X_train, shape (48961, 1036)
    - coded_data[1][0] : X_test,  shape (14449, 1036)
    - coded_data[2][0] : y_train, shape (48961, 1)
    - coded_data[3][0] : y_test,  shape (14449, 1)

    Parameters
    ----------
    coded_data : list
        Encoded dataset container.

    Returns
    -------
    tuple
        X_test, y_true.
    """
    if not isinstance(coded_data, list):
        raise TypeError(f"Expected coded_data as list, got {type(coded_data)}")

    X_test = coded_data[1][0]
    y_test = coded_data[3][0]

    y_true = np.asarray(y_test).ravel()

    unique_labels = set(np.unique(y_true))
    if unique_labels == {-1, 1}:
        y_true = (y_true == 1).astype(int)
    else:
        y_true = y_true.astype(int)

    return X_test, y_true


def get_model_scores(model, X_test):
    """
    Compute continuous model scores for threshold sweeping.

    For probabilistic classifiers, the positive-class probability is used.
    Otherwise, decision_function scores are used.

    Parameters
    ----------
    model : object
        Fitted sklearn-like estimator.
    X_test : array-like
        Test feature matrix.

    Returns
    -------
    tuple
        scores, score_type, default_threshold.
    """
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
        score_type = "predict_proba[:, 1]"
        default_threshold = 0.5
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        score_type = "decision_function"
        default_threshold = 0.0
    else:
        raise AttributeError(
            "Model has neither predict_proba nor decision_function."
        )

    scores = np.asarray(scores).ravel()

    return scores, score_type, default_threshold


def compute_metrics_at_threshold(y_true, scores, threshold):
    """
    Compute BA, pD and pFA for a given decision threshold.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels encoded as {0, 1}.
    scores : np.ndarray
        Model scores or probabilities. Larger values indicate positive class.
    threshold : float
        Decision threshold applied to scores.

    Returns
    -------
    tuple
        BA, pD, pFA, TP, FN, FP, TN.
    """
    y_pred = (scores >= threshold).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    pD = tp / (tp + fn) if (tp + fn) else 0.0
    pFA = fp / (fp + tn) if (fp + tn) else 0.0
    ba = 0.5 * (pD + (1.0 - pFA))

    return ba, pD, pFA, tp, fn, fp, tn


def sweep_thresholds(y_true, scores):
    """
    Sweep all unique score values as possible decision thresholds.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels encoded as {0, 1}.
    scores : np.ndarray
        Model scores or probabilities.

    Returns
    -------
    list
        Rows with BA, pD, pFA, threshold, TP, FN, FP, TN.
    """
    thresholds = np.unique(scores)

    rows = []
    for threshold in thresholds:
        ba, pD, pFA, tp, fn, fp, tn = compute_metrics_at_threshold(
            y_true,
            scores,
            threshold
        )
        rows.append((ba, pD, pFA, threshold, tp, fn, fp, tn))

    return rows


def print_rows(title, rows, max_rows=30):
    """
    Print operating points in a compact format.

    Parameters
    ----------
    title : str
        Section title.
    rows : list
        Rows with BA, pD, pFA, threshold, TP, FN, FP, TN.
    max_rows : int
        Maximum number of rows to print.
    """
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    for row in rows[:max_rows]:
        ba, pD, pFA, threshold, tp, fn, fp, tn = row
        print(
            f"BA={ba:.5f}, pD={pD:.4f}, pFA={pFA:.4f}, "
            f"thr={threshold:.8g}, TP={tp}, FN={fn}, FP={fp}, TN={tn}"
        )


def print_metadata_summary(metadata):
    """
    Print relevant metadata stored with the trained model.

    Parameters
    ----------
    metadata : dict
        Metadata dictionary from the joblib bundle.
    """
    if not metadata:
        print("No metadata found in joblib bundle.")
        return

    print()
    print("=" * 80)
    print("Stored metadata summary")
    print("=" * 80)

    keys_to_print = [
        "label",
        "model",
        "strategy",
        "config_log_view",
        "beneficio_test",
        "bal_acc_test",
        "pd_test",
        "pfa_test",
        "confusion_matrix_test",
        "benefit_avg",
        "benefit_std",
        "final_refit",
        "final_model_source",
        "timestamp",
    ]

    for key in keys_to_print:
        if key in metadata:
            print(f"{key}: {metadata[key]}")


def compare_with_metadata_default(rows, metadata, default_threshold):
    """
    Compare the default-threshold metrics against the metrics stored in metadata.

    Parameters
    ----------
    rows : list
        Threshold sweep rows.
    metadata : dict
        Metadata dictionary from the joblib bundle.
    default_threshold : float
        Default sklearn-like threshold.
    """
    if not metadata:
        return

    if "confusion_matrix_test" not in metadata:
        return

    print()
    print("=" * 80)
    print("Metadata consistency note")
    print("=" * 80)
    print("The stored metadata was produced by the training pipeline.")
    print("The default-threshold metrics below should match it if the same")
    print("test set, label encoding and decision rule are being used.")
    print()
    print(f"Default threshold used here: {default_threshold}")


# =============================================================================
# Main script
# =============================================================================
print("Model path:", model_path)
print("PKL path  :", pkl_path)

model, metadata = load_model_bundle(model_path)
coded_data = load_coded_data(pkl_path)

print()
print("=" * 80)
print("Loaded objects")
print("=" * 80)
print("Loaded estimator:", type(model))
print("coded_data type :", type(coded_data))

if isinstance(coded_data, list):
    print("coded_data len  :", len(coded_data))

print_metadata_summary(metadata)

X_test, y_true = extract_test_data_from_project_pkl(coded_data)

print()
print("=" * 80)
print("Extracted test data")
print("=" * 80)
print("X_test shape:", getattr(X_test, "shape", None))
print("y_true shape:", y_true.shape)
print("labels/counts:", np.unique(y_true, return_counts=True))

scores, score_type, default_threshold = get_model_scores(model, X_test)

print()
print("=" * 80)
print("Scores")
print("=" * 80)
print("score_type:", score_type)
print("scores shape:", scores.shape)
print("scores min/max:", float(np.min(scores)), float(np.max(scores)))
print("default threshold:", default_threshold)

rows = sweep_thresholds(y_true, scores)

rows_by_ba = sorted(
    rows,
    reverse=True,
    key=lambda row: row[0]
)

target_ba = 0.7975
target_pD = 0.8000
target_pFA = 0.2050

rows_closest = sorted(
    rows,
    key=lambda row: (
        abs(row[1] - target_pD)
        + abs(row[2] - target_pFA)
        + 0.25 * abs(row[0] - target_ba)
    )
)

print_rows(
    title="Best BA operating points",
    rows=rows_by_ba,
    max_rows=30
)

print_rows(
    title=(
        "Closest operating points to LaTeX table: "
        "LR / A+C / orig | target BA=0.7975, pD=0.8000, pFA=0.2050"
    ),
    rows=rows_closest,
    max_rows=30
)

ba, pD, pFA, tp, fn, fp, tn = compute_metrics_at_threshold(
    y_true,
    scores,
    default_threshold
)

compare_with_metadata_default(rows, metadata, default_threshold)

print()
print("=" * 80)
print("Default sklearn-like threshold")
print("=" * 80)
print(
    f"BA={ba:.5f}, pD={pD:.4f}, pFA={pFA:.4f}, "
    f"thr={default_threshold:.8g}, TP={tp}, FN={fn}, FP={fp}, TN={tn}"
)

print()
print("=" * 80)
print("Target LaTeX reference")
print("=" * 80)
print("LR / Escalada / A+C / orig:")
print("BA=0.7975, pD=0.8000, pFA=0.2050")