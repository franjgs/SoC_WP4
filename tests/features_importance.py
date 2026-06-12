#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import sys
from pathlib import Path
from typing import Dict, List, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# =========================================================================
# MAIN EXECUTION FLOW
# =========================================================================
# ------------------------------------------------------------------
# 1. Load configuration
# ------------------------------------------------------------------
try:
    PROJECT_ROOT = Path(__file__).parent
except NameError:
    PROJECT_ROOT = Path("/Users/fran/Machine_Learning/SOCTRA/WP4/Journal")

config_dir = PROJECT_ROOT / "config"
config_candidates = list(config_dir.glob("config_*.yaml"))
if not config_candidates:
    logger.error(f"Error: No configuration file found in {config_dir}")
    sys.exit(1)

config_path = sorted(config_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
logger.info(f"Using configuration: {config_path.name}")

# ------------------------------------------------------------------
# 2. Experiment paths
# ------------------------------------------------------------------
WINDOW_SIZE = "no_context" # "2h"
MODEL_ROOT = PROJECT_ROOT / "models/uc3m_model"
MODEL_FOLDER = f"feb_{WINDOW_SIZE}"
MODEL_NAME = "LGBMClassifier"
ENTITY = "" # "tram+proj+soc"
CONTEXT_TYPE = "" # "CTXONLY"

if WINDOW_SIZE == "no_context":
    coded_pkl_path = MODEL_ROOT / "encoding" / f"coded_data_dataset_2025_febrero_esc_{WINDOW_SIZE}.pkl"
else:
    coded_pkl_path = MODEL_ROOT / "encoding" / f"coded_data_dataset_2025_febrero_esc_{WINDOW_SIZE}_{ENTITY}_{CONTEXT_TYPE}.pkl"
model_path = next((MODEL_ROOT / MODEL_FOLDER).glob(f"*escalada_{MODEL_NAME}.joblib"), None)

if not model_path:
    logger.error(f"No {MODEL_NAME} model found for experiment {WINDOW_SIZE}. Check path.")
    sys.exit(1)

def load_config(path: str) -> Dict:
    """Load YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)

# =========================================================================
# DYNAMIC GROUPING LOGIC (based on config.yaml)
# =========================================================================
def create_gain_group_logic(config_path: str) -> Dict[str, Any]:
    cfg = load_config(config_path)
    nlp_map = {}
    for group in cfg.get('features', {}).get('nlp', []):
        readable_name = "NLP: " + " + ".join([name.split('_')[0] for name in group])
        nlp_map[readable_name] = group

    individual_feats = cfg.get('features', {}).get('numeric', [])
    binary_feats = cfg.get('features', {}).get('binary', [])
    categorical_feats = cfg.get('features', {}).get('categorical', []) + \
                        cfg.get('features', {}).get('multi_categorical', [])
    ohe_mhe_prefixes = {f.split('_')[0] for f in categorical_feats}

    return {
        'nlp_groups': nlp_map,
        'individual_features': individual_feats,
        'binary_features': binary_feats,
        'ohe_mhe_prefixes': ohe_mhe_prefixes
    }

def agrupar_gain(f: str, dynamic_logic: Dict) -> str:
    if f.startswith("ctx_"):
        return f
    for group_name, feature_list in dynamic_logic['nlp_groups'].items():
        if any(feat_name in f for feat_name in feature_list):
            return group_name
    if f in dynamic_logic['individual_features']:
        return f
    group_name = f.split('_')[0]
    if f in dynamic_logic['binary_features']:
        return "Basic Binary Features"
    if group_name in dynamic_logic['ohe_mhe_prefixes']:
        return group_name.capitalize()
    return "Other / Unknown"

def group_feature_importances(perm_importance_df: pd.DataFrame, full_column_names: List[str], config_path: str) -> pd.DataFrame:
    cfg = load_config(config_path)
    NLP_GROUP_NAME_MAPPING = {"_".join(group): "_".join(group) for group in cfg.get('features', {}).get('nlp', [])}
    CATEGORICAL_GROUPED_FEATS = cfg.get('features', {}).get('categorical', []) + cfg.get('features', {}).get('multi_categorical', [])
    EXPLICIT_GROUPED_FEATS = [f for f in CATEGORICAL_GROUPED_FEATS if f.endswith('_str') or f == 'use_case_id']

    feature_to_group = {}
    for feature in full_column_names:
        if feature.startswith('ctx_'):
            feature_to_group[feature] = feature
            continue
        if any(feature.startswith(p) for p in NLP_GROUP_NAME_MAPPING.keys()):
            feature_to_group[feature] = feature
            continue
        group_name = feature.split('_')[0]
        feature_to_group[feature] = group_name

    for full_name in EXPLICIT_GROUPED_FEATS:
        for col in full_column_names:
            if col.startswith(full_name):
                feature_to_group[col] = full_name
    for feature_encoded, group_name in NLP_GROUP_NAME_MAPPING.items():
        for col in full_column_names:
            if col.startswith(feature_encoded):
                feature_to_group[col] = group_name

    perm_importance_df['group'] = perm_importance_df['feature'].apply(lambda x: feature_to_group.get(x, x))
    grouped_df = perm_importance_df.groupby('group').agg(
        importance_mean=('importance_mean', 'sum'),
        importance_std=('importance_std', lambda x: np.sqrt(np.sum(x**2))),
        n_features=('feature', 'count')
    ).reset_index()
    grouped_df.rename(columns={'group': 'feature'}, inplace=True)
    grouped_df = grouped_df.sort_values(by='importance_mean', ascending=False)
    return grouped_df

# =========================================================================
# INTERNAL MODEL IMPORTANCE (Gain-based, model-agnostic)
# =========================================================================
def get_model_internal_importance(model_path: str, coded_pkl_path: str, experiment_name: str, config_path: str) -> pd.DataFrame:
    dynamic_logic = create_gain_group_logic(config_path)
    data = joblib.load(model_path)
    model = data["model"] if isinstance(data, dict) and 'model' in data else data
    beneficio = data.get("metadata", {}).get("beneficio_medio", 0.0)

    # Extract gain/feature_importances
    if hasattr(model, 'booster_'):
        raw_importance = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, '_Booster'):
        raw_importance = model._Booster.feature_importance(importance_type="gain")
    elif hasattr(model, 'feature_importances_'):
        raw_importance = model.feature_importances_
    else:
        raise NotImplementedError(f"Model type {type(model)} has no supported internal importance method.")

    coded = joblib.load(coded_pkl_path)
    raw_names = coded[5][0]

    if len(raw_importance) != len(raw_names):
        logger.error(f"Fatal error: Importance length ({len(raw_importance)}) ≠ Feature names length ({len(raw_names)})")
        return pd.DataFrame(columns=['feature', 'importance_mean'])

    df = pd.DataFrame({"feature": raw_names, "importance": raw_importance})
    df["group"] = df["feature"].apply(lambda f: agrupar_gain(f, dynamic_logic))
    grouped = df.groupby("group")["importance"].sum().reset_index()
    grouped.rename(columns={'group': 'feature', 'importance': 'importance_mean'}, inplace=True)
    grouped["importance_mean"] = grouped["importance_mean"] / grouped["importance_mean"].sum() * 100
    grouped = grouped.sort_values("importance_mean", ascending=False)
    grouped["experiment"] = experiment_name
    grouped["beneficio"] = beneficio
    return grouped

# =========================================================================
# PERMUTATION IMPORTANCE ANALYSIS
# =========================================================================
def analyze_feature_importance_from_coded_pkl(coded_pkl_path, trained_model_path, config_path, n_repeats=10):
    logger.info("Loading data and model for Permutation Importance...")
    with open(coded_pkl_path, 'rb') as f:
        coded_data = pickle.load(f)
    x_test, y_test = coded_data[1][0], coded_data[3][0]
    column_names = coded_data[5][0]
    x_test_df = pd.DataFrame(x_test, columns=column_names)

    loaded_object = joblib.load(trained_model_path)
    model = loaded_object.get('model', loaded_object) if isinstance(loaded_object, dict) else loaded_object
    logger.info("Computing permutation importances...")
    perm_result = permutation_importance(
        model, x_test_df, y_test,
        n_repeats=n_repeats, random_state=42, n_jobs=-1, scoring='balanced_accuracy'
    )

    sorted_idx = perm_result.importances_mean.argsort()[::-1]
    perm_importance_df = pd.DataFrame({
        'feature': [column_names[i] for i in sorted_idx],
        'importance_mean': perm_result.importances_mean[sorted_idx],
        'importance_std': perm_result.importances_std[sorted_idx]
    })

    logger.info("Grouping permutation importances...")
    grouped_importance_df = group_feature_importances(perm_importance_df, column_names, config_path)
    return perm_importance_df, grouped_importance_df, x_test_df

# =========================================================================
# PLOTTING FUNCTIONS (English)
# =========================================================================
def plot_grouped_feature_importances(grouped_importance_df, top_n=30, log_scale=False):
    top_features = grouped_importance_df.head(top_n).copy()
    fig_height = max(8, top_n * 0.5)
    plt.figure(figsize=(12, fig_height))
    y_pos = np.arange(len(top_features))

    plt.barh(y_pos, top_features['importance_mean'], xerr=top_features['importance_std'],
             capsize=3, alpha=0.7, color='steelblue')

    if log_scale:
        plt.xscale('log')
        plt.xlabel('Importance (Sum of Mean Decrease in Balanced Accuracy) [Log Scale]', fontsize=14)
    else:
        plt.xlabel('Importance (Sum of Mean Decrease in Balanced Accuracy)', fontsize=14)

    plt.yticks(y_pos, top_features['feature'], fontsize=12)
    plt.title(f'Top {top_n} Grouped Feature Importances (Permutation Importance)', fontsize=16)
    plt.gca().invert_yaxis()

    for i, row in enumerate(top_features.itertuples()):
        if row.n_features > 1:
            text_pos = row.importance_mean * 1.1 if log_scale else row.importance_mean + row.importance_std * 1.2
            plt.text(text_pos, i, f'({row.n_features})', va='center', fontsize=11, color='darkgray')

    plt.tight_layout()
    plt.show()

def plot_internal_model_importance(grouped_gain_df, experiment_name, top_n=20):
    df_plot = grouped_gain_df[grouped_gain_df['experiment'] == experiment_name].head(top_n)
    plt.figure(figsize=(11, 8))
    sns.barplot(data=df_plot, y="feature", x="importance_mean", palette="viridis")

    beneficio = df_plot.iloc[0]['beneficio'] if not df_plot.empty else 'N/A'
    plt.title(f"Relative Feature Group Importance (Model-Internal Gain) – {experiment_name}\n"
              f"Normalized Benefit: {beneficio:.4f}", fontsize=14)
    plt.xlabel("Relative Importance (%)")
    plt.ylabel("")
    for c in plt.gca().containers:
        plt.gca().bar_label(c, fmt="%.2f%%", fontsize=9)
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------------
# 3. Permutation Importance Analysis
# ------------------------------------------------------------------
permutation = True
if permutation:
    logger.info("\n" + "="*80)
    logger.info("STARTING PERMUTATION IMPORTANCE ANALYSIS")
    logger.info("="*80)

    perm_importance_df, grouped_importance_df, x_test_df = analyze_feature_importance_from_coded_pkl(
        str(coded_pkl_path), str(model_path), config_path=str(config_path), n_repeats=10
    )

    top_n = 20
    logger.info(f"\n--- Top {top_n} Most Important Feature Groups (Permutation) ---")
    print(grouped_importance_df[['feature', 'importance_mean', 'importance_std', 'n_features']].head(top_n).to_string(index=False))

    plot_grouped_feature_importances(grouped_importance_df, top_n=top_n, log_scale=True)

# ------------------------------------------------------------------
# 4. Internal Model Importance (Gain)
# ------------------------------------------------------------------
top_n = 20
logger.info("\n" + "="*80)
logger.info("STARTING INTERNAL MODEL IMPORTANCE ANALYSIS (Gain)")
logger.info("="*80)

grouped_internal_importance_df = get_model_internal_importance(
    str(model_path), str(coded_pkl_path), MODEL_FOLDER, config_path=str(config_path)
)

logger.info(f"\n--- Top {top_n} Most Important Feature Groups (Internal Gain) ---")
print(grouped_internal_importance_df[['feature', 'importance_mean']].head(top_n).to_string(index=False))

plot_internal_model_importance(grouped_internal_importance_df, MODEL_FOLDER, top_n=top_n)

logger.info("\nANALYSIS COMPLETED. Two grouped importance plots have been generated.")