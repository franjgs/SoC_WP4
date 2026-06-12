#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
features_importance_reportado.py

Análisis completo de importancia y reducción de features contextuales (~141) para "reportado".

Funcionalidades:
  - Permutation importance (balanced_accuracy)
  - Internal gain (LGBM y modelos compatibles)
  - Agrupamiento dinámico por config.yaml
  - Reducción de features correlacionadas (>0.8)
  - Selección automática (SelectFromModel y RFE)
  - Validación con cross-validation (full vs reduced)
  - Exportación de top features a CSV
  - Plots agrupados (log scale)

Estructura ejecutiva mantenida idéntica a la original.
"""

import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import sys
from pathlib import Path
from typing import Dict, List, Any
import logging
import warnings

# Suprimir warnings conocidos
warnings.filterwarnings("ignore", category=DeprecationWarning, message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", category=UserWarning, message="Trying to unpickle estimator LabelEncoder")
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# =========================================================================
# CONFIGURACIÓN INICIAL (control manual)
# =========================================================================
LABEL_SELECCIONADA = "reportado"          # Etiqueta del problema: "reportado" o "escalada"
WINDOW_SIZE = "6h"                         # Ventana temporal usada en el experimento (ej: "8h", "6h", "1h")
ENTITIES = "tram+proj+soc"                 # Entidades activadas en el cálculo contextual (ej: "tram", "tram+proj", "tram+proj+soc")
CONTEXT_TYPE = "CTXONLY"                   # Tipo de contexto: "CTXONLY" (solo contexto) o similar si cambias
MODEL_NAME = "LGBMClassifier" # "SGDClassifier_LR" # "LogisticRegression_L2"    # Nombre del modelo a analizar (LGBMClassifier, SGDClassifier_LR)
EXPECTED_FEATURES = 141                    # Número aproximado de features contextuales esperadas (para verificación)

try:
    PROJECT_ROOT = Path(__file__).parent  # Ajuste típico en estructura src/scripts
except NameError:
    PROJECT_ROOT = Path("/Volumes/Lacie_8Tb/Users/fran/Machine_Learning/SOCTRA/WP4/Journal")

logger.info(f"Análisis configurado manualmente:")
logger.info(f" → Etiqueta: {LABEL_SELECCIONADA}")
logger.info(f" → Ventana: {WINDOW_SIZE}")
logger.info(f" → Entidades: {ENTITIES}")
logger.info(f" → Tipo contexto: {CONTEXT_TYPE}")
logger.info(f" → Modelo: {MODEL_NAME}")

# ------------------------------------------------------------------
# Rutas construidas a partir de las variables manuales
# ------------------------------------------------------------------
MODEL_ROOT = PROJECT_ROOT / "models" / "uc3m_model"
MODEL_FOLDER = f"feb_{WINDOW_SIZE}/model_20251121-172455" # _CTX_BACC"

MODEL_ROOT = PROJECT_ROOT / "models" / LABEL_SELECCIONADA
MODEL_FOLDER = f"feb_{WINDOW_SIZE}_CTX_BACC"


# Ruta al archivo de datos codificados (usamos las variables manuales)
coded_pkl_path = MODEL_ROOT / "encoding" / f"coded_data_dataset_2025_febrero_{LABEL_SELECCIONADA[0:3]}_{WINDOW_SIZE}_{ENTITIES}_{CONTEXT_TYPE}.pkl"

# Ruta al modelo entrenado
model_path_pattern = f"*{LABEL_SELECCIONADA}_{MODEL_NAME}_CONF.joblib"
model_path = next((MODEL_ROOT / MODEL_FOLDER).glob(model_path_pattern), None)

if not model_path:
    logger.error(f"Modelo {MODEL_NAME} no encontrado con patrón '{model_path_pattern}' en {MODEL_FOLDER}")
    logger.error("Archivos disponibles en la carpeta:")
    for p in (MODEL_ROOT / MODEL_FOLDER).glob("*.joblib"):
        logger.error(f" - {p.name}")
    sys.exit(1)

logger.info(f"Modelo cargado: {model_path.name}")
logger.info(f"Datos codificados: {coded_pkl_path.name}")

# ------------------------------------------------------------------
# (Opcional) Carga de config.yaml solo para agrupamiento de features
# ------------------------------------------------------------------
# Mantenemos la carga del config más reciente solo para el agrupamiento dinámico
# (necesario para group_feature_importances), pero no para definir rutas
config_dir = PROJECT_ROOT / "config"
config_candidates = list(config_dir.glob("config_*.yaml"))
if not config_candidates:
    logger.error("No se encontró ningún archivo de configuración en config/")
    sys.exit(1)
config_path = sorted(config_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
logger.info(f"Configuración cargada solo para agrupamiento de features: {config_path.name}")
cfg = yaml.safe_load(open(config_path))

# =========================================================================
# UTILIDADES DE AGRUPAMIENTO
# =========================================================================
def load_config(path: str) -> Dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def create_gain_group_logic(config_path: str) -> Dict[str, Any]:
    cfg = load_config(config_path)
    nlp_map = {}
    for group in cfg.get('features', {}).get('nlp', []):
        readable_name = "NLP: " + " + ".join([name.split('_')[0] for name in group])
        nlp_map[readable_name] = group
    individual_feats = cfg.get('features', {}).get('numeric', [])
    binary_feats = cfg.get('features', {}).get('binary', [])
    categorical_feats = cfg.get('features', {}).get('categorical', []) + cfg.get('features', {}).get('multi_categorical', [])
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
    dynamic_logic = create_gain_group_logic(config_path)
    perm_importance_df['group'] = perm_importance_df['feature'].apply(lambda x: agrupar_gain(x, dynamic_logic))
    grouped_df = perm_importance_df.groupby('group').agg(
        importance_mean=('importance_mean', 'sum'),
        importance_std=('importance_std', lambda x: np.sqrt(np.sum(x**2))),
        n_features=('feature', 'count')
    ).reset_index()
    grouped_df.rename(columns={'group': 'feature'}, inplace=True)
    grouped_df = grouped_df.sort_values(by='importance_mean', ascending=False)
    return grouped_df

# =========================================================================
# REDUCCIÓN DE FEATURES
# =========================================================================
def reduce_correlated_features(x_df: pd.DataFrame, corr_threshold: float = 0.8) -> tuple[pd.DataFrame, List[str]]:
    corr_matrix = x_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > corr_threshold)]
    logger.info(f"Eliminando {len(to_drop)} features con correlación > {corr_threshold}")
    return x_df.drop(to_drop, axis=1), to_drop

def validate_reduction(model, x_full: pd.DataFrame, y: np.ndarray, x_reduced: pd.DataFrame):
    scores_full = cross_val_score(model, x_full, y, cv=5, scoring='balanced_accuracy', n_jobs=1)
    scores_reduced = cross_val_score(model, x_reduced, y, cv=5, scoring='balanced_accuracy', n_jobs=1)
    logger.info(f"Balanced Accuracy (full features): {scores_full.mean():.4f} ± {scores_full.std():.4f}")
    logger.info(f"Balanced Accuracy (reduced features): {scores_reduced.mean():.4f} ± {scores_reduced.std():.4f}")

# =========================================================================
# INTERNAL MODEL IMPORTANCE
# =========================================================================
def get_model_internal_importance(model_path: str, coded_pkl_path: str, experiment_name: str, config_path: str) -> pd.DataFrame:
    dynamic_logic = create_gain_group_logic(config_path)
    data = joblib.load(model_path)
    model = data["model"] if isinstance(data, dict) and 'model' in data else data
    beneficio = data.get("metadata", {}).get("beneficio_medio", 0.0)
    if hasattr(model, 'booster_'):
        raw_importance = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, '_Booster'):
        raw_importance = model._Booster.feature_importance(importance_type="gain")
    elif hasattr(model, 'feature_importances_'):
        raw_importance = model.feature_importances_
    else:
        logger.warning("Modelo sin soporte para importancia interna (gain). Saltando.")
        return pd.DataFrame()
    coded = joblib.load(coded_pkl_path)
    raw_names = coded[5][0]
    if len(raw_importance) != len(raw_names):
        logger.error("Error: dimensión de importancia ≠ número de features")
        return pd.DataFrame()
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
# PERMUTATION IMPORTANCE
# =========================================================================
def analyze_feature_importance_from_coded_pkl(coded_pkl_path, trained_model_path, config_path, n_repeats=10):
    logger.info("Cargando datos y modelo para Permutation Importance...")
    with open(coded_pkl_path, 'rb') as f:
        coded_data = pickle.load(f)
        
    x_test, y_test = coded_data[1][0], coded_data[3][0]
    if y_test.ndim > 1:
        y_test = y_test.ravel()  # o np.squeeze(y_test)
        logger.info(f"y_test convertido a 1D: forma original {coded_data[3][0].shape} → nueva {y_test.shape}")

    column_names = coded_data[5][0]
    if len(column_names) != EXPECTED_FEATURES:
        logger.warning(f"Advertencia: {len(column_names)} features detectadas (esperadas {EXPECTED_FEATURES})")
    x_test_df = pd.DataFrame(x_test, columns=column_names)
    loaded_object = joblib.load(trained_model_path)
    model = loaded_object.get('model', loaded_object) if isinstance(loaded_object, dict) else loaded_object
    logger.info("Calculando permutation importances...")
    perm_result = permutation_importance(
        model, x_test_df, y_test,
        n_repeats=n_repeats, random_state=42, n_jobs=1, scoring='balanced_accuracy'
    )
    sorted_idx = perm_result.importances_mean.argsort()[::-1]
    perm_importance_df = pd.DataFrame({
        'feature': [column_names[i] for i in sorted_idx],
        'importance_mean': perm_result.importances_mean[sorted_idx],
        'importance_std': perm_result.importances_std[sorted_idx]
    })
    logger.info("Agrupando importancias...")
    grouped_importance_df = group_feature_importances(perm_importance_df, column_names, config_path)
    return perm_importance_df, grouped_importance_df, x_test_df, y_test

# =========================================================================
# PLOTS
# =========================================================================
def plot_grouped_feature_importances(grouped_importance_df, top_n=30, log_scale=False):
    """
    Genera un gráfico horizontal de las top_n grupos de features más importantes
    según permutation importance.
    
    El título incluye la etiqueta del problema (reportado/escalada) y el modelo analizado.
    """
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
    
    # Title in English, including label and model
    plt.title(f'Top {top_n} Most Important Grouped Features (Permutation Importance)\n'
              f'Problem: {LABEL_SELECCIONADA.capitalize()} | Model: {MODEL_NAME}',
              fontsize=16)
    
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
    sns.barplot(data=df_plot, y="feature", x="importance_mean", hue="feature", palette="viridis", legend=False)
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
    logger.info("INICIO DEL ANÁLISIS DE IMPORTANCIA POR PERMUTACIÓN")
    logger.info("="*80)

    perm_importance_df, grouped_importance_df, x_test_df, y_test = analyze_feature_importance_from_coded_pkl(
        str(coded_pkl_path), str(model_path), str(config_path), n_repeats=10
    )

    top_n = 20
    logger.info(f"\n--- Las {top_n} grupos de features más importantes (Permutation Importance) ---")
    print(grouped_importance_df[['feature', 'importance_mean', 'importance_std', 'n_features']]
          .head(top_n).to_string(index=False))

    # ------------------------------------------------------------------
    # Visualización de la importancia por permutación
    # ------------------------------------------------------------------
    plot_grouped_feature_importances(grouped_importance_df, top_n=top_n, log_scale=True)

    # ------------------------------------------------------------------
    # Construcción del identificador común para nombres de archivos
    # ------------------------------------------------------------------
    entity_str = ENTITIES.replace("+", "_")  # "tram+proj+soc" → "tram_proj_soc"

    # ------------------------------------------------------------------
    # Exportación de los grupos de features más importantes (permutation)
    # ------------------------------------------------------------------
    permutation_csv = f"top_context_features_permutation_{LABEL_SELECCIONADA}_{WINDOW_SIZE}_{entity_str}_{CONTEXT_TYPE}.csv"
    grouped_importance_df.to_csv(permutation_csv, index=False)
    logger.info(f"Grupos de features (permutation importance) exportados a '{permutation_csv}'")

    # ------------------------------------------------------------------
    # Reducción por correlación alta
    # ------------------------------------------------------------------
    x_reduced, dropped = reduce_correlated_features(x_test_df)
    logger.info(f"Features reducidas de {x_test_df.shape[1]} a {x_reduced.shape[1]} "
                f"tras eliminar las correlacionadas")

    # ------------------------------------------------------------------
    # Validación mediante cross-validation
    # ------------------------------------------------------------------
    loaded_model = joblib.load(model_path)
    model = loaded_model.get('model', loaded_model)
    validate_reduction(model, x_test_df, y_test, x_reduced)

    # ------------------------------------------------------------------
    # Exportación de las features retenidas tras reducción por correlación
    # ------------------------------------------------------------------
    retained_features = list(x_reduced.columns)
    correlation_csv = f"selected_context_features_correlation_{LABEL_SELECCIONADA}_{WINDOW_SIZE}_{entity_str}_{CONTEXT_TYPE}.csv"
    pd.DataFrame({'feature': retained_features}).to_csv(correlation_csv, index=False)
    logger.info(f"Features retenidas tras reducción por correlación guardadas en '{correlation_csv}' "
                f"({len(retained_features)} features)")
# ------------------------------------------------------------------
# 4. Internal Model Importance (Gain)
# ------------------------------------------------------------------
top_n = 20
logger.info("\n" + "="*80)
logger.info("INICIO DEL ANÁLISIS DE IMPORTANCIA INTERNA (Gain)")
logger.info("="*80)

grouped_internal_importance_df = get_model_internal_importance(
    str(model_path), str(coded_pkl_path), MODEL_FOLDER, str(config_path)
)

if not grouped_internal_importance_df.empty:
    logger.info(f"\n--- Las {top_n} grupos de features más importantes (Internal Gain) ---")
    print(grouped_internal_importance_df[['feature', 'importance_mean']]
          .head(top_n).to_string(index=False))
    plot_internal_model_importance(grouped_internal_importance_df, MODEL_FOLDER, top_n=top_n)
else:
    logger.info("No fue posible calcular la importancia interna (modelo no compatible con gain).")

logger.info("\nANÁLISIS COMPLETADO. Se han generado plots y archivos de resultados.")