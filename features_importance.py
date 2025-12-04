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
# FLUJO PRINCIPAL DE EJECUCIÓN
# =========================================================================

# ------------------------------------------------------------------
# 1. Carga de configuración (Asegúrate de que la ruta sea correcta)
# ------------------------------------------------------------------
try:
    # Se asume que este script está en la raíz del proyecto o en un subdirectorio conocido
    PROJECT_ROOT = Path(__file__).parent 
except NameError:
    # Fallback para entornos como Jupyter notebooks, ajusta esta ruta si es necesario
    PROJECT_ROOT = Path("/Users/fran/Machine_Learning/SOCTRA/WP4/Journal") 
    
config_dir = PROJECT_ROOT / "config"
config_candidates = list(config_dir.glob("config_*.yaml"))

if not config_candidates:
    logger.error(f"Error: No se encontró ningún archivo de configuración en {config_dir}")
    sys.exit(1)

config_path = sorted(config_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
logger.info(f"Usando configuración: {config_path.name}")

# ------------------------------------------------------------------
# 2. Definición de Rutas y Experimentos
# ------------------------------------------------------------------

WINDOW_SIZE = "2h" # "30min"
MODEL_ROOT = PROJECT_ROOT / "models/uc3m_model"
MODEL_FOLDER = f"feb_{WINDOW_SIZE}" 
MODEL_NAME = "LGBMClassifier"
ENTITY = "tram" # "tram+proj"
CONTEXT_TYPE = "CTXONLY" # "_no_context"

coded_pkl_path = MODEL_ROOT / "encoding" / f"coded_data_dataset_2025_febrero_esc_{WINDOW_SIZE}_{ENTITY}_{CONTEXT_TYPE}.pkl"
model_path = next((MODEL_ROOT / MODEL_FOLDER).glob(f"*escalada_{MODEL_NAME}.joblib"), None)

if not model_path:
    logger.error(f"No se encontró un modelo {MODEL_NAME} para el experimento {WINDOW_SIZE}. Revise la ruta.")
    sys.exit(1)



def load_config(path: str) -> Dict:
    """Carga el archivo de configuración YAML."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)

# =========================================================================
# FUNCIONES DE AGRUPACIÓN DINÁMICA (Basadas en config.yaml)
# =========================================================================

def create_gain_group_logic(config_path: str) -> Dict[str, Any]:
    """
    Lee config.yaml y genera la lógica de mapeo dinámica necesaria para la función 
    agrupar_gain. Esto permite que la agrupación se ajuste a cambios en el YAML.
    """
    cfg = load_config(config_path)
    
    # 1. Mapeo NLP
    nlp_map = {}
    for group in cfg.get('features', {}).get('nlp', []):
        # Nombre de grupo legible: ej. "NLP: titulo + use_case + url + id"
        readable_name = "NLP: " + " + ".join([name.split('_')[0] for name in group])
        nlp_map[readable_name] = group
        
    # 2. Individuales y Binarias
    individual_feats = cfg.get('features', {}).get('numeric', []) 
    binary_feats = cfg.get('features', {}).get('binary', [])
    
    # 3. OHE/MHE Prefijos
    categorical_feats = cfg.get('features', {}).get('categorical', []) + \
                        cfg.get('features', {}).get('multi_categorical', [])
                        
    ohe_mhe_prefixes = set(
        [f.split('_')[0] for f in categorical_feats]
    )
    
    return {
        'nlp_groups': nlp_map,
        'individual_features': individual_feats,
        'binary_features': binary_feats,
        'ohe_mhe_prefixes': ohe_mhe_prefixes
    }


def agrupar_gain(f: str, dynamic_logic: Dict) -> str:
    """
    Asigna un nombre de grupo a una feature basada en su nombre usando lógica 
    dinámica generada a partir de config.yaml.
    """
    
    # --- CONTEXTO NUMÉRICO INDIVIDUAL (ctx_) ---
    if f.startswith("ctx_"):
        return f 
    
    # --- NLP (DINÁMICO) ---
    # Busca la coincidencia en el nombre largo de la feature (e.g., 'titulo_investigacion+..._dimX')
    for group_name, feature_list in dynamic_logic['nlp_groups'].items():
        if any(feat_name in f for feat_name in feature_list):
            return group_name 

    # --- Variables Individuales (AlertLevel, etc.) ---
    if f in dynamic_logic['individual_features']:
        return f 
        
    group_name = f.split('_')[0]
    
    # --- Binarias (DINÁMICO) ---
    if f in dynamic_logic['binary_features']:
         return "Binarias básicas"

    # --- OHE/MHE (DINÁMICO) ---
    if group_name in dynamic_logic['ohe_mhe_prefixes']:
        return group_name.capitalize() 

    return "Otras / Desconocidas"


def group_feature_importances(perm_importance_df: pd.DataFrame, full_column_names: List[str], config_path: str) -> pd.DataFrame:
    """
    Agrupa las importancias de características de Permutation Importance 
    basándose en la configuración de features (utilizando la lógica de suma).
    """
    
    cfg = load_config(config_path)
    NLP_GROUP_NAME_MAPPING = {
        "_".join(group): "_".join(group) for group in cfg.get('features', {}).get('nlp', [])
    }
    CATEGORICAL_GROUPED_FEATS = (
        cfg.get('features', {}).get('categorical', []) + cfg.get('features', {}).get('multi_categorical', [])
    )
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
# FUNCIÓN CORE CORREGIDA: get_model_internal_importance
# =========================================================================

def get_model_internal_importance(model_path: str, coded_pkl_path: str, experiment_name: str, config_path: str) -> pd.DataFrame:
    """
    Calcula la importancia interna del modelo (Gain/Gini) de manera agnóstica al modelo
    y la agrupa dinámicamente, utilizando la lista de nombres de features del PKL 
    como fuente definitiva.
    """
    
    # 1. Generar la lógica de agrupación dinámica
    dynamic_logic = create_gain_group_logic(config_path)
    
    # 2. Cargar modelo y metadatos
    data = joblib.load(model_path)
    model = data["model"] if isinstance(data, dict) and 'model' in data else data
    beneficio = data.get("metadata", {}).get("beneficio_medio", 0.0)
    
    # 3. Extracción de Importancia y Nombres del PKL
    is_lgbm = hasattr(model, 'booster_') and hasattr(model.booster_, 'feature_importance')
    raw_importance = None
    
    if hasattr(model, 'booster_'):
        raw_importance = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, '_Booster'):  # a veces LightGBM guarda el booster así
        raw_importance = model._Booster.feature_importance(importance_type="gain")
    elif hasattr(model, 'feature_importances_'):
        raw_importance = model.feature_importances_
    else:
        raise NotImplementedError(f"El modelo de tipo {type(model)} no tiene un método de importancia interna soportado.")
    
    """
    if is_lgbm:
        raw_importance = model.booster_.feature_importance("gain")
    elif hasattr(model, 'feature_importances_'):
        raw_importance = model.feature_importances_
    else:
        raise NotImplementedError(f"El modelo de tipo {type(model)} no tiene un método de importancia interna soportado.")
    """
    
    # Cargar la lista de nombres de features final y completa desde el PKL
    coded = joblib.load(coded_pkl_path)
    raw_names = coded[5][0] 
    
    # 4. Verificación de Longitud (Punto de Falla)
    if len(raw_importance) != len(raw_names):
         logger.error(f"Error fatal: Longitud de la Importancia del modelo ({len(raw_importance)}) NO coincide con el número de Nombres en el PKL ({len(raw_names)}).")
         # Retorna un DataFrame con las columnas correctas para evitar el KeyError en la impresión
         return pd.DataFrame(columns=['feature', 'importance_mean'])
    
    # 5. Agrupación Final
    df = pd.DataFrame({"feature": raw_names, "importance": raw_importance})
    
    # Se pasa la lógica dinámica a la función de agrupación
    df["group"] = df["feature"].apply(lambda f: agrupar_gain(f, dynamic_logic))
    
    grouped = df.groupby("group")["importance"].sum().reset_index()
    grouped.rename(columns={'group': 'feature', 'importance': 'importance_mean'}, inplace=True)
    
    grouped["importance_mean"] = grouped["importance_mean"] / grouped["importance_mean"].sum() * 100
    grouped = grouped.sort_values("importance_mean", ascending=False)
    
    grouped["experiment"] = experiment_name
    grouped["beneficio"] = beneficio
    
    return grouped

# =========================================================================
# FUNCIÓN DE ANÁLISIS 1: Permutation Importance
# =========================================================================
def analyze_feature_importance_from_coded_pkl(coded_pkl_path, trained_model_path, config_path, n_repeats=10):
    """
    Calcula y agrupa las importancias por Permutation Importance (disminución 
    en Balanced Accuracy) usando el DataFrame de test.
    """
    
    logger.info("Iniciando carga de datos y modelo para Permutation Importance...")
    
    with open(coded_pkl_path, 'rb') as f: coded_data = pickle.load(f)
    x_test, y_test = coded_data[1][0], coded_data[3][0]
    column_names = coded_data[5][0]
    x_test_df = pd.DataFrame(x_test, columns=column_names)
    
    loaded_object = joblib.load(trained_model_path)
    model = loaded_object['model'] if isinstance(loaded_object, dict) and 'model' in loaded_object else loaded_object
    
    logger.info("Calculando importancias por permutación...")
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
    
    logger.info("Agrupando importancias (Permutation)...")
    grouped_importance_df = group_feature_importances(perm_importance_df, column_names, config_path)
    
    return perm_importance_df, grouped_importance_df, x_test_df


# =========================================================================
# FUNCIONES DE VISUALIZACIÓN
# =========================================================================
def plot_grouped_feature_importances(grouped_importance_df, top_n=30, log_scale=False):
    """
    Visualiza las importancias de características agrupadas con sus errores estándar 
    (típicamente para Permutation Importance).
    """
    top_features = grouped_importance_df.head(top_n).copy()
    
    if log_scale:
        min_importance = top_features['importance_mean'].min()
        if min_importance <= 0:
            epsilon = 1e-6 
            top_features.loc[top_features['importance_mean'] <= 0, 'importance_mean'] = epsilon
        
    fig_height = max(8, top_n * 0.5) 
    plt.figure(figsize=(12, fig_height)) 
    y_pos = np.arange(len(top_features))
    
    plt.barh(y_pos, top_features['importance_mean'], xerr=top_features['importance_std'], 
             capsize=3, alpha=0.7)
    
    scale_label = ""
    if log_scale:
        plt.xscale('log')
        scale_label = " [Escala Logarítmica]"
        text_factor = 1.1 
    else:
        text_factor = top_features['importance_mean'].max() * 0.005

    plt.yticks(y_pos, top_features['feature'], fontsize=12) 
    plt.xlabel(f'Importancia (Suma de Disminución Media en Balanced Accuracy){scale_label}', fontsize=14)
    plt.title(f'Top {top_n} Importancias de Características Agrupadas (Permutation)', fontsize=16)
    plt.gca().invert_yaxis()
    
    for i, row in enumerate(top_features.itertuples()):
        if row.n_features > 1:
            text_position = row.importance_mean * text_factor if log_scale else row.importance_mean + row.importance_std + text_factor
            plt.text(text_position, i, f'({row.n_features})',
                      va='center', fontsize=14, color='darkgray')
    
    plt.tight_layout()
    plt.show()

def plot_internal_model_importance(grouped_gain_df, experiment_name, top_n=20):
    """
    Visualiza las importancias de características agrupadas basadas en el método 
    interno del modelo (Gain, Gini, etc.).
    """
    
    df_plot = grouped_gain_df[grouped_gain_df['experiment'] == experiment_name].head(top_n)
    
    plt.figure(figsize=(11, 8))
    sns.barplot(data=df_plot, y="feature", x="importance_mean", palette="viridis")
    
    beneficio = df_plot.iloc[0]['beneficio'] if not df_plot.empty else 'N/A'
    
    plt.title(f"Importancia relativa de grupos de características (Interna del Modelo) - {experiment_name}\nBeneficio Medio: {beneficio:.4f}", fontsize=14)
    plt.xlabel("Importancia relativa (%)")
    plt.ylabel("")
    
    for c in plt.gca().containers:
        plt.gca().bar_label(c, fmt="%.2f%%", fontsize=9)
    
    plt.tight_layout()
    plt.show()

    
# ------------------------------------------------------------------
# 3. ANÁLISIS 1: Permutation Importance
# ------------------------------------------------------------------
permutation = True

if permutation:
    logger.info("\n" + "="*80)
    logger.info("INICIANDO ANÁLISIS DE PERMUTATION IMPORTANCE")
    logger.info("="*80)
    
    perm_importance_df, grouped_importance_df, x_test_df = analyze_feature_importance_from_coded_pkl(
        str(coded_pkl_path), str(model_path), config_path=str(config_path), n_repeats=10
    )
    
    top_n = 20
    logger.info(f"\n--- Top {top_n} Características Más Importantes (Permutation Agrupada) ---")
    print(grouped_importance_df[['feature', 'importance_mean', 'importance_std', 'n_features']].head(top_n).to_string(index=False))
    
    plot_grouped_feature_importances(grouped_importance_df, top_n=top_n, log_scale=True)

# ------------------------------------------------------------------
# 4. ANÁLISIS 2: Importancia Interna del Modelo (Flexible y Corregida)
# ------------------------------------------------------------------

top_n = 20

logger.info("\n" + "="*80)
logger.info("INICIANDO ANÁLISIS DE IMPORTANCIA INTERNA DEL MODELO (CORREGIDO)")
logger.info("="*80)

grouped_internal_importance_df = get_model_internal_importance(
    str(model_path), 
    str(coded_pkl_path), 
    MODEL_FOLDER, 
    config_path=str(config_path)
)

logger.info(f"\n--- Top {top_n} Características Más Importantes (Interna Agrupada) ---")
print(grouped_internal_importance_df[['feature', 'importance_mean']].head(top_n).to_string(index=False))

plot_internal_model_importance(grouped_internal_importance_df, MODEL_FOLDER, top_n=top_n)

logger.info("\nPROCESO COMPLETADO. Se han generado dos gráficas de importancia con agrupación dinámica.")