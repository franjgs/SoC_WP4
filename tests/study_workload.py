#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 17 11:52:14 2024

@author: mlazaro
"""
# -----------------------------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# -----------------------------------------------------------------------------
# basic python libraries


import logging
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uc3m.uc3mprep import func_load_data, func_preprocessing, func_uniform
from uc3m.uc3mstats import calculate_contextual_alarm_statistics

import seaborn as sns


plt.rcdefaults()
plt.rcParams.update(
    {"font.size": 14}
)  # You can adjust the font size as needed


# -----------------------------------------------------------------------------
# Data parameters
# -----------------------------------------------------------------------------
# FILLED_DATA = 'data/interim/preprocess_v0/preprocess_2024/dataset_filled/'
DATA_PATH = "data/interim/raw/"

year = "2025"
final_month = "abril"
alarms_label_colname = "Label"
# alarms_get_labels_colname = (
#     "escalada"  # 'escalada', 'reportado', 'tipo_cierre_2'
# )
alarms_get_labels_colname = [
    "escalada", 
    # "reportado",
    # "tipo_cierre_2"
]

# -----------------------------------------------------------------------------
# INITIALIZE LOGGER
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.getLogger().setLevel(logging.DEBUG)
FORMAT = "%(asctime)-15s %(message)s"
logging.basicConfig(
    format=FORMAT, level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S"
)
mpl_logger = logging.getLogger("matplotlib")
mpl_logger.setLevel(logging.WARNING)


# -----------------------------------------------------------------------------
# Input / Output files
# -----------------------------------------------------------------------------
data_path = os.path.join(DATA_PATH, "dataset_%s_%s.csv"%(year, final_month)) 
weight_path = "sample_weight_dinamic_expertise"


# -----------------------------------------------------------------------------
# Simulation Params
# -----------------------------------------------------------------------------

# Parameters for a possible uniformization of identical patterns
flag_uniform = True
mode_uniform = 'dynamic' # 'single', 'last', 'majority', 'weighted_majority', 'dynamic'
weight_positive = 1

drop_titulo = ["lucia", "cert-eu"]
use_NLP = True
encoding_NLP = ["CNNmulti512", "SWIVEL20"]
projects_drop = [
    "insta",
    #"schlutia",
    "onodajunjiro",
    "savonlinna",
    "savonlinna_pre",
]  # ,'kring']

alarms_timestamp_colname = "@timestamp0"
alarms_time_format = "%Y-%m-%d %H:%M:%S"

get_top = None
project_start_date = None

# Type of binary encoding [string] 'OneZero', 'PlusMinusOne'
binary_type = "PlusMinusOne"
bincat_dict = {"schedule_L1": "24x7"}
# Type of normalization of muneric data [string, 'MinMax', 'MinMaxOne, 'Standard', 'MaxAbs']
normalization = "Standard"
# ------------------------------------------------------------------------------
# DEFINING FEATURES
# ------------------------------------------------------------------------------
# Define the features for different categories
nlp_feats = [
    ["titulo_investigacion", "use_case_name", "url_str", "id_str"],
    ["extra_data_str", "action_str", "fuente"],
    ["alert_name"],
]

purely_categorical_feats = [
    "proyecto",
    "severidad",
    "srccountry",
    "dstcountry",
    "user_str",
    "protocol_str",
    "status_str",
    "use_case_id"
]
multiple_categorical_feats = []
numeric_feats = ["AlertLevel"]
#numeric_feats = ["AlertLevel", "numero_eventos"]

# Flag to determine if contextual stats are needed
use_contextual_stats = True # False #  Set to False if contextual stats are not needed

binary_feats = [
    "schedule_L1",
    "srcip_exists",
    "dstip_exists",
    "srcip_public",
    "dstip_public",
]

if len(nlp_feats) > 0:
    if type(nlp_feats[0]) == str:
        feats2lower = nlp_feats + purely_categorical_feats + ["description"]
    else:
        feats2lower = (
            sum(nlp_feats, []) + purely_categorical_feats + ["description"]
        )
else:
    feats2lower = purely_categorical_feats + ["description"]


# --- GROUPING ALL FEATURES ---------------------------------------------------
features = [
    binary_feats,
    numeric_feats,
    purely_categorical_feats,
    multiple_categorical_feats,
    nlp_feats,
]

feats2drop = [
    "id_nuntiare",
    "duplicada",
    "motivo_sla",
]

feats2keep = [
    "@timestamp0",
    "id_alerta",
    "titulo_investigacion",
    "numero_eventos",
    "proyecto",
    "schedule_L1",
    "severidad",
    "alert_name",
    "AlertLevel",
    "escalada_L2",
    "escalada_procedimiento",
    "reportado",
    "fuente",
    "weight",
]


###############################################################################
###                          MAIN EXECUTION                                 ###
###############################################################################

# 1. Loading alarms data
logger.info("LOADING : Alarms from {}".format(data_path))
logger.info("          Weights from {}".format(weight_path))
df_alarms = func_load_data(
    data_path,
    weight_path,
    alarms_get_labels_colname=alarms_get_labels_colname,
    feats2drop=feats2drop,
)

# df_alarms = df_alarms[-nSamples:]

# Preprocessing alarms data
logger.info("PREPROCESSING Alarms")
df_alarms = func_preprocessing(
    df_alarms,
    drop_titulo=drop_titulo,
    projects2drop=projects_drop,
    get_top=get_top,
    project_start_date=project_start_date,
    feats2lower=feats2lower,
)

if flag_uniform:
    logger.info('UNIFORMING Alarms')    
    def flatten_mixed_list(mixed_list):
        flattened_list = []
        for element in mixed_list:
            if isinstance(element, list):
                flattened_list.extend(element)
            else:
                flattened_list.append(element)
        return flattened_list
    
    features_flat = flatten_mixed_list(features)
    features_flat = flatten_mixed_list(features_flat)
    df_alarms = func_uniform(df_alarms, columns_uni=features_flat, 
                             mode=mode_uniform, 
                             weight_positive = weight_positive)


# --- Define the columns to be checked ---
alarm_count_column = 'tramitador_alarm_count' # 'tramitador_severity_critical_count' # 'soc_severity_critical_count' # 'tramitador_alarm_count' #   # Desired alarm count column
label_column = 'Label0' # 'reportado' # 'escalada_L2' #   # Desired label column

df_alarms[label_column] = df_alarms[label_column].astype(int)

# --- Define the time period ---
start_date = pd.to_datetime('2025-03-01')
end_date = pd.to_datetime('2025-04-30 23:59:59')

window_sizes = [pd.Timedelta(hours=h) for h in [0.25, 0.5, 1, 2, 4, 6, 12, 24, 48, 72]]
# window_sizes = [pd.Timedelta(hours=h) for h in [4]]

results = []

for window in window_sizes:
    df_temp = df_alarms.copy()
    df_temp = calculate_contextual_alarm_statistics(df_temp, window_size=window)
    
    # Ensure datetime format and set index
    df_temp['@timestamp0'] = pd.to_datetime(df_temp['@timestamp0'])
    df_temp = df_temp.set_index('@timestamp0')
    
    # Filter data in the desired time period
    period_data = df_temp.loc[start_date:end_date]
    
    # Calculate grouped statistics of the alarm count within the previous window_size hours,
    # separated by the values in the label column (e.g., 0 for non-dangerous, 1 for dangerous).
    # Computes the mean and standard deviation of this alarm count for each label.

    grouped = period_data.groupby(label_column)[alarm_count_column].agg(['mean', 'std', 'count'])
    
    # Compute mean difference and relative change between classes (if both exist)
    if 0 in grouped.index and 1 in grouped.index:
        mean_0 = grouped.loc[0, 'mean']
        mean_1 = grouped.loc[1, 'mean']
        mean_diff = mean_1 - mean_0
        # Calculate relative change with respect to the mean of label 0
        relative_change = (mean_diff / mean_0) * 100 if mean_0 != 0 else float('inf')
    else:
        mean_diff = None
        relative_change = None
    
    results.append({
        'window_size': window.total_seconds() / 3600,
        'mean_0': grouped.loc[0, 'mean'] if 0 in grouped.index else None,
        'mean_1': grouped.loc[1, 'mean'] if 1 in grouped.index else None,
        'std_0': grouped.loc[0, 'std'] if 0 in grouped.index else None,
        'std_1': grouped.loc[1, 'std'] if 1 in grouped.index else None,
        'mean_diff': mean_diff,
        'change_diff': relative_change,
    })

    # Convert timestamps to string for the plot title
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    
    # Box Plot
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=period_data.reset_index(), x=label_column, y=alarm_count_column)
    plt.title(f'{alarm_count_column} Distribution by {label_column} ({start_str} to {end_str})\nWindow = {window}')
    plt.xlabel(label_column)
    plt.ylabel(alarm_count_column)
    plt.tight_layout()
    plt.show()
    
    # Scatter Plot
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=period_data.reset_index(), x='@timestamp0', y=alarm_count_column, hue=label_column, alpha=0.8, s=50)
    plt.title(f'{alarm_count_column} Over Time Colored by {label_column} ({start_str} to {end_str})\nWindow = {window}')
    plt.xlabel('Timestamp')
    plt.ylabel(alarm_count_column)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"\nStatistics of {alarm_count_column} Grouped by {label_column} for {start_str} to {end_str}:")
    print(grouped)

# Final summary table
df_results = pd.DataFrame(results)
print(df_results)

logger.info("   * DataFrame enhanced with basic alarm count statistics")
