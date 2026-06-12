#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 15 09:42:28 2025

@author: fran
"""

# -----------------------------------------------------------------------------
# IMPORT REQUIRED LIBRARIES (as in the previous full code)
# -----------------------------------------------------------------------------
import logging
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from libraries.uc3mprep import func_load_data, func_preprocessing, func_uniform
from libraries.uc3mstats import calculate_contextual_alarm_statistics

# -----------------------------------------------------------------------------
# Data parameters (as in the previous full code)
# -----------------------------------------------------------------------------
DATA_PATH = "data/interim/raw/"
year = "2025"
final_month = "septiembre"
alarms_label_colname = "Label"
alarms_get_labels_colname = ["escalada"] # ["reportado"]

# -----------------------------------------------------------------------------
# INITIALIZE LOGGER (as in the previous full code)
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.getLogger().setLevel(logging.INFO)
FORMAT = "%(asctime)-15s %(message)s"
logging.basicConfig(format=FORMAT, level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S")
mpl_logger = logging.getLogger("matplotlib")
mpl_logger.setLevel(logging.WARNING)

# -----------------------------------------------------------------------------
# Input / Output files (as in the previous full code)
# -----------------------------------------------------------------------------
data_path = os.path.join(DATA_PATH, f"dataset_{year}_{final_month}.csv")
weight_path = "sample_weight_dinamic_expertise"

# -----------------------------------------------------------------------------
# Simulation Params (as in the previous full code)
# -----------------------------------------------------------------------------
flag_uniform = True
mode_uniform = 'dynamic'
weight_positive = 1
drop_titulo = ["lucia", "cert-eu"]
use_NLP = True
encoding_NLP = ["CNNmulti512", "SWIVEL20"]
projects_drop = ["insta", "onodajunjiro", "savonlinna", "savonlinna_pre"]
alarms_timestamp_colname = "@timestamp0"
alarms_time_format = "%Y-%m-%d %H:%M:%S"
get_top = None
project_start_date = None
binary_type = "PlusMinusOne"
bincat_dict = {"schedule_L1": "24x7"}
normalization = "Standard"

# ------------------------------------------------------------------------------
# DEFINING FEATURES (as in the previous full code)
# ------------------------------------------------------------------------------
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
binary_feats = [
    "schedule_L1",
    "srcip_exists",
    "dstip_exists",
    "srcip_public",
    "dstip_public",
]

if nlp_feats:
    feats2lower = (
        sum(nlp_feats, []) if isinstance(nlp_feats[0], list) else nlp_feats
    ) + purely_categorical_feats + ["description"]
else:
    feats2lower = purely_categorical_feats + ["description"]

features = [
    binary_feats,
    numeric_feats,
    purely_categorical_feats,
    multiple_categorical_feats,
    nlp_feats,
]

feats2drop = ["id_nuntiare", "duplicada", "motivo_sla"]
feats2keep = ["@timestamp0", "id_alerta", "titulo_investigacion", "numero_eventos",
              "proyecto", "schedule_L1", "severidad", "alert_name", "AlertLevel",
              "escalada_L2", "escalada_procedimiento", "reportado", "fuente", "weight"]

###############################################################################
###                               MAIN EXECUTION
###############################################################################

# 1. Loading and Preprocessing (as in the previous full code)
logger.info(f"LOADING : Alarms from {data_path}")
logger.info(f"          Weights from {weight_path}")
df_alarms = func_load_data(
    data_path,
    weight_path,
    alarms_get_labels_colname=alarms_get_labels_colname,
    feats2drop=feats2drop,
)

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
                             weight_positive=weight_positive)

# --- Define the label column ---
alarm_count_column = 'proyecto_alarm_count' # 'soc_alarm_count' # 'tramitador_alarm_count' # 'soc_alarm_count' #  'tramitador_severity_high_count' #  'proyecto_severity_critical_count' # 
label_column = 'Label0'
df_alarms[label_column] = df_alarms[label_column].astype(int)

# --- Define the time period for the first part ---
start_date = pd.to_datetime('2025-01-01 00:00:00')
end_date = pd.to_datetime('2025-04-30 23:59:59')
window_sizes = [pd.Timedelta(hours=h) for h in [1, 2, 4]]
smooth_interval = '28D'
show_confidence_intervals = False # True #  # Set to False to show only the mean
normalize_results = False # True # 

logger.info("--- PART 1: Analysis for a specific time interval ---")

results = []
all_label_0_means = []
all_label_1_means = []
all_label_0_stds = []
all_label_1_stds = []
window_labels = []

for i, window in enumerate(window_sizes):
    df_temp = df_alarms.copy()
    df_temp = calculate_contextual_alarm_statistics(df_temp, window_size=window)

    # Ensure datetime format and set index
    df_temp['@timestamp0'] = pd.to_datetime(df_temp['@timestamp0'])
    df_temp = df_temp.set_index('@timestamp0')

    # Filter data in the desired time period
    period_data = df_temp.loc[start_date:end_date]

    # Calculate grouped statistics
    grouped = period_data.groupby(label_column)[alarm_count_column].agg(['mean', 'std', 'count'])

    # Compute mean difference and relative change
    if 0 in grouped.index and 1 in grouped.index:
        mean_diff = grouped.loc[1, 'mean'] - grouped.loc[0, 'mean']
        relative_change = (mean_diff / grouped.loc[0, 'mean']) * 100 if grouped.loc[0, 'mean'] != 0 else float('inf')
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

    # Convert timestamps to string for plot titles
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    # Box Plot
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=period_data.reset_index(), x=label_column, y=alarm_count_column)
    plt.title(f'{alarm_count_column} Distribution by {label_column} ({start_str} to {end_str}), Window = {window}')
    plt.xlabel(label_column)
    plt.ylabel(alarm_count_column)
    plt.tight_layout()
    plt.show()

    # Scatter Plot
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=period_data.reset_index(), x='@timestamp0', y=alarm_count_column, hue=label_column, alpha=0.8, s=50)
    plt.title(f'{alarm_count_column} Over Time by {label_column} ({start_str} to {end_str}), Window = {window}')
    plt.xlabel('Timestamp')
    plt.ylabel(alarm_count_column)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    # Print statistics
    print(f"\nStatistics of {alarm_count_column} Grouped by {label_column} for {start_str} to {end_str}, Window = {window}:")
    print(grouped)

    logger.info("--- PART 2: Analysis over the full time span with smoothing ---")

    # --- Apply rolling mean and standard deviation ---
    rolling_mean = df_temp.groupby(label_column)[alarm_count_column].rolling(window=smooth_interval, center=False).mean()
    rolling_std = df_temp.groupby(label_column)[alarm_count_column].rolling(window=smooth_interval, center=False).std()

    # Normalize by the window size (in hours)
    window_duration_hours = window.total_seconds() / 3600 if normalize_results else 1 
    normalized_rolling_mean = rolling_mean / window_duration_hours
    normalized_rolling_std = rolling_std / window_duration_hours

    # Reset index
    normalized_rolling_mean = normalized_rolling_mean.reset_index()
    normalized_rolling_std = normalized_rolling_std.reset_index()
    
    # --- Plot the smoothed metric with confidence intervals ---
    plt.figure(figsize=(16, 8))
    
    # Plot for Label 0
    df_label_0_mean = normalized_rolling_mean[normalized_rolling_mean[label_column] == 0].sort_values(by='@timestamp0')
    df_label_0_std = normalized_rolling_std[normalized_rolling_std[label_column] == 0].sort_values(by='@timestamp0')[alarm_count_column] # Use the defined column
    plt.plot(df_label_0_mean['@timestamp0'], df_label_0_mean[alarm_count_column], label=f'Smoothed {alarm_count_column}/hour (Label=0)', alpha=0.7, color='blue')
    if show_confidence_intervals:
        plt.fill_between(df_label_0_mean['@timestamp0'],
                         np.maximum(0, df_label_0_mean[alarm_count_column] - df_label_0_std),
                         df_label_0_mean[alarm_count_column] + df_label_0_std,
                         alpha=0.2, color='blue')
    
    # Plot for Label 1
    df_label_1_mean = normalized_rolling_mean[normalized_rolling_mean[label_column] == 1].sort_values(by='@timestamp0')
    df_label_1_std = normalized_rolling_std[normalized_rolling_std[label_column] == 1].sort_values(by='@timestamp0')[alarm_count_column] # Use the defined column
    plt.plot(df_label_1_mean['@timestamp0'], df_label_1_mean[alarm_count_column], label=f'Smoothed {alarm_count_column}/hour (Label=1)', alpha=0.7, color='orange')
    if show_confidence_intervals:
        plt.fill_between(df_label_1_mean['@timestamp0'],
                         np.maximum(0, df_label_1_mean[alarm_count_column] - df_label_1_std),
                         df_label_1_mean[alarm_count_column] + df_label_1_std,
                         alpha=0.2, color='orange')
    

    plt.title(f'{smooth_interval} Smoothed Mean + Standard Deviation of {alarm_count_column}  by Label Across a Context Window {window}')
    plt.xlabel('Time')
    plt.ylabel(f'Mean + 1 Std Dev ({alarm_count_column} / Hour, {smooth_interval} Rolling)')
    plt.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    # Store data for plotting
    label_0_mean_df = normalized_rolling_mean[normalized_rolling_mean[label_column] == 0].sort_values(by='@timestamp0').set_index('@timestamp0')
    label_1_mean_df = normalized_rolling_mean[normalized_rolling_mean[label_column] == 1].sort_values(by='@timestamp0').set_index('@timestamp0')
    label_0_std_df = normalized_rolling_std[normalized_rolling_std[label_column] == 0].sort_values(by='@timestamp0').set_index('@timestamp0')[alarm_count_column]
    label_1_std_df = normalized_rolling_std[normalized_rolling_std[label_column] == 1].sort_values(by='@timestamp0').set_index('@timestamp0')[alarm_count_column]

    all_label_0_means.append(label_0_mean_df)
    all_label_1_means.append(label_1_mean_df)
    all_label_0_stds.append(label_0_std_df)
    all_label_1_stds.append(label_1_std_df)
    window_labels.append(f'Window={window}')
    
    # Print statistics
    print(f"\nStatistics of {alarm_count_column} Grouped by {label_column} for {start_str} to {end_str}:")
    print(grouped)


# --- Plot all superposed smoothed means at the end of the loop ---
plt.figure(figsize=(16, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(window_labels)))  # Generate a colormap

for i, window_label in enumerate(window_labels):
    color = colors[i]
    # Plot for Label 0, ensuring no negative values
    mean_label_0 = all_label_0_means[i][alarm_count_column].clip(lower=0)
    plt.plot(all_label_0_means[i].index, mean_label_0,
             label=f'Label=0 ({window_label})', alpha=0.7, color=color, linestyle='-')

    # Plot for Label 1, ensuring no negative values
    mean_label_1 = all_label_1_means[i][alarm_count_column].clip(lower=0)
    plt.plot(all_label_1_means[i].index, mean_label_1,
             label=f'Label=1 ({window_label})', alpha=0.7, color=color, linestyle='--')

plt.title(f'{smooth_interval} Rolling Mean of {alarm_count_column} per Hour by Label (Different Context Windows)')
plt.xlabel('Time')
plt.ylabel(f'Mean {alarm_count_column}  / Hour ({smooth_interval} Rolling)')
plt.legend()
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# logger.info(f"    * Plotted the {smooth_interval} rolling mean of '{alarm_count_column}' per hour over the full time span for each label, with results for each context window in the same color (solid for Label 0, dashed for Label 1), ensuring no negative values are displayed.")

# --- Plotting ---
plt.figure(figsize=(16, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(window_labels)))  # Generate a colormap

# Plot 1: Full Time Span
# plt.subplot(1, 2, 1)
for i, window_label in enumerate(window_labels):
    color = colors[i]
    # Plot for Label 0
    plt.plot(all_label_0_means[i].index, all_label_0_means[i][alarm_count_column],
             label=f'Label=0 ({window_label})', alpha=0.7, color=color, linestyle='-')
    if show_confidence_intervals:
        plt.fill_between(all_label_0_means[i].index,
                         np.maximum(0, all_label_0_means[i][alarm_count_column] - all_label_0_stds[i]),
                         all_label_0_means[i][alarm_count_column] + all_label_0_stds[i],
                         alpha=0.15, color=color)

    # Plot for Label 1
    plt.plot(all_label_1_means[i].index, all_label_1_means[i][alarm_count_column],
             label=f'Label=1 ({window_label})', alpha=0.7, color=color, linestyle='--')
    if show_confidence_intervals:
        plt.fill_between(all_label_1_means[i].index,
                         np.maximum(0, all_label_1_means[i][alarm_count_column] - all_label_1_stds[i]),
                         all_label_1_means[i][alarm_count_column] + all_label_1_stds[i],
                         alpha=0.15, color=color)

plt.title(f'{smooth_interval} Rolling Mean{" with Std Dev" if show_confidence_intervals else ""} (Full Time Span)')
plt.xlabel('Time')
plt.ylabel(f'Mean {alarm_count_column}  / Hour ({smooth_interval} Rolling)')
plt.legend()
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Plot 2: Filtered Time Interval
plt.figure(figsize=(16, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(window_labels)))  # Generate a colormap

# plt.subplot(1, 2, 2)
for i, window_label in enumerate(window_labels):
    color = colors[i]
    # Filter data for the specified time interval
    df_label_0_mean_filt = all_label_0_means[i].loc[start_date:end_date]
    df_label_0_std_filt = all_label_0_stds[i].loc[start_date:end_date]
    df_label_1_mean_filt = all_label_1_means[i].loc[start_date:end_date]
    df_label_1_std_filt = all_label_1_stds[i].loc[start_date:end_date]

    # Plot for Label 0
    plt.plot(df_label_0_mean_filt.index, df_label_0_mean_filt[alarm_count_column],
             label=f'Label=0 ({window_label})', alpha=0.7, color=color, linestyle='-')
    if show_confidence_intervals:
        plt.fill_between(df_label_0_mean_filt.index,
                         np.maximum(0, df_label_0_mean_filt[alarm_count_column] - df_label_0_std_filt),
                         df_label_0_mean_filt[alarm_count_column] + df_label_0_std_filt,
                         alpha=0.15, color=color)

    # Plot for Label 1
    plt.plot(df_label_1_mean_filt.index, df_label_1_mean_filt[alarm_count_column],
             label=f'Label=1 ({window_label})', alpha=0.7, color=color, linestyle='--')
    if show_confidence_intervals:
        plt.fill_between(df_label_1_mean_filt.index,
                         np.maximum(0, df_label_1_mean_filt[alarm_count_column] - df_label_1_std_filt),
                         df_label_1_mean_filt[alarm_count_column] + df_label_1_std_filt,
                         alpha=0.15, color=color)

plt.title(f'{smooth_interval} Rolling Mean{" with Std Dev" if show_confidence_intervals else ""} ({start_date.strftime("%Y-%m-%d")} to {end_date.strftime("%Y-%m-%d")})')
plt.xlabel('Time')
plt.ylabel(f'Mean {alarm_count_column} / Hour ({smooth_interval} Rolling)')
plt.legend(loc='upper right')  # Specify the legend location
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Final summary table
df_results = pd.DataFrame(results)
print(df_results)

logger.info("   * DataFrame enhanced with basic alarm count statistics")
