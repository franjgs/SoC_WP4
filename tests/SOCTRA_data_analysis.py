#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 11:13:51 2025

@author: fran
"""

import pandas as pd
import numpy as np
import os

def analyze_discrepancies(file_path):
    """
    Lee un archivo CSV, analiza las discrepancias entre dos conjuntos de columnas
    y las agrupa por la columna 'tramitador'. Las discrepancias solo se calculan
    en las filas donde los datos no son NaN.

    Parámetros:
    file_path (str): La ruta al archivo CSV.

    Retorna:
    tuple: Un tuple que contiene el DataFrame original con las columnas de discrepancia
           y un DataFrame con el recuento de discrepancias por tramitador.
    """
    
    # 1. Cargar el archivo CSV con el separador correcto (tabulador)
    try:
        df = pd.read_csv(file_path, sep=',')
    except FileNotFoundError:
        print(f"Error: El archivo no se encontró en la ruta '{file_path}'")
        return None, None
    
    # 2. Definir los conjuntos de columnas para la comparación
    grupo_soft_output = ['soft_output_escalado', 'soft_output_reportado', 'escalado_ok', 'reportado_ok']
    grupo_escalado = ['escalada_L2', 'reportado']
    
    # Asegurarse de que las columnas existan en el DataFrame
    missing_cols = [col for col in grupo_soft_output + grupo_escalado if col not in df.columns]
    if missing_cols:
        print(f"Error: Faltan las siguientes columnas en el CSV: {missing_cols}")
        return None, None

    # Limpieza y estandarización de datos booleanos
    for col in grupo_soft_output + grupo_escalado:
        df[col] = df[col].astype(str).str.lower().map({'true': True, 'false': False, 'nan': np.nan})

    # 3. Calcular las discrepancias, manejando los valores NaN
    # Se inicializan las columnas de discrepancia a False para las filas con NaN
    
    # Discrepancias entre 'soft_output_escalado' y 'escalada_L2'
    df['discrepancy_soft_output_escalado'] = False
    mask_soft_escalado = df['soft_output_escalado'].notna() & df['escalada_L2'].notna()
    df.loc[mask_soft_escalado, 'discrepancy_soft_output_escalado'] = df.loc[mask_soft_escalado, 'soft_output_escalado'] != df.loc[mask_soft_escalado, 'escalada_L2']

    # Discrepancias entre 'soft_output_reportado' y 'reportado'
    df['discrepancy_soft_output_reportado'] = False
    mask_soft_reportado = df['soft_output_reportado'].notna() & df['reportado'].notna()
    df.loc[mask_soft_reportado, 'discrepancy_soft_output_reportado'] = df.loc[mask_soft_reportado, 'soft_output_reportado'] != df.loc[mask_soft_reportado, 'reportado']

    # Discrepancias entre 'escalado_ok' y 'escalada_procedimiento' (corrección)
    df['discrepancy_escalado_ok'] = False
    mask_escalado_ok = df['escalado_ok'].notna() & df['escalada_L2'].notna() # & df['escalada_procedimiento'].notna()
    df.loc[mask_escalado_ok, 'discrepancy_escalado_ok'] = df.loc[mask_escalado_ok, 'escalado_ok'] != df.loc[mask_escalado_ok, 'escalada_L2']
    
    # Discrepancias entre 'reportado_ok' y 'duplicada' (corrección)
    df['discrepancy_reportado_ok'] = False
    mask_reportado_ok = df['reportado_ok'].notna() & df['reportado'].notna() # & df['duplicada'].notna()
    df.loc[mask_reportado_ok, 'discrepancy_reportado_ok'] = df.loc[mask_reportado_ok, 'reportado_ok'] != df.loc[mask_reportado_ok, 'reportado']

    # 4. Analizar las discrepancias por 'tramitador'
    discrepancy_counts = df.groupby('tramitador').agg(
        total_casos=('id_alerta', 'count'),
        discrepancias_soft_output_escalado=('discrepancy_soft_output_escalado', 'sum'),
        discrepancias_soft_output_reportado=('discrepancy_soft_output_reportado', 'sum'),
        discrepancias_escalado_ok=('discrepancy_escalado_ok', 'sum'),
        discrepancias_reportado_ok=('discrepancy_reportado_ok', 'sum')
    ).reset_index()

    # Calcular el porcentaje de discrepancias
    discrepancy_counts['porcentaje_discrepancias_soft_output_escalado'] = (discrepancy_counts['discrepancias_soft_output_escalado'] / discrepancy_counts['total_casos'] * 100).round(2)
    discrepancy_counts['porcentaje_discrepancias_soft_output_reportado'] = (discrepancy_counts['discrepancias_soft_output_reportado'] / discrepancy_counts['total_casos'] * 100).round(2)
    discrepancy_counts['porcentaje_discrepancias_escalado_ok'] = (discrepancy_counts['discrepancias_escalado_ok'] / discrepancy_counts['total_casos'] * 100).round(2)
    discrepancy_counts['porcentaje_discrepancias_reportado_ok'] = (discrepancy_counts['discrepancias_reportado_ok'] / discrepancy_counts['total_casos'] * 100).round(2)

    return df, discrepancy_counts


# Usar un archivo temporal para la demostración
data_path = "data/interim/raw"
temp_csv_path = os.path.join(data_path, "dataset_20250825-121212.csv")
temp_csv_path = os.path.join(data_path, "dataset_20250919.csv")
# Ejecutar la función y mostrar los resultados
df, discrepancy_results = analyze_discrepancies(temp_csv_path)

if discrepancy_results is not None:
    print("\nResultados del análisis de discrepancias por 'tramitador':")
    print(discrepancy_results)
    
    # Crea una nueva columna que sume las discrepancias de ambos tipos
    discrepancy_results['total_discrepancias_ok'] = discrepancy_results['discrepancias_escalado_ok'] + discrepancy_results['discrepancias_reportado_ok']
    
    # Ordena el DataFrame de forma descendente por la nueva columna
    discrepancy_results_sorted = discrepancy_results.sort_values(
        by='total_discrepancias_ok',
        ascending=False
    )
    
    # Muestra el DataFrame ordenado
    print(discrepancy_results_sorted.head(10))