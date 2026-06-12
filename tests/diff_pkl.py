import pickle
import numpy as np
import os
import pandas as pd

def analyze_feature_block_differences(arr1, arr2, start_idx, end_idx, block_name, coding_labels=None):
    """Analiza las diferencias en un bloque específico de características."""
    block1 = arr1[:, start_idx:end_idx]
    block2 = arr2[:, start_idx:end_idx]
    diff = np.abs(block1 - block2)
    
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"  Bloque '{block_name}' (columnas {start_idx}:{end_idx}):")
    print(f"    Diferencia máxima: {max_diff:.2e}")
    print(f"    Diferencia media: {mean_diff:.2e}")
    print(f"    Número de elementos con diferencia > 1e-6: {np.sum(diff > 1e-6)}")
    
    if max_diff > 1e-6:
        significant_cols = np.sum(np.max(diff, axis=0) > 1e-6)
        print(f"    Número de columnas con diferencias significativas: {significant_cols}")
    
    return max_diff, mean_diff

def compare_coded_pkl_files_with_blocks(file1_path, file2_path, coding_labels):
    """Compara dos archivos coded.pkl identificando diferencias por bloques de características."""
    print(f"Comparando archivos: {file1_path} vs {file2_path}")
    
    try:
        with open(file1_path, 'rb') as f1:
            coded_data1 = pickle.load(f1)
        with open(file2_path, 'rb') as f2:
            coded_data2 = pickle.load(f2)
    except Exception as e:
        print(f"Error al cargar los archivos: {e}")
        return None
    
    x_train1 = coded_data1[0][0]  # Primer elemento de x_train_list
    x_train2 = coded_data2[0][0]
    x_test1 = coded_data1[1][0]  # Primer elemento de x_test_list
    x_test2 = coded_data2[1][0]
    
    # Definir los rangos de columnas para cada tipo de característica
    num_cols = len(coding_labels)  # Número de columnas que no son NLP
    nlp_cols = x_train1.shape[1] - num_cols  # Columnas de embeddings NLP
    
    block_definitions = [
        ("Numéricas", 0, len(coding_labels)),
        ("NLP Embeddings", len(coding_labels), x_train1.shape[1])
    ]
    
    print(f"\nAnálisis de diferencias por bloques de características:")
    print(f"Total de columnas: {x_train1.shape[1]}")
    print(f"Columnas explícitas (NUM+BIN+OHE+MHE): {num_cols}")
    print(f"Columnas NLP: {nlp_cols}")
    
    print(f"\n--- Análisis en x_train ---")
    for block_name, start_idx, end_idx in block_definitions:
        analyze_feature_block_differences(x_train1, x_train2, start_idx, end_idx, block_name)
    
    print(f"\n--- Análisis en x_test ---")
    for block_name, start_idx, end_idx in block_definitions:
        analyze_feature_block_differences(x_test1, x_test2, start_idx, end_idx, block_name)
    
    # Análisis más detallado dentro del bloque de características explícitas
    print(f"\n--- Análisis detallado del bloque de características explícitas (columnas 0:{num_cols}) ---")
    block_diff = np.abs(x_train1[:, :num_cols] - x_train2[:, :num_cols])
    max_diff_per_col = np.max(block_diff, axis=0)
    
    significant_cols = np.sum(max_diff_per_col > 1e-6)
    if significant_cols > 0:
        significant_indices = np.where(max_diff_per_col > 1e-6)[0]
        print(f"Columnas con diferencias > 1e-6: {significant_cols}")
        for idx in significant_indices[:10]:  # Mostrar las primeras 10
            print(f"  Columna {idx} ({coding_labels[idx] if idx < len(coding_labels) else 'NLP'}): "
                  f"diferencia máxima = {max_diff_per_col[idx]:.2e}")
        if len(significant_indices) > 10:
            print(f"  ... y {len(significant_indices) - 10} columnas más")
    else:
        print("No hay columnas con diferencias mayores a 1e-6 en el bloque de características explícitas.")
    
    # Resumen global
    global_max_diff = np.max(np.abs(x_train1 - x_train2))
    print(f"\nResumen global:")
    print(f"Diferencia máxima global en x_train: {global_max_diff:.2e}")
    print(f"Diferencia máxima en bloque de características explícitas: "
          f"{np.max(np.abs(x_train1[:, :num_cols] - x_train2[:, :num_cols])):.2e}")
    print(f"Diferencia máxima en embeddings NLP: "
          f"{np.max(np.abs(x_train1[:, num_cols:] - x_train2[:, num_cols:])):.2e}")

# Uso del código
file1_path = 'models/coded_data_dataset_2025_febrero_esc_no_context_Birdy.pkl'
file2_path = 'models/coded_data_dataset_2025_febrero_esc_no_context_Macario.pkl'

# Cargar uno de los archivos para obtener las etiquetas de codificación
with open(file2_path, 'rb') as f:
    coded_data = pickle.load(f)
coding_labels = coded_data[5][0]  # coding_labels del primer fold

compare_coded_pkl_files_with_blocks(file1_path, file2_path, coding_labels)