# -*- coding: utf-8 -*-
"""
summary_models.py - Paper-ready model comparison tool
Compare all trained models within a specific experiment (context window).
Usage:
    compare_experiment("feb_2h")           # → all models in feb_2h
    compare_experiment("feb_no_context")   # → alarm-only baseline
    compare_experiment()                   # → interactive selection
"""

import joblib
from pathlib import Path
from datetime import datetime
import pandas as pd
import warnings

# Suppress scikit-learn version warnings (common when models were saved with older versions)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_ROOT = Path("models/uc3m_model")  # Change only if your structure is different


# =============================================================================
# MAIN FUNCTION - Compare all models in one experiment
# =============================================================================
def compare_experiment(experiment_name: str = None):
    """
    Shows a clean comparison of all models trained in a given experiment folder.
    
    Parameters
    ----------
    experiment_name : str, optional
        Name of the experiment folder (e.g., "feb_2h", "feb_no_context").
        If None, shows interactive selection.
    """
    if experiment_name is None:
        print("Available experiments:")
        experiments = sorted([p.name for p in MODEL_ROOT.iterdir() if p.is_dir() and "feb_" in p.name])
        for i, exp in enumerate(experiments, 1):
            print(f" {i:2d}. {exp}")
        try:
            choice = int(input("\nSelect experiment number: ")) - 1
            experiment_name = experiments[choice]
        except:
            print("Invalid selection.")
            return

    exp_path = MODEL_ROOT / experiment_name
    if not exp_path.exists():
        print(f"Experiment not found: {exp_path}")
        return

    print(f"\n{'='*100}")
    print(f" MODEL COMPARISON - EXPERIMENT: {experiment_name.upper()}")
    print(f" Path → {exp_path.resolve()}")
    print(f" Analysis date → {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*100}\n")

    results = []

    for joblib_file in sorted(exp_path.rglob("*.joblib")):
        if any(skip in joblib_file.name for skip in ["ohe_", "scaler_", "encoding", "encoded"]):
            continue

        try:
            data = joblib.load(joblib_file)
            meta = data.get("metadata", {})

            if not meta:
                continue

            # === EXTRACCIÓN CORRECTA DEL LABEL DEL NOMBRE DEL ARCHIVO ===
            filename = joblib_file.stem
            if "escalada" in filename:
                label = "ESCALADA"
            elif "reportado" in filename:
                label = "REPORTADO"
            else:
                label = meta.get("label", "UNKNOWN").upper()

            # === NOMBRE DEL MODELO ===
            if "ENSEMBLE_FINAL" in joblib_file.name:
                model_name = "Ensemble (Alarm+Context)"
                strategy = "ENSEMBLE"
                benefit = meta.get("beneficio", 0.0)
            else:
                model_name = meta.get("model", "Unknown")
                strategy = meta.get("strategy", "unknown").upper()
                if strategy == "CONF":
                    benefit = meta.get("beneficio_medio", 0.0)
                elif strategy == "IND":
                    benefit = meta.get("beneficio_pico", meta.get("beneficio_medio", 0.0))
                else:
                    benefit = 0.0

            # === STD CORRECTO (ahora sí se guarda en metadata) ===
            std = round(float(meta.get("beneficio_std", 0.0)), 5)

            # === CONTEXTO ===
            context = "Alarm-only" if "no_context" in experiment_name else experiment_name.replace("feb_", "").replace("_", " ")

            # === FECHA ===
            date = meta.get("fecha_guardado", "").split("T")[0]
            if not date:
                date = datetime.fromtimestamp(joblib_file.stat().st_mtime).strftime('%Y-%m-%d')

            results.append({
                "Rank": 0,  # será recalculado
                "Model": model_name,
                "Label": label,
                "Strategy": strategy,
                "Benefit": round(float(benefit), 5),
                "Std": std,
                "FN": meta.get("fn_abs", "-"),
                "FP": meta.get("fp_abs", "-"),
                "Recall": f"{meta.get('recall', 0)*100:.1f}%" if meta.get('recall') is not None else "-",
                "Date": date,
                "File": joblib_file.name,
                "Context": context
            })

        except Exception as e:
            print(f"Warning: Could not load {joblib_file.name}: {e}")

    if not results:
        print("No models found.")
        return

    df = pd.DataFrame(results)
    df = df.sort_values("Benefit", ascending=False).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)

    # === TABLA ===
    print(f"Found {len(df)} models in '{experiment_name}'\n")
    print(df[["Rank", "Model", "Label", "Strategy", "Benefit", "Std", "FN", "FP", "Recall", "Date"]].to_string(index=False))

    # === MEJOR MODELO ===
    best = df.iloc[0]
    print(f"\n{'*'*100}")
    print(f" BEST MODEL IN {experiment_name.upper()}")
    print(f"{'*'*100}")
    print(f"Rank     : #{best['Rank']}")
    print(f"Model    : {best['Model']}")
    print(f"Context  : {best['Context']}")
    print(f"Label    : {best['Label']}")
    print(f"Strategy : {best['Strategy']}")
    print(f"Benefit  : {best['Benefit']:.5f} ± {best['Std']}")
    print(f"FN / FP  : {best['FN']} / {best['FP']}")
    print(f"Recall   : {best['Recall']}")
    print(f"Date     : {best['Date']}")
    print(f"File     : {best['File']}")
    print(f"{'*'*100}\n")

    return df

# =============================================================================
# RUN DIRECTLY (F5 in Spyder)
# =============================================================================
if __name__ == "__main__":
    # Cambia aquí el experimento que quieras analizar
    compare_experiment("feb_no_context")        # ← pon aquí el que quieras
    # compare_experiment("feb_no_context")
    # compare_experiment()  # ← modo interactivo