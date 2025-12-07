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
            print(f"  {i:2d}. {exp}")
        try:
            choice = int(input("\nSelect experiment number: ")) - 1
            experiment_name = experiments[choice]
        except:
            print("Invalid selection. Exiting.")
            return

    exp_path = MODEL_ROOT / experiment_name
    if not exp_path.exists():
        print(f"Experiment folder not found: {exp_path}")
        return

    print(f"\n{'='*100}")
    print(f" MODEL COMPARISON - EXPERIMENT: {experiment_name.upper()}")
    print(f" Path → {exp_path.resolve()}")
    print(f" Analysis date → {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*100}\n")

    results = []

    # Scan only this experiment
    for joblib_file in sorted(exp_path.rglob("*.joblib")):
        # Skip encoder files and ensemble if not wanted
        if any(x in joblib_file.name for x in ["ohe_", "scaler_", "encoding", "encoded"]):
            continue
        try:
            data = joblib.load(joblib_file)
            meta = data.get("metadata", {})

            # Skip if no metadata (old files, encoders, etc.)
            if not meta:
                continue

            model_name = meta.get("model", "Unknown")
            label = meta.get("label", "unknown").upper()
            strategy = meta.get("strategy", "unknown").upper()

            # Extract benefit
            if "ENSEMBLE_FINAL" in joblib_file.name:
                model_name = "Ensemble (Alarm+Context)"
                benefit = meta.get("beneficio", 0.0)
                strategy = "ENSEMBLE"
            elif strategy == "CONF":
                benefit = meta.get("beneficio_medio", 0.0)
            elif strategy == "IND":
                benefit = meta.get("beneficio_pico", meta.get("beneficio_medio", 0.0))
            else:
                benefit = 0.0

            # Context description
            context_desc = "Alarm-only" if "no_context" in experiment_name else experiment_name.replace("feb_", "").replace("_", " ")

            results.append({
                "Rank": len(results) + 1,
                "Model": model_name,
                "Label": label,
                "Strategy": strategy,
                "Benefit": round(float(benefit), 5),
                "Std": round(float(meta.get("beneficio_std", 0.0)), 5),
                "FN": meta.get("fn_abs", "-"),
                "FP": meta.get("fp_abs", "-"),
                "Recall": f"{meta.get('recall', 0)*100:.1f}%" if meta.get('recall') is not None else "-",
                "File": joblib_file.name,
                "Date": meta.get("fecha_guardado", "").split("T")[0] or "Unknown",
                "Context": context_desc
            })

        except Exception as e:
            print(f"Could not load {joblib_file.name}: {e}")

    if not results:
        print("No valid trained models found in this experiment.")
        return

    df = pd.DataFrame(results)
    df = df.sort_values("Benefit", ascending=False).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)

    # =============================================================================
    # PRETTY TABLE OUTPUT
    # =============================================================================
    print(f"Found {len(df)} trained models in '{experiment_name}'\n")
    print(df[["Rank", "Model", "Strategy", "Benefit", "Std", "FN", "FP", "Recall", "Date"]].to_string(index=False))

    # =============================================================================
    # BEST MODEL HIGHLIGHT
    # =============================================================================
    best = df.iloc[0]
    print(f"\n{'*'*100}")
    print(f" BEST MODEL IN {experiment_name.upper()}")
    print(f"{'*'*100}")
    print(f"Rank       : #{best['Rank']}")
    print(f"Model      : {best['Model']}")
    print(f"Context    : {best['Context']}")
    print(f"Label      : {best['Label']}")
    print(f"Strategy   : {best['Strategy']}")
    print(f"Benefit    : {best['Benefit']:.5f} ± {best['Std']}")
    print(f"FN / FP    : {best['FN']} / {best['FP']}")
    print(f"Recall     : {best['Recall']}")
    print(f"Date       : {best['Date']}")
    print(f"File       : {best['File']}")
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