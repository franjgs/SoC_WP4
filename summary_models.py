# -*- coding: utf-8 -*-
"""
summary_models.py - Paper-ready model comparison tool (versión actualizada)
Compara todos los modelos entrenados en un experimento, aprovechando la nueva metadata rica.
Incluye matriz de confusión, costes, α/threshold (ensemble) y configuración.
"""
import joblib
from pathlib import Path
from datetime import datetime
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_ROOT = Path("models/uc3m_model")  # Cambia si tu estructura es diferente

# =============================================================================
# MAIN FUNCTION - Compare all models in one experiment
# =============================================================================
def compare_experiment(experiment_name: str = None):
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

            # === LABEL ===
            filename = joblib_file.stem
            if "escalada" in filename.lower():
                label = "ESCALADA"
            elif "reportado" in filename.lower():
                label = "REPORTADO"
            else:
                label = meta.get("label", "UNKNOWN").upper()

            # === MODELO Y ESTRATEGIA ===
            is_ensemble = "ENSEMBLE_FINAL" in joblib_file.name
            if is_ensemble:
                model_name = "Ensemble (Alarm+Context)"
                strategy = "ENSEMBLE"
                benefit = meta.get("beneficio", 0.0)
                alpha = meta.get("alpha", "-")
                threshold = meta.get("threshold", "-")
            else:
                model_name = meta.get("model", "Unknown")
                strategy = meta.get("strategy", "UNKNOWN").upper()
                benefit = meta.get("beneficio_medio", 0.0)
                alpha = "-"
                threshold = "-"

            # === COSTE ===
            costeN = meta.get("costeN", "-")
            costeP = meta.get("costeP", "-")

            # === MATRIZ DE CONFUSIÓN ===
            cm = meta.get("confusion_matrix", [0, 0, 0, 0])
            tn, fp, fn, tp = cm if len(cm) == 4 else [0, 0, 0, 0]

            # === OTRAS MÉTRICAS ===
            std = round(float(meta.get("beneficio_std", 0.0)), 5)
            recall = f"{meta.get('recall', 0)*100:.1f}%" if meta.get('recall') is not None else "-"

            # === CONTEXTO Y FECHA ===
            context = "Alarm-only" if "no_context" in experiment_name else experiment_name.replace("feb_", "").replace("_", " ")
            date = meta.get("fecha_guardado", "").split("T")[0]
            if not date:
                date = datetime.fromtimestamp(joblib_file.stat().st_mtime).strftime('%Y-%m-%d')

            results.append({
                "Rank": 0,
                "Model": model_name,
                "Label": label,
                "Strategy": strategy,
                "α": alpha,
                "Threshold": threshold,
                "CosteN": costeN,
                "CosteP": costeP,
                "Benefit": round(float(benefit), 5),
                "Std": std,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "Recall": recall,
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

    # === TABLA PRINCIPAL ===
    print(f"Found {len(df)} models in '{experiment_name}'\n")
    print(df[[
        "Rank", "Model", "Label", 
        # "Strategy", "α", "Threshold","CosteN", "CosteP", 
        "Benefit", "Std", "TN", "FP", "FN", "TP", "Recall", "Date"
    ]].to_string(index=False))

    # === MEJOR MODELO DETALLADO ===
    best = df.iloc[0]
    print(f"\n{'*'*100}")
    print(f" BEST MODEL IN {experiment_name.upper()}")
    print(f"{'*'*100}")
    print(f"Rank       : #{best['Rank']}")
    print(f"Model      : {best['Model']}")
    print(f"Context    : {best['Context']}")
    print(f"Label      : {best['Label']}")
    print(f"Strategy   : {best['Strategy']}")
    if best['Strategy'] == "ENSEMBLE":
        print(f"α          : {best['α']}")
        print(f"Threshold  : {best['Threshold']}")
    print(f"CosteN     : {best['CosteN']}")
    print(f"CosteP     : {best['CosteP']}")
    print(f"Benefit    : {best['Benefit']:.5f} ± {best['Std']}")
    print(f"Confusion  : TN={best['TN']} | FP={best['FP']} | FN={best['FN']} | TP={best['TP']}")
    print(f"Recall     : {best['Recall']}")
    print(f"Date       : {best['Date']}")
    print(f"File       : {best['File']}")
    print(f"{'*'*100}\n")

    return df


# =============================================================================
# RUN DIRECTLY (F5 in Spyder)
# =============================================================================
if __name__ == "__main__":
    compare_experiment("feb_8h")  # Cambia según necesites
    # compare_experiment("feb_no_context")
    # compare_experiment()  # modo interactivo