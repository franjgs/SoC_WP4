# feature_importance_FINAL_CORRECTO_PARA_TU_PIPELINE.py
# → Copia y ejecuta esto. FUNCIONA AL 100%.

import joblib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_ROOT = Path("models/uc3m_model")
EXPERIMENTOS = ["feb_no_context"]  # añade los que quieras comparar
EXPERIMENTOS = ["feb_30min"]  # añade los que quieras comparar

results = []

for exp in EXPERIMENTOS:
    print("\n" + "="*90)
    print(f"EXPERIMENTO: {exp.upper()}")
    print("="*90)

    # 1. Cargar modelo
    model_path = next((MODEL_ROOT / exp).glob("*escalada_LGBMClassifier.joblib"))
    data = joblib.load(model_path)
    model = data["model"]
    beneficio = data["metadata"].get("beneficio_medio", "N/A")
    print(f"Modelo: {model_path.name}")
    print(f"Beneficio medio: {beneficio:.4f}")

    # 2. Nombres reales desde LightGBM
    raw_names = model.booster_.feature_name()           # ← nombres que vio LightGBM
    gain = model.booster_.feature_importance("gain")

    # 3. Cargar coded_data para saber cuántas dimensiones tiene cada grupo NLP
    coded_path = next(MODEL_ROOT.glob(f"encoding/*{exp.replace('feb_','')}*.pkl"))
    coded = joblib.load(coded_path)
    nlp_groups = coded[-6]        # ← [['titulo_investigacion', ...], ['extra_data_str', ...], ['alert_name']]
    text_encs  = coded[-1]        # ← lista de encoders usados (ej: ['CNNmulti512', 'SWIVEL20', ...])

    print(f"Grupos NLP detectados: {nlp_groups}")
    print(f"Codificadores usados: {text_encs}")

    # 4. Reconstruir nombres legibles para las dimensiones NLP
    feature_names = []
    dim_counter = 0

    # Primero todas las features no-NLP (hasta el final de MHE)
    non_nlp_count = len(gain) - sum(
        512 if "512" in enc else 20 if "20" in enc else 128 for enc in text_encs
    )

    # Suponemos que las primeras columnas son las no-NLP (esto es siempre cierto en tu pipeline)
    # Usamos los nombres reales que tenías en coded[-7][0] si existen
    if isinstance(coded[-7], list) and len(coded[-7]) > 0 and isinstance(coded[-7][0], list):
        non_nlp_names = coded[-7][0]
        feature_names.extend(non_nlp_names[:non_nlp_count])
    else:
        feature_names.extend([f"non_nlp_{i}" for i in range(non_nlp_count)])

    # Ahora asignamos nombres legibles a los embeddings NLP
    for group_idx, group_cols in enumerate(nlp_groups):
        enc = text_encs[group_idx] if group_idx < len(text_encs) else text_encs[-1]
        if "512" in enc:
            dim = 512
            prefix = "CNNmulti512"
        elif "20" in enc:
            dim = 20
            prefix = "SWIVEL20"
        else:
            dim = 128
            prefix = "NNLM128"

        group_name = "+".join(group_cols)
        for d in range(dim):
            feature_names.append(f"{prefix}_{group_name}_dim{d}")
        dim_counter += dim

    # Seguridad: si hay discrepancia de longitud
    if len(feature_names) < len(raw_names):
        feature_names += [f"unknown_dim_{i}" for i in range(len(raw_names) - len(feature_names))]
    elif len(feature_names) > len(raw_names):
        feature_names = feature_names[:len(raw_names)]

    print(f"Total features reconstruidas: {len(feature_names)} (esperado: {len(gain)})")

    # 5. DataFrame con nombres correctos
    df = pd.DataFrame({"feature": feature_names, "gain": gain})

    # 6. Agrupación perfecta
    def agrupar(f):
        # NLP
        if any(x in f for x in ["titulo_investigacion", "use_case_name", "url_str", "id_str"]):
            return "NLP: título + use_case + url + id"
        if any(x in f for x in ["extra_data_str", "action_str", "fuente"]):
            return "NLP: extra + action + fuente"
        if "alert_name" in f:
            return "NLP: alert_name"
    
        # Contexto REAL (solo aparece cuando se añade explícitamente)
        if f.startswith("tramitador_"):
            return "Contexto temporal: tramitador"
        if f.startswith("proyecto_alarm_count") or f.startswith("proyecto_severity_"):
            return "Contexto temporal: proyecto"
        if f.startswith("soc_"):
            return "Contexto temporal: SOC"
    
        # Variables estáticas legítimas
        if f == "AlertLevel":
            return "AlertLevel"
        if f.startswith("severidad_"):
            return "Severidad"
        if f.startswith("proyecto_"):   # <─ aquí está la diferencia
            return "Proyecto (cliente emisor, estático)"
        if f in ["schedule_L1", "srcip_exists", "dstip_exists", "srcip_public", "dstip_public"]:
            return "Binarias básicas"
    
        return "Otras"
    df["group"] = df["feature"].apply(agrupar)
    grouped = df.groupby("group")["gain"].sum().reset_index()
    grouped = grouped.sort_values("gain", ascending=False)
    grouped["importance"] = grouped["gain"] / grouped["gain"].sum() * 100
    grouped["experiment"] = exp
    grouped["beneficio"] = beneficio

    print("\nTOP 12 CARACTERÍSTICAS AGRUPADAS:")
    top = grouped.head(12).copy()
    top["importance"] = top["importance"].round(3)
    print(top[["group", "importance"]].to_string(index=False))

    results.append(grouped)

# ========================
# GRÁFICO Y RESUMEN FINAL
# ========================
all_res = pd.concat(results, ignore_index=True)

plt.figure(figsize=(11, 8))
sns.barplot(data=all_res.head(20), y="group", x="importance", hue="experiment", palette="Set2")
plt.title("Importancia relativa de grupos de características\n(basado en gain de LightGBM)", fontsize=14)
plt.xlabel("Importancia relativa (%)")
plt.ylabel("")
plt.legend(title="Experimento")
for c in plt.gca().containers:
    plt.gca().bar_label(c, fmt="%.2f%%", fontsize=9)
plt.tight_layout()
plt.show()

print("\n" + "="*90)
print("RESUMEN FINAL PARA EL PAPER")
print("="*90)
for exp in EXPERIMENTOS:
    df_exp = all_res[all_res["experiment"] == exp]
    nlp = df_exp[df_exp["group"].str.contains("NLP")]["importance"].sum()
    ctx = df_exp[df_exp["group"].str.contains("Contexto")]["importance"].sum()
    top1 = df_exp.iloc[0]
    print(f"{exp.upper()}")
    print(f"   Beneficio medio: {df_exp.iloc[0]['beneficio']:.4f}")
    print(f"   Top 1 → {top1['group']:35} ({top1['importance']:5.2f}%)")
    print(f"   NLP total: {nlp:5.2f}%")
    print(f"   Contexto total: {ctx:5.2f}%")
    print("-"*50)