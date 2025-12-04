# -*- coding: utf-8 -*-
"""
summary_models.py
Versión para usar directamente en Spyder (F5 y listo).
Muestra un resumen bonito organizado de todos tus modelos entrenados.
"""

import os
import joblib
from pathlib import Path
from datetime import datetime

# =============================================================================
# CONFIGURACIÓN (ajusta solo si cambias la ruta)
# =============================================================================
MODEL_ROOT = Path("models/uc3m_model")   # <-- ruta base de tus experimentos

# =============================================================================
# Función principal (se ejecuta al pulsar F5)
# =============================================================================
def resumen_modelos():
    print(f"\n{'='*90}")
    print(f" RESUMEN DE TODOS LOS MODELOS ENTRENADOS")
    print(f" Ruta base → {MODEL_ROOT.resolve()}")
    print(f" Fecha y hora → {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*90}\n")

    results = []

    # Recorremos todos los .joblib (incluidos los BEST_OVERALL si los quieres)
    for joblib_file in sorted(MODEL_ROOT.rglob("*.joblib")):
        try:
            data = joblib.load(joblib_file)
            model = data["model"]
            meta = data["metadata"]

            label = meta.get("label", "desconocido")
            strategy = meta.get("strategy", "desconocido")
            config = meta.get("config", {})

            # Métrica según estrategia
            if strategy == "conf":
                metric = meta.get("beneficio_medio")
                metric_name = "medio"
            else:
                metric = meta.get("beneficio_pico")
                metric_name = "pico"

            results.append({
                "directorio": joblib_file.parent.name,
                "archivo": joblib_file.name,
                "etiqueta": label,
                "modelo": meta.get("model", "desconocido"),
                "estrategia": strategy,
                "métrica": metric,
                "tipo_métrica": metric_name,
                "fecha": meta.get("fecha_guardado", "desconocida").split("T")[0],
                "config": config
            })
        except Exception as e:
            print(f"Error cargando {joblib_file.name}: {e}")

    if not results:
        print("No se encontraron modelos entrenados.")
        return

    # Ordenamos por métrica descendente
    results.sort(key=lambda x: x["métrica"] if x["métrica"] is not None else 0, reverse=True)

    # Tabla bonita
    print(f"{'RANK':<4} {'DIRECTORIO':<18} {'ETIQUETA':<10} {'MODELO':<15} {'MÉTRICA':<12} {'TIPO':<8} {'FECHA':<12} {'ARCHIVO'}")
    print("-" * 120)

    for i, r in enumerate(results, 1):
        met = f"{r['métrica']:.5f}" if r['métrica'] is not None else "N/A"
        print(f"{i:<4} {r['directorio']:<18} {r['etiqueta']:<10} {r['modelo']:<15} "
              f"{met:<12} {r['tipo_métrica']:<8} {r['fecha']:<12} {r['archivo']}")

    # El mejor modelo
    best = results[0]
    print(f"\n{'*'*90}")
    print(f" MEJOR MODELO ENCONTRADO")
    print(f"{'*'*90}")
    print(f"Directorio       : {best['directorio']}")
    print(f"Etiqueta         : {best['etiqueta']}")
    print(f"Modelo           : {best['modelo']}")
    print(f"Métrica ({best['tipo_métrica']})   : {best['métrica']:.5f}")
    print(f"Archivo          : {best['archivo']}")
    print(f"Fecha guardado   : {best['fecha']}")
    print(f"\nConfiguración completa:")
    for k, v in best['config'].items():
        print(f"   • {k}: {v}")
    print(f"{'*'*90}\n")

# =============================================================================
# ¡EJECUTA ESTO EN SPYDER!
# =============================================================================
if __name__ == "__main__":
    resumen_modelos()
else:
    # Si lo importas desde otro script, también puedes llamarlo directamente
    resumen_modelos()