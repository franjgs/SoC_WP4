# SoC_WP4 – Detección automática de escalado de alarmas
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-green)](https://lightgbm.readthedocs.io/)
[![NLP](https://img.shields.io/badge/NLP-Text\%20Processing-blue)](https://www.nltk.org/)
![Estado](https://img.shields.io/badge/status-in\%20development-yellow)

Repositorio oficial del sistema desarrollado para el **WP4 del proyecto SOCTRA** (2023-2025).

**Objetivo**: Clasificar alarmas del SOC para decidir si requieren **escalado L2** o pueden resolverse en L1, maximizando el **beneficio normalizado** con costes asimétricos (coste FN \neq coste FP).

**Mejor resultado obtenido (diciembre 2025)**  
Beneficio normalizado = **0.924** | FN = **0** | Recall = **100 %** | FP ≈ 4 390

## Características principales

- Dos fuentes de información complementarias:
  - **Alarm features** (título, AlertLevel, severidad, NLP, metadatos estáticos)
  - **Context features** (estadísticas temporales por tramitador/proyecto)
- **Modo ensemble inteligente**: dos modelos independientes + combinación ponderada (α) con optimización automática de α y threshold
- Métrica de negocio personalizada (beneficio normalizado cost-sensitive)
- Soporte completo para LightGBM y MLPBayesBinW (cost-sensitive)
- Arquitectura modular, totalmente reproducible y preparada para producción

## Estructura del código
```
src/
├── data_loading.py         → carga del dataset
├── preprocessing.py        → limpieza y uniformización
├── contextual_features.py  → cálculo de estadísticas temporales (ctx_*)
├── splitting.py            → split temporal train/test
├── encoding.py             → codificación + soporte dual (1 o 2 coded_data)
├── training.py             → entrenamiento + ensemble automático
├── ensembles.py            → combinación ponderada + optimizador de α/threshold
└── utils.py                → métricas, logging y prints

libraries/                  ← Funciones legacy del proyecto SOCTRA (2 indica modificación)
├── uc3mcod2.py
├── mlpbayesian2.py
├── uc3mprep2.py
├── uc3mstats_final.py
└── labelswitching.py
```

## Cómo ejecutar

```bash
# 1. Clonar el repositorio
git clone https://github.com/tuusuario/SoC_WP4.git
cd SoC_WP4

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate          # Linux/macOS
# .\venv\Scripts\activate         # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configuración
cp config/config_template.yaml config/config_local.yaml
# ← Edita config_local.yaml con tus rutas y parámetros

# 5. Ejecutar
python run_training.py
```
## Configuración clave (config/config_local.yaml)
```
preprocessing:
  feature_selection:
    alarm_features: true
    context_features: true
  contextual:
    enabled: true
    window: "2h"

training:
  feature_mode: "ensemble"      # "global" → modelo único | "ensemble" → dos modelos + ensemble
  ensemble:
    alpha:
      optimize: true
      start: 0.0
      stop: 1.0
      steps: 21
    threshold:
      optimize: true
      start: 0.20
      stop: 0.80
      steps: 61
    selection_criteria: "max_beneficio"   # o "min_fn"
```
## Resultados principales (diciembre 2025)
```
Modelo,                    Beneficio,    FN,    FP,    Recall
LightGBM (solo alarm),        0.897,      2,  1 388,    89.5%
MLP (solo alarm),             0.705,      7,    283,    63.2%
LightGBM (solo contexto),     0.866,      0,  7 723,    100%
Ensemble final (MLP + LGBM),  0.924,      0,  4 390,    100%
```
## Entorno reproducible (diciembre 2025)
```
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.6.1
lightgbm==4.6.0
tensorflow==2.19.0
tensorflow-hub==0.16.1
tensorflow-text==2.19.0
keras==3.9.2
joblib==1.4.2
PyYAML==6.0.2
```
Importante: Los encoders NLP requieren TensorFlow 2.19.0 + Keras 3.9.2. Versiones distintas pueden impedir la carga de los modelos preentrenados.
