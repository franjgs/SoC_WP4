# SOCTRA WP4 - Clasificacion de alarmas SOC

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-green)](https://lightgbm.readthedocs.io/)
![Estado](https://img.shields.io/badge/status-in%20development-yellow)

Repositorio del WP4 del proyecto SOCTRA para clasificacion automatica de
alarmas SOC con costes asimetricos.

El codigo trabaja con dos problemas de clasificacion:

- **escalada**: decidir si una alarma debe escalarse a L2.
- **reportado**: decidir si una alarma debe reportarse.

Las ejecuciones pueden usar distintos grupos de variables:

- **A**: features propias de la alarma.
- **C**: features de contexto.
- **A+C**: combinacion de alarma y contexto.

El repositorio incluye configuraciones para modelos clasicos y modelos
cost-sensitive: RF, LGBM, SVM/LogReg, Bayesian MLP y variantes
AMLP/LSEnsemble cuando estan definidas en el YAML correspondiente.

## Como ejecutar

Instalacion basica:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Entradas canonicas:

```bash
python run_training_escalada.py --config config/config_escalada_A_orig_AMLP.yaml
python run_training_reportado.py --config config/<yaml_reportado>.yaml
```

Se recomienda usar siempre `--config` para evitar seleccionar
accidentalmente otro YAML.

`run_training_escalada.py` y `run_training_reportado.py` son los puntos de
entrada actuales. `run_training.py` queda como legacy si existe en ramas o
copias antiguas, y `run_escalada.py` debe considerarse obsoleto o wrapper de
compatibilidad, no una entrada recomendada.

Para detalles de seleccion de YAML, ejecucion paralela y recursos, ver
[docs/training_execution.md](docs/training_execution.md).

## Recursos CPU/GPU

La politica de recursos se controla desde el YAML:

- `training.resources`: dispositivo, threads y valores por defecto de `n_jobs`.
- `training.execution`: modo secuencial o paralelizacion por configuraciones o
  simulaciones.

Ver [docs/training_execution.md](docs/training_execution.md) para perfiles de
CPU/GPU y recomendaciones por modelo.

## Estructura principal

```text
run_training_escalada.py       # entrada canonica para escalada
run_training_reportado.py      # entrada canonica para reportado
config/                        # YAML de ejecucion
docs/
  training_execution.md        # documento canonico de ejecucion y recursos
  resource_execution.md        # referencia secundaria
src/
  data_loading.py
  preprocessing.py
  contextual_features.py
  splitting.py
  encoding.py
  training.py
  training_entrypoint.py
  resources.py
  ensembles.py
  utils.py
libraries/
  labelswitching.py
  mlpbayesian2.py
  uc3mcod2.py
  uc3mprep2.py
  uc3mstats_final.py
```

## Resultados

El README no mantiene una tabla de "mejor resultado" para evitar fijar como
referencia resultados historicos. Las referencias experimentales deben
consultarse en los YAML, informes o artefactos de ejecucion correspondientes.
