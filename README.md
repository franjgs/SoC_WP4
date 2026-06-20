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

## Inventario de mejores configuraciones

El inventario revisable de configuraciones se genera desde los YAML canonicos:

```bash
python tests/extract_yaml_best_config_comments.py \
  --input-dir config \
  --output docs/best_configurations_inventory.csv
```

El CSV recoge, por combinacion de `problem`, `feature_set`, `label_mode`,
`cost_mode` y `model_family`, las prestaciones y configuraciones documentadas
para RF, LGBM, XGBoost, LR/LogReg y LSEnsemble.

Columnas principales:

- `source_yaml`, `model_block_name`, `problem`, `feature_set`, `label_mode`,
  `cost_mode`, `model_family`
- `BA`, `pD`, `pFA`, `BayesBenefit`
- `base_learner`, `lse_base_model`, `comment_block`

Para LSEnsemble hay columnas estructuradas para parametros propios del
ensemble, configuracion del base learner, modelo interno de CalibratedBooster
y configuracion AMLP/warm start cuando aplica.

## YAMLs Canonicos

El extractor de prestaciones procesa YAMLs canonicos con nombres de este tipo:

```text
config_{problem}_{feature_set}_{label_mode}.yaml
config_{problem}_{feature_set}_{label_mode}_coste.yaml
```

Valores esperados:

- `problem`: `escalada`, `reportado`
- `feature_set`: `A`, `C`, `A_C`
- `label_mode`: `orig`, `std`
- `_coste`: costes asimetricos

Ejemplos validos:

```text
config_escalada_A_orig.yaml
config_escalada_A_orig_coste.yaml
config_reportado_A_C_std.yaml
config_reportado_C_std_coste.yaml
```

`A_C` en nombre de fichero equivale a `A+C` en el CSV.

## YAMLs Excluidos

Los YAMLs tecnicos, legacy, plantillas o inferencia no deben entrar en el
inventario de prestaciones. Ejemplos:

```text
config_20251121-172455.yaml
config_escalada_A_orig_AMLP.yaml
config_escalada_A_C.yaml
config_escalada_C.yaml
config_escalada.yaml
config_reportado.yaml
config_template.yaml
inference_config_.yaml
inference_config_20251121-172455.yaml
inference_config_plantilla.yaml
```

`config_escalada_A_orig_AMLP.yaml` es un YAML tecnico/anomalo: se conserva por
su estructura completa de recursos, entrenamiento secuencial/paralelo/GPU y
configuracion canonica, pero no es una configuracion experimental comparable.
Por defecto queda excluido del CSV de prestaciones.

La opcion `--include-excluded` permite incluir estos YAMLs solo para auditoria
tecnica, no para el inventario de prestaciones.

## Resumen De Una Configuracion

El inventario puede consultarse en formato legible:

```bash
python tests/extract_yaml_best_config_comments.py \
  --input-dir config \
  --output docs/best_configurations_inventory.csv \
  --summary-query "escalada,A,orig,symmetric,LSEnsemble"
```

Formato de `--summary-query`:

```text
problem,feature_set,label_mode,cost_mode,model_family
```

Ejemplos:

```text
"escalada,A,orig,symmetric,LSEnsemble"
"reportado,A+C,std,symmetric,LSEnsemble"
"reportado,C,orig,asymmetric,LSEnsemble"
```

En costes simetricos la metrica principal de comparacion es `BA`. En costes
asimetricos, la metrica principal es `BayesBenefit` si esta disponible.

## Plantilla Canonica

La plantilla estructural para generar YAMLs ejecutables es:

```text
config/templates/config_training_canonical.yaml
```

Se crea a partir de la estructura tecnica completa de
`config/config_escalada_A_orig_AMLP.yaml`, pero no es un resultado
experimental. Es una base para generar YAMLs revisables.

Crear la plantilla si no existe:

```bash
python tests/generate_config_from_best_inventory.py \
  --create-template-only \
  --template-source config/config_escalada_A_orig_AMLP.yaml \
  --template config/templates/config_training_canonical.yaml
```

Por defecto no se sobrescribe si ya existe. Puede refrescarse con
`--refresh-template`.

## Generar YAMLs Desde El Inventario

El script de generacion es:

```text
tests/generate_config_from_best_inventory.py
```

Ejemplo:

```bash
python tests/generate_config_from_best_inventory.py \
  --inventory docs/best_configurations_inventory.csv \
  --template config/templates/config_training_canonical.yaml \
  --problem reportado \
  --feature-set A+C \
  --label-mode std \
  --cost-mode symmetric \
  --output-dir config/generated_from_inventory
```

Salida esperada:

```text
config/generated_from_inventory/config_reportado_A_C_std.yaml
```

Para costes asimetricos el nombre incluye `_coste`, por ejemplo:

```text
config/generated_from_inventory/config_reportado_A_C_std_coste.yaml
```

Las configuraciones generadas van a `config/generated_from_inventory/`. No se
mezclan con YAMLs manuales de `config/`, no se sobrescriben por defecto y deben
revisarse antes de usarse en entrenamiento. Usar `--overwrite` para regenerar.

## Validar YAMLs Generados

Validaciones recomendadas:

```bash
python -m py_compile \
  tests/extract_yaml_best_config_comments.py \
  tests/generate_config_from_best_inventory.py

python tests/extract_yaml_best_config_comments.py \
  --input-dir config/generated_from_inventory \
  --output docs/best_configurations_inventory_generated_check.csv \
  --summary-query "reportado,A+C,std,symmetric,LSEnsemble"
```

Validacion de lectura YAML:

```bash
python - <<'PY'
import yaml
from pathlib import Path

path = Path("config/generated_from_inventory/config_reportado_A_C_std.yaml")
with path.open("r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

print(data["data"]["labels"])
print(data["preprocessing"]["feature_selection"])
print(data["training"]["cost"])
print([m["name"] for m in data["training"]["models"]])
PY
```

## Reglas LSEnsemble

LSEnsemble tiene dos niveles:

- parametros propios del ensemble;
- configuracion del base learner.

Si `base_learner` es `CalibratedBooster`, puede contener un modelo interno:
`lgbm`, `xgb`, `rf` o `logreg`.

Si `base_learner` es `AMLP`, la configuracion activa debe leerse desde:

```text
params.base_learner_configs.AMLP
```

La misma regla aplica de forma generica a `DAMLP`, `LogReg`, `Parzen` y
`CalibratedBooster`: se usa `params.base_learner_configs[base_learner]`.

`class_cost` no es un hiperparametro optimizado de LSEnsemble. Representa los
costes del problema:

```text
symmetric -> [1.0, 1.0]
escalada asymmetric -> [1.0, 3.0]
reportado asymmetric -> [2.0, 1.0]
```

En YAML operativo el multiplicador se llama `Q_C`, aunque en tablas o resumenes
pueda aparecer como `QC`. `Q_C` es un multiplicador/correccion del coste
Bayesiano nominal, no necesariamente el coste efectivo final.

## Parametros Por Defecto

Los YAMLs generados no expanden todos los parametros posibles de cada estimador.
Solo se escriben:

- parametros optimizados documentados en el inventario;
- parametros tecnicos heredados de la plantilla canonica;
- configuraciones activas del base learner cuando proceda.

Los parametros no mostrados se heredan de la plantilla canonica o de los
defaults del estimador.

## Git Y Artefactos

Normalmente se versionan:

```text
tests/extract_yaml_best_config_comments.py
tests/generate_config_from_best_inventory.py
docs/best_configurations_inventory.csv
config/templates/config_training_canonical.yaml
config/generated_from_inventory/*.yaml revisados
```

CSV temporales de comprobacion como
`docs/best_configurations_inventory_generated_check.csv` pueden no versionarse
salvo que se quieran conservar como artefacto de validacion.
