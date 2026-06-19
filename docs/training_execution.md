# SOCTRA Training Execution

Este es el documento canonico para ejecutar entrenamientos SOCTRA y configurar
recursos CPU/GPU.

## 1. Entradas canónicas

Escalada:

```bash
python run_training_escalada.py --config config/config_escalada_A_orig_AMLP.yaml
```

Reportado:

```bash
python run_training_reportado.py --config config/<yaml_reportado>.yaml
```

`run_training_escalada.py` y `run_training_reportado.py` son los scripts
canonicos. `run_escalada.py`, si aparece en una copia o rama antigua, debe
tratarse como wrapper obsoleto o de compatibilidad. `run_training.py` queda como
entrada legacy de documentacion antigua, no como comando recomendado.

## 2. Selección de configuración

`--config` es el modo recomendado porque hace explícito qué YAML controla la
ejecución.

Si no se pasa `--config`, los scripts mantienen el modo legacy:

- `run_training_escalada.py` busca `config/config_*.yaml` cuyo nombre contenga
  `escalada` y usa el más reciente por fecha de modificación.
- `run_training_reportado.py` busca `config/config_*.yaml` cuyo nombre contenga
  `reportado` y usa el más reciente por fecha de modificación.

El modo automático puede ser peligroso si hay muchos YAML similares, porque una
edición accidental puede cambiar cuál se considera el más reciente.

Las rutas relativas pasadas con `--config` se resuelven respecto al directorio
raíz del proyecto.

## 3. Configuración de recursos

La sección `training.resources` controla dispositivo, threads y valores por
defecto de `n_jobs`:

- `training.resources.device`: `auto` usa CUDA si está disponible; si no, CPU.
  `cpu` fuerza CPU. `cuda` o `cuda:N` solicitan GPU CUDA.
- `training.resources.allow_mps`: permite MPS en Apple Silicon cuando el código
  de modelo lo soporte. Con `false`, `auto` no selecciona MPS.
- `training.resources.torch_num_threads`: threads CPU internos de PyTorch.
- `training.resources.omp_num_threads`: límite para OpenMP.
- `training.resources.mkl_num_threads`: límite para MKL.
- `training.resources.openblas_num_threads`: límite para OpenBLAS.
- `training.resources.numexpr_num_threads`: límite para NumExpr.
- `training.resources.sklearn_n_jobs`: valor por defecto para modelos sklearn
  que acepten `n_jobs`, si el modelo no lo define explícitamente.
- `training.resources.tree_n_jobs`: valor por defecto para RF/LGBM/XGB que
  acepten `n_jobs`, si el modelo no lo define explícitamente.
- `training.resources.set_environment_threads`: si es `true`, exporta las
  variables de entorno de threads antes de imports pesados.

Los entrypoints aplican los límites de entorno antes de importar `pandas`,
`src.training`, sklearn, torch o tensorflow. Para leer el YAML y aplicar esa
política sí se importan módulos ligeros de Python, `yaml` y `src.resources`.

## 4. Política de ejecución

La sección `training.execution` controla la paralelización:

- `training.execution.mode`: `sequential`, `configs` o `simus`.
- `config_jobs`: número de workers para configuraciones completas en
  `mode: configs`.
- `sim_jobs`: número de workers para repeticiones `n_simus` en `mode: simus`.
- `backend`: backend de joblib, normalmente `processes` o `threads`.
- `force_final_refit_parallel`: en búsquedas paralelas, permite forzar el
  reentrenamiento final para no transportar modelos grandes entre procesos.

`sequential` evalúa configuraciones y simulaciones una a una. `configs`
paraleliza configuraciones completas. `simus` mantiene las configuraciones
secuenciales y paraleliza las repeticiones dentro de cada configuración.

## 5. Recomendaciones por entorno

Medusa00 / servidor CUDA:

```yaml
training:
  resources:
    device: auto
    allow_mps: false
  execution:
    mode: sequential
    config_jobs: 1
    parallelize_simus: false
    sim_jobs: 1
```

Mac Studio / desarrollo CPU:

```yaml
training:
  resources:
    device: cpu
    allow_mps: false
  execution:
    mode: configs
    config_jobs: 4
    parallelize_simus: false
    sim_jobs: 1
```

Mac Studio / MPS experimental:

```yaml
training:
  resources:
    device: auto
    allow_mps: true
  execution:
    mode: sequential
    config_jobs: 1
    parallelize_simus: false
    sim_jobs: 1
```

## 6. Recomendaciones por modelo

AMLP/DAMLP con CUDA:

- No paralelizar configuraciones.
- No paralelizar simulaciones al principio.
- Usar `execution.mode: sequential`.
- Vigilar con `nvidia-smi`.
- No subir `num_experts` agresivamente sin probar memoria.

RF/LGBM/XGB CPU:

- Usar `execution.mode: configs`.
- Ajustar `config_jobs` y `n_jobs` internos.
- Regla práctica: `config_jobs * n_jobs_modelo <= cores físicos`.

LSEnsemble + CalibratedBooster CPU:

- Usar `execution.mode: configs`.
- Mantener `n_jobs` internos moderados.

## 7. Comprobaciones

GPU:

```bash
watch -n 1 nvidia-smi
```

CPU:

```bash
htop
```

Configuración:

```bash
python run_training_escalada.py --config config/config_escalada_A_orig_AMLP.yaml
```

## 8. Notas metodológicas

- `sequential`, `configs` y `simus` no deben cambiar la métrica ni la selección
  de hiperparámetros.
- `configs` paraleliza configuraciones completas.
- `simus` paraleliza repeticiones dentro de una configuración.
- No se permite paralelismo anidado.
- `final_refit` puede cambiar el modelo final si hay aleatoriedad, aunque no
  cambia la selección de hiperparámetros.
