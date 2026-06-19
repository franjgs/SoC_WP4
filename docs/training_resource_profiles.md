# Training Resource Profiles

`training.resources` controls hardware and numeric-library limits for a run:
device selection, MPS policy, PyTorch threads, OpenMP/BLAS/NumExpr threads and
default `n_jobs` values for compatible sklearn/tree models.

`training.execution` controls where parallelism is applied: sequential runs,
parallel full configurations, or parallel `n_simus` repetitions. Do not combine
configuration-level and simulation-level parallelism in the same profile.

The canonical default in `config_resource_ready/` is CPU + sequential execution.
This keeps the normalized YAMLs close to historical behavior, portable across
machines and reproducible by default. GPU and multiprocessing variants should
live in local copies, not in the canonical resource-ready configs.

## historical_cpu_sequential

Use this as the baseline profile.

```yaml
training:
  resources:
    device: cpu
  execution:
    mode: sequential
    config_jobs: 1
    sim_jobs: 1
```

## cpu_config_parallel

Use this for CPU sweeps over independent model configurations.

```yaml
training:
  resources:
    device: cpu
    sklearn_n_jobs: 1
    tree_n_jobs: 1
  execution:
    mode: configs
    parallelize_configs: true
    config_jobs: N
    parallelize_simus: false
    sim_jobs: 1
```

Keep `config_jobs * model_n_jobs` within the available physical cores.

## gpu_amlp_sequential

Use this for AMLP/DAMLP and LSEnsemble variants with AMLP-like base learners.

```yaml
training:
  resources:
    device: auto   # or cuda / cuda:0
    allow_mps: false
    torch_num_threads: 1
    omp_num_threads: 1
    mkl_num_threads: 1
    openblas_num_threads: 1
  execution:
    mode: sequential
    config_jobs: 1
    parallelize_simus: false
    sim_jobs: 1
```

This avoids launching multiple heavy workers against the same GPU.

## cpu_simus_parallel

Use this only when repeated simulations are independent and CPU resources are
available.

```yaml
training:
  execution:
    mode: simus
    parallelize_configs: false
    config_jobs: 1
    parallelize_simus: true
    sim_jobs: N
```

Do not combine this with `mode: configs` or `parallelize_configs: true`.

## Local Overrides

`local_configs/` can contain machine-specific GPU or multiprocessing variants.
Those files should not be versioned, because they encode local hardware choices
rather than canonical experiment definitions.
