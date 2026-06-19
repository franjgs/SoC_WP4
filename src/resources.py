"""
Resource and execution configuration helpers.

This module is intentionally lightweight at import time so entry-point scripts
can apply thread environment variables before importing NumPy, sklearn or torch.
"""
import logging
import os
import platform


logger = logging.getLogger(__name__)


THREAD_ENV_VARS = {
    "omp_num_threads": "OMP_NUM_THREADS",
    "mkl_num_threads": "MKL_NUM_THREADS",
    "openblas_num_threads": "OPENBLAS_NUM_THREADS",
    "numexpr_num_threads": "NUMEXPR_NUM_THREADS",
}


def apply_early_environment_thread_limits(cfg):
    """
    Apply explicit YAML thread limits before hardware detection imports torch.

    This deliberately skips 'auto' values because resolving them requires
    runtime hardware detection. Legacy configs without training.resources keep
    the historical cap of 4.
    """
    training_cfg = cfg.get("training", {})
    resources = dict(training_cfg.get("resources", {}) or {})

    if not _as_bool(resources.get("set_environment_threads", True), True):
        return

    for key, env_name in THREAD_ENV_VARS.items():
        value = resources.get(key, 4 if "resources" not in training_cfg else None)
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() == "auto":
            continue
        os.environ[env_name] = str(int(value))

    omp_value = resources.get("omp_num_threads", 4 if "resources" not in training_cfg else None)
    if omp_value is not None and not (isinstance(omp_value, str) and omp_value.strip().lower() == "auto"):
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(int(omp_value))


def _detect_cpu_counts():
    """
    Detect logical and physical CPU counts with optional psutil support.
    """
    logical = os.cpu_count() or 1
    physical = None

    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        logical_psutil = psutil.cpu_count(logical=True)
        if logical_psutil:
            logical = logical_psutil
    except Exception:
        physical = None

    if physical is None:
        physical = max(1, logical // 2)

    return logical, physical


def detect_hardware():
    """
    Return basic CPU and CUDA hardware information.

    Torch is imported lazily so environment thread limits can be applied first
    by the entry-point script.
    """
    logical, physical = _detect_cpu_counts()

    cuda_available = False
    cuda_device_count = 0
    cuda_device_names = []
    cuda_memory_total = []

    if platform.system() == "Darwin":
        return {
            "cpu_count_logical": int(logical),
            "cpu_count_physical": int(physical) if physical is not None else None,
            "cuda_available": False,
            "cuda_device_count": 0,
            "cuda_device_names": [],
            "cuda_memory_total": [],
        }

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_count = int(torch.cuda.device_count())
            for idx in range(cuda_device_count):
                cuda_device_names.append(torch.cuda.get_device_name(idx))
                props = torch.cuda.get_device_properties(idx)
                cuda_memory_total.append(int(props.total_memory))
    except Exception:
        cuda_available = False

    return {
        "cpu_count_logical": int(logical),
        "cpu_count_physical": int(physical) if physical is not None else None,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_device_names": cuda_device_names,
        "cuda_memory_total": cuda_memory_total,
    }


def _as_bool(value, default=False):
    """
    Convert YAML-like values to bool while preserving a default for None.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _normalize_jobs(value, default, hardware=None, parallel_jobs=1):
    """
    Resolve a job/thread value supporting the YAML token 'auto'.
    """
    if value is None:
        return default

    if isinstance(value, str) and value.strip().lower() == "auto":
        hw = hardware or detect_hardware()
        physical = hw.get("cpu_count_physical") or hw.get("cpu_count_logical") or 1
        divisor = max(1, int(parallel_jobs or 1))
        return max(1, int(physical // divisor))

    return int(value)


def _normalize_device(device, hardware=None, allow_mps=False):
    """
    Resolve a device string without forcing model code to import torch.
    """
    requested = "auto" if device is None else str(device).strip().lower()
    hw = hardware or detect_hardware()

    if requested == "auto":
        return "cuda" if hw.get("cuda_available", False) else "cpu"

    if requested == "cuda" and not hw.get("cuda_available", False):
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        return "cpu"

    if requested.startswith("cuda:") and not hw.get("cuda_available", False):
        logger.warning("%s requested but CUDA is not available. Falling back to CPU.", requested)
        return "cpu"

    if requested == "mps" and not allow_mps:
        logger.warning("MPS requested but resources.allow_mps=false. Falling back to CPU.")
        return "cpu"

    return requested


def resolve_resource_config(cfg):
    """
    Read training.resources and training.execution and return normalized config.

    Backward compatibility:
    - training.parallelize_configs and training.parallel_jobs are still honored.
    - When the new sections are absent, thread defaults preserve the previous
      entry-point behavior of capping numeric-library threads at 4.
    """
    training_cfg = cfg.get("training", {})
    resources_in = dict(training_cfg.get("resources", {}) or {})
    execution_in = dict(training_cfg.get("execution", {}) or {})
    has_new_resources = "resources" in training_cfg
    has_new_execution = "execution" in training_cfg

    hardware = detect_hardware()

    legacy_parallelize_configs = _as_bool(training_cfg.get("parallelize_configs", False))
    legacy_parallel_jobs = int(training_cfg.get("parallel_jobs", 1))

    if has_new_execution:
        mode = execution_in.get("mode", None)
        if mode is None:
            mode = "configs" if _as_bool(execution_in.get("parallelize_configs", legacy_parallelize_configs)) else "sequential"
        parallelize_configs = _as_bool(execution_in.get("parallelize_configs", mode == "configs"))
        parallelize_simus = _as_bool(execution_in.get("parallelize_simus", mode == "simus"))
        config_jobs = execution_in.get("config_jobs", training_cfg.get("parallel_jobs", 1))
        sim_jobs = execution_in.get("sim_jobs", 1)
    else:
        mode = "configs" if legacy_parallelize_configs else "sequential"
        parallelize_configs = legacy_parallelize_configs
        parallelize_simus = False
        config_jobs = legacy_parallel_jobs if legacy_parallelize_configs else 1
        sim_jobs = 1

    mode = str(mode).strip().lower()
    if mode not in {"sequential", "configs", "simus"}:
        raise ValueError("training.execution.mode must be one of: sequential, configs, simus.")

    config_jobs = _normalize_jobs(config_jobs, 1, hardware=hardware)
    sim_jobs = _normalize_jobs(sim_jobs, 1, hardware=hardware)

    if mode == "configs":
        parallelize_configs = True
        parallelize_simus = False if not _as_bool(execution_in.get("parallelize_simus", False)) else True
    elif mode == "simus":
        parallelize_configs = False if not _as_bool(execution_in.get("parallelize_configs", False)) else True
        parallelize_simus = True
    else:
        parallelize_configs = False
        parallelize_simus = False

    if parallelize_configs and parallelize_simus:
        raise ValueError(
            "Nested parallelism is not enabled: choose either execution.mode='configs' "
            "or execution.mode='simus', but not both."
        )

    active_parallel_jobs = config_jobs if parallelize_configs else sim_jobs if parallelize_simus else 1

    if has_new_resources:
        default_thread = "auto"
    else:
        default_thread = 4

    resources = {
        "allow_mps": _as_bool(resources_in.get("allow_mps", False), False),
        "device": _normalize_device(
            resources_in.get("device", "auto"),
            hardware=hardware,
            allow_mps=_as_bool(resources_in.get("allow_mps", False), False)
        ),
        "requested_device": resources_in.get("device", "auto"),
        "torch_num_threads": _normalize_jobs(
            resources_in.get("torch_num_threads", default_thread),
            4,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ),
        "omp_num_threads": _normalize_jobs(
            resources_in.get("omp_num_threads", default_thread),
            4,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ),
        "mkl_num_threads": _normalize_jobs(
            resources_in.get("mkl_num_threads", default_thread),
            4,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ),
        "openblas_num_threads": _normalize_jobs(
            resources_in.get("openblas_num_threads", default_thread),
            4,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ),
        "numexpr_num_threads": _normalize_jobs(
            resources_in.get("numexpr_num_threads", default_thread),
            4,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ),
        "sklearn_n_jobs": _normalize_jobs(
            resources_in.get("sklearn_n_jobs", "auto" if has_new_resources else None),
            None,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ) if resources_in.get("sklearn_n_jobs", None) is not None or has_new_resources else None,
        "tree_n_jobs": _normalize_jobs(
            resources_in.get("tree_n_jobs", "auto" if has_new_resources else None),
            None,
            hardware=hardware,
            parallel_jobs=active_parallel_jobs
        ) if resources_in.get("tree_n_jobs", None) is not None or has_new_resources else None,
        "set_environment_threads": _as_bool(resources_in.get("set_environment_threads", True), True),
    }

    execution = {
        "mode": mode,
        "parallelize_configs": bool(parallelize_configs),
        "config_jobs": int(config_jobs),
        "parallelize_simus": bool(parallelize_simus),
        "sim_jobs": int(sim_jobs),
        "backend": str(execution_in.get("backend", "processes")).strip().lower(),
        "force_final_refit_parallel": _as_bool(
            execution_in.get("force_final_refit_parallel", True),
            True
        ),
    }

    if execution["backend"] not in {"processes", "threads"}:
        raise ValueError("training.execution.backend must be either 'processes' or 'threads'.")

    return {
        "hardware": hardware,
        "resources": resources,
        "execution": execution,
    }


def apply_environment_thread_limits(resource_cfg):
    """
    Apply numeric-library thread limits through environment variables.
    """
    resources = resource_cfg.get("resources", resource_cfg)
    if not _as_bool(resources.get("set_environment_threads", True), True):
        return

    for key, env_name in THREAD_ENV_VARS.items():
        value = resources.get(key, None)
        if value is not None:
            os.environ[env_name] = str(int(value))

    # Apple's Accelerate uses this variable. Keep it aligned with OMP.
    if resources.get("omp_num_threads", None) is not None:
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(int(resources["omp_num_threads"]))


def configure_torch(resource_cfg):
    """
    Configure torch CPU threading after torch has been imported.
    """
    resources = resource_cfg.get("resources", resource_cfg)
    torch_threads = resources.get("torch_num_threads", None)
    if torch_threads is None:
        return

    try:
        import torch

        torch.set_num_threads(int(torch_threads))
        try:
            torch.set_num_interop_threads(max(1, min(4, int(torch_threads))))
        except RuntimeError:
            pass
    except Exception as exc:
        logger.debug("Torch thread configuration skipped: %s", exc)


def get_device(resource_cfg):
    """
    Return the normalized device string.
    """
    resources = resource_cfg.get("resources", resource_cfg)
    return resources.get("device", "cpu")


def log_resource_summary(resource_cfg, log=None):
    """
    Log normalized hardware, resource and execution settings.
    """
    log = log or logger
    hardware = resource_cfg["hardware"]
    resources = resource_cfg["resources"]
    execution = resource_cfg["execution"]

    gpu_names = hardware.get("cuda_device_names") or []
    log.info("Resource hardware | CPU logical cores=%s | CPU physical cores=%s", hardware.get("cpu_count_logical"), hardware.get("cpu_count_physical"))
    log.info("Resource hardware | CUDA available=%s | GPUs=%s", hardware.get("cuda_available"), gpu_names if gpu_names else "none")
    log.info("Resource execution | device=%s | mode=%s | config_jobs=%s | parallelize_simus=%s | sim_jobs=%s | backend=%s", resources.get("device"), execution.get("mode"), execution.get("config_jobs"), execution.get("parallelize_simus"), execution.get("sim_jobs"), execution.get("backend"))
    log.info("Resource threads | OMP=%s | MKL=%s | OpenBLAS=%s | NumExpr=%s | torch=%s", resources.get("omp_num_threads"), resources.get("mkl_num_threads"), resources.get("openblas_num_threads"), resources.get("numexpr_num_threads"), resources.get("torch_num_threads"))
