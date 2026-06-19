"""
Lightweight helpers for SOCTRA training entry points.

This module deliberately avoids importing NumPy, pandas, sklearn, torch or
tensorflow at import time so resource limits can be applied first.
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

import yaml

from src.resources import (
    apply_early_environment_thread_limits,
    apply_environment_thread_limits,
    configure_torch,
    log_resource_summary,
    resolve_resource_config,
)


logger = logging.getLogger(__name__)


def setup_entrypoint_logging(level=logging.INFO):
    """
    Configure console logging without importing heavy project utilities.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if root_logger.handlers:
        root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-12s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    for noisy_logger in ["matplotlib", "lightgbm", "xgboost", "joblib", "sklearn"]:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    logger.info("Configuración de logging completada (formato con timestamp activado)")


def parse_training_args(problem):
    """
    Parse common training command-line arguments.
    """
    parser = argparse.ArgumentParser(description=f"Run SOCTRA {problem} training.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file. If omitted, legacy automatic selection is used.",
    )
    return parser.parse_args()


def resolve_training_config_path(project_root, problem, config_arg=None):
    """
    Resolve the YAML configuration path for a training problem.
    """
    config_dir = project_root / "config"

    if config_arg is not None:
        config_path = Path(config_arg)
        if not config_path.is_absolute():
            config_path = project_root / config_path
        config_path = config_path.resolve()
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
        return config_path

    config_candidates = list(config_dir.glob("config_*.yaml"))
    possible_configs = [
        path for path in config_candidates
        if problem.lower() in path.stem.lower()
    ]

    if not possible_configs:
        raise FileNotFoundError(
            f"No configuration file matching '{problem}' was found in {config_dir}"
        )

    return sorted(possible_configs, key=lambda path: path.stat().st_mtime, reverse=True)[0]


def load_training_config(config_path):
    """
    Load a YAML training configuration.
    """
    with open(config_path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj)


def log_contextual_configuration(cfg):
    """
    Log contextual feature settings after pandas can be imported safely.
    """
    import pandas as pd

    contextual_cfg = cfg["preprocessing"]["contextual"]
    if contextual_cfg.get("enabled", False):
        window_str = contextual_cfg.get("window", "2h")
        total_seconds = pd.Timedelta(window_str).total_seconds()
        if total_seconds >= 86400:
            window_legible = f"{int(total_seconds // 86400)} día(s)"
        elif total_seconds >= 3600:
            window_legible = f"{int(total_seconds // 3600)} hora(s)"
        else:
            window_legible = f"{int(total_seconds // 60)} minuto(s)"

        logger.info("Estadísticas contextuales: ACTIVADAS")
        logger.info("   → Ventana temporal utilizada: %s (%s)", window_str, window_legible)
        if contextual_cfg.get("tramitador_stats", {}).get("enabled", False):
            logger.info("   → Se incluyen estadísticas por tramitador")
        if contextual_cfg.get("proyecto_stats", {}).get("enabled", False):
            logger.info("   → Se incluyen estadísticas por proyecto")
        if contextual_cfg.get("soc_stats", {}).get("enabled", False):
            logger.info("   → Se incluyen estadísticas globales del SOC")
    else:
        logger.info("Estadísticas contextuales: DESACTIVADAS")


def run_training_entrypoint(problem, project_root):
    """
    Execute a SOCTRA training entry point for a specific problem.
    """
    args = parse_training_args(problem)

    setup_entrypoint_logging(level=logging.INFO)
    warnings.filterwarnings("ignore", message="X does not have valid feature names")

    try:
        config_path = resolve_training_config_path(project_root, problem, args.config)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    if args.config is None:
        logger.info("Configuración seleccionada por modo legacy '%s': %s", problem, config_path)
    else:
        logger.info("Configuración usada: %s", config_path)
    logger.info("Problema: %s", problem)

    cfg = load_training_config(config_path)

    apply_early_environment_thread_limits(cfg)
    resource_cfg = resolve_resource_config(cfg)
    apply_environment_thread_limits(resource_cfg)

    # Heavy project imports start here, after environment thread limits are set.
    from src.training import run_full_pipeline

    configure_torch(resource_cfg)
    cfg["runtime_resources"] = resource_cfg

    cfg["paths"] = cfg.get("paths", {})
    cfg["paths"]["model_root"] = str(project_root / "models" / "uc3m_model")
    cfg["paths"]["subversion"] = cfg["session"]["date"]

    log_contextual_configuration(cfg)

    logger.info("=" * 70)
    logger.info("INICIO DEL PIPELINE DE ENTRENAMIENTO")
    logger.info("Fecha/hora de sesión : %s", cfg["session"]["date"])
    logger.info("Etiquetas objetivo   : %s", ", ".join(cfg["data"]["labels"]))
    logger.info(
        "Modelos activos      : %s",
        [model["name"] for model in cfg["training"]["models"] if model.get("enabled", False)],
    )
    logger.info("=" * 70)
    log_resource_summary(resource_cfg, logger)

    try:
        run_full_pipeline(cfg)
        logger.info("Pipeline completado con éxito")
    except Exception as exc:
        logger.exception("Error crítico durante la ejecución: %s", exc)
        sys.exit(1)
