#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pipeline completo de entrenamiento UC3M – versión limpia y modular
Ejecutar con: python run_training.py
"""
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" # Extra para Mac (Birdy)
os.environ["NUMEXPR_NUM_THREADS"] = "1"
"""

import yaml
import logging
import sys
from pathlib import Path
import pandas as pd

# Añadimos src/ al path para poder importar nuestros módulos
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.utils import setup_logging
from src.training import run_full_pipeline

setup_logging(level=logging.INFO)

logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ------------------------------------------------------------------
# 1. Carga de configuración
# ------------------------------------------------------------------
config_dir = PROJECT_ROOT / "config"
config_candidates = list(config_dir.glob("config_*.yaml"))

# ==================================================================
# SELECCIÓN DE CONFIGURACIÓN
# ==================================================================
# Variable para elegir la configuración deseada
# Opciones posibles:
#   None          → usa la configuración más reciente (comportamiento automático)
#   "escalada"    → selecciona el archivo que contenga "escalada" en el nombre
#   "reportado"   → selecciona el archivo que contenga "reportado" en el nombre

LABEL_SELECCIONADA = "reportado" # "escalada"  # "escalada",  o None

if LABEL_SELECCIONADA:
    # Buscar configuraciones que contengan la etiqueta (insensible a mayúsculas)
    possible_configs = [p for p in config_candidates if LABEL_SELECCIONADA.lower() in p.stem.lower()]
    if not possible_configs:
        logger.error(f"No se encontró ninguna configuración con la etiqueta '{LABEL_SELECCIONADA}'")
        sys.exit(1)
    # Si hay varias, usar la más reciente
    config_path = sorted(possible_configs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    logger.info(f"Configuración seleccionada por etiqueta '{LABEL_SELECCIONADA}': {config_path.name}")
else:
    # Comportamiento original: usar la más reciente de todas
    config_path = sorted(config_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    logger.info(f"Usando configuración más reciente: {config_path.name}")

with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# Rutas derivadas
cfg["paths"] = cfg.get("paths", {})
cfg["paths"]["model_root"] = str(PROJECT_ROOT / "models" / "uc3m_model")
cfg["paths"]["subversion"] = cfg["session"]["date"]

# ------------------------------------------------------------------
# Información clara sobre el uso de estadísticas contextuales
# ------------------------------------------------------------------
contextual_cfg = cfg["preprocessing"]["contextual"]
if contextual_cfg.get("enabled", False):
    window_str = contextual_cfg.get("window", "2h")
    # Convertimos a un formato más legible para el log
    total_seconds = pd.Timedelta(window_str).total_seconds()
    if total_seconds >= 86400:
        window_legible = f"{int(total_seconds // 86400)} día(s)"
    elif total_seconds >= 3600:
        window_legible = f"{int(total_seconds // 3600)} hora(s)"
    else:
        window_legible = f"{int(total_seconds // 60)} minuto(s)"
    
    logger.info("Estadísticas contextuales: ACTIVADAS")
    logger.info(f"   → Ventana temporal utilizada: {window_str} ({window_legible})")
    if contextual_cfg.get("tramitador_stats", {}).get("enabled", False):
        logger.info("   → Se incluyen estadísticas por tramitador")
    if contextual_cfg.get("proyecto_stats", {}).get("enabled", False):
        logger.info("   → Se incluyen estadísticas por proyecto")
    if contextual_cfg.get("soc_stats", {}).get("enabled", False):
        logger.info("   → Se incluyen estadísticas globales del SOC")
else:
    logger.info("Estadísticas contextuales: DESACTIVADAS")

logger.info("="*70)
logger.info("INICIO DEL PIPELINE DE ENTRENAMIENTO")
logger.info(f"Fecha/hora de sesión : {cfg['session']['date']}")
logger.info(f"Etiquetas objetivo   : {', '.join(cfg['data']['labels'])}")
logger.info(f"Modelos activos      : {[m['name'] for m in cfg['training']['models'] if m.get('enabled', False)]}")
logger.info("="*70)

# ------------------------------------------------------------------
# 2. Ejecución del pipeline completo
# ------------------------------------------------------------------
try:
    run_full_pipeline(cfg)
    logger.info("Pipeline completado con éxito")
except Exception as e:
    logger.exception(f"Error crítico durante la ejecución: {e}")
    sys.exit(1)

