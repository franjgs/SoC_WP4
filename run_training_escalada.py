#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical SOCTRA training entry point for the escalada problem.

Example:
    python run_training_escalada.py --config config/config_escalada_A_orig_AMLP.yaml
"""
from pathlib import Path

from src.training_entrypoint import run_training_entrypoint


PROJECT_ROOT = Path(__file__).parent.resolve()

run_training_entrypoint("escalada", PROJECT_ROOT)
