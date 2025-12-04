# src/utils.py
import os
import logging
from typing import List

import numpy as np
from sklearn.metrics import confusion_matrix

def setup_logging(level: int = logging.INFO) -> None:
    """
    Configura el logging global del proyecto de forma consistente.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)-15s | %(name)-12s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    # Silenciar algunos loggers ruidosos de librerías externas
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    logging.getLogger("xgboost").setLevel(logging.WARNING)


def flatten_mixed_list(mixed_list: List) -> List[str]:
    """
    Aplana una lista que puede contener tanto strings como listas de strings.
    Útil para features NLP que vienen como [['col1', 'col2'], ['col3'], 'col4']
    """
    flattened = []
    for item in mixed_list:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened


def ensure_dir(path: str) -> None:
    """
    Crea un directorio si no existe (wrapper simple y claro).
    """
    os.makedirs(path, exist_ok=True)
    

logger = logging.getLogger(__name__)
def print_results(tn, fp, fn, tp, beneficio_mean, beneficio_std=None):
    
    recall = tp/(tp+fn)
    
    logger.info(" MATRIZ DE CONFUSIÓN (test set):")
    logger.info("             ┌────────---───────────---------─-─┐")
    logger.info(f"           0 │ TN = {tn:>7,}    │   FP = {fp:>7,} │ ")
    logger.info(f" Verdadero   ├──────────---────────-------──---─┤")
    logger.info(f"           1 │ FN = {fn:>7,}    │   TP = {tp:>7,} │ ")
    logger.info("             └──────────────---─────------─----─┘")
    logger.info("                    Negativo         Positivo ← Predicho")
    logger.info("")
    if beneficio_std is None:
        logger.info(f" Beneficio = {beneficio_mean:.5f} │ "
                    f"FN = {fn:<4} │ FP = {fp:<7} │ Recall = {recall:.1%}")
    else:
        logger.info(f" Beneficio = {beneficio_mean:.5f} ± {beneficio_std:.5f} │ "
                    f"FN = {fn:<4} │ FP = {fp:<7} │ Recall = {recall:.1%}")

def _beneficio_metric(y_true: np.ndarray, y_pred: np.ndarray, costeN: int, costeP: int) -> float:
    """
    Métrica de negocio: beneficio normalizado según costes de falso positivo y falso negativo.
    Fórmula:
        beneficio = [costeN × (1 - pFA) + costeP × (1 - pMiss)] / (costeN + costeP)
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = (cm if cm.size == 4 else (cm[0], 0, 0, cm[1]))
    pFA = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    pM = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return (costeN * (1 - pFA) + costeP * (1 - pM)) / (costeN + costeP)
