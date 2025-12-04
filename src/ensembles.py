# src/ensembles.py
import numpy as np
from typing import Tuple, Dict, Optional
from sklearn.metrics import confusion_matrix
from src.utils import _beneficio_metric


class AlarmContextEnsemble:
    def __init__(self, model_alarm, model_context, weight_alarm: float = 0.75, threshold: float = 0.42):
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.weight_alarm = weight_alarm
        self.weight_context = 1.0 - weight_alarm
        self.threshold = threshold

    def predict_proba(self, X_full: np.ndarray, alarm_cols: slice, context_cols: slice) -> np.ndarray:
        """
        X_full: todas las columnas (alarm + context)
        alarm_cols: slice o índices de las columnas que vio model_alarm
        context_cols: slice o índices de las columnas que vio model_context
        """
        proba_alarm = self.model_alarm.predict_proba(X_full[:, alarm_cols])[:, 1]
        proba_context = self.model_context.predict_proba(X_full[:, context_cols])[:, 1]
        proba = self.weight_alarm * proba_alarm + self.weight_context * proba_context
        return np.column_stack([1 - proba, proba])

    def predict(self, X_full: np.ndarray, alarm_cols: slice, context_cols: slice, threshold: Optional[float] = None) -> np.ndarray:
        thresh = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X_full, alarm_cols, context_cols)[:, 1] >= thresh).astype(int)


class AlarmContextOptimizer:
    def __init__(self, model_alarm, model_context):
        self.model_alarm = model_alarm
        self.model_context = model_context

    def optimize(
        self,
        X_test_full: np.ndarray,
        y_test: np.ndarray,
        alarm_cols: slice,
        context_cols: slice,
        alphas: np.ndarray,
        thresholds: np.ndarray,
        criteria: str = "max_beneficio",
        costeN: int = 1,
        costeP: int = 3
    ) -> Tuple[AlarmContextEnsemble, float, Dict]:
        best_ensemble = None
        best_beneficio = -np.inf
        best_alpha = None
        best_threshold = None
        best_fn = np.inf

        proba_alarm = self.model_alarm.predict_proba(X_test_full[:, alarm_cols])[:, 1]
        proba_context = self.model_context.predict_proba(X_test_full[:, context_cols])[:, 1]

        for alpha in alphas:
            for thresh in thresholds:
                proba_ens = alpha * proba_alarm + (1 - alpha) * proba_context
                y_pred = (proba_ens >= thresh).astype(int)
                beneficio = _beneficio_metric(y_test, y_pred, costeN, costeP)
                fn = confusion_matrix(y_test, y_pred).ravel()[2]

                update = False
                if criteria == "min_fn":
                    if fn < best_fn or (fn == best_fn and beneficio > best_beneficio):
                        update = True
                else:
                    if beneficio > best_beneficio:
                        update = True

                if update:
                    best_beneficio = beneficio
                    best_alpha = alpha
                    best_threshold = thresh
                    best_fn = fn

        best_ensemble = AlarmContextEnsemble(
            self.model_alarm, self.model_context,
            weight_alarm=best_alpha, threshold=best_threshold
        )

        metadata = {
            "alpha": round(best_alpha, 3),
            "threshold": round(best_threshold, 3),
            "beneficio": round(best_beneficio, 5),
            "FN": int(best_fn)
        }

        return best_ensemble, best_beneficio, metadata