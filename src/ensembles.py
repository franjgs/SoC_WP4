# src/ensembles.py

import numpy as np

from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from src.utils import _beneficio_metric


def _safe_prob(p, eps=1e-6):
    """
    Clip probabilities to avoid numerical issues in downstream transforms.

    Parameters
    ----------
    p : array-like
        Probability vector.
    eps : float, optional
        Small value used to avoid exact 0 or 1 probabilities.

    Returns
    -------
    np.ndarray
        Clipped probability vector.
    """
    p = np.asarray(p, dtype=np.float64)
    return np.clip(p, eps, 1.0 - eps)


def _logit(p, eps=1e-6):
    """
    Compute the logit transform in a numerically stable way.

    Parameters
    ----------
    p : array-like
        Probability vector.
    eps : float, optional
        Clipping epsilon.

    Returns
    -------
    np.ndarray
        Logit-transformed values.
    """
    p = _safe_prob(p, eps=eps)
    return np.log(p / (1.0 - p))


def _build_cost_sensitive_sample_weight(base_weight, y, costeN, costeP):
    """
    Build cost-sensitive per-sample weights.

    The final sample weight is:
        w_i = base_weight_i * class_cost_i

    where:
        class_cost_i = costeP if y_i == 1 else costeN

    Parameters
    ----------
    base_weight : array-like or None
        Base sample importance weights. If None or invalid, unit weights are used.
    y : array-like
        Binary labels in {0, 1}.
    costeN : float
        Cost multiplier for the negative class.
    costeP : float
        Cost multiplier for the positive class.

    Returns
    -------
    np.ndarray
        Final sample weights.
    """
    y_arr = np.asarray(y).astype(int).ravel()

    if base_weight is None:
        w_base = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_base = np.asarray(base_weight, dtype=np.float64).ravel()
        if w_base.shape[0] != y_arr.shape[0]:
            w_base = np.ones_like(y_arr, dtype=np.float64)

    w_base = w_base.copy()
    w_base[~np.isfinite(w_base)] = 1.0
    w_base[w_base <= 0] = 1.0

    class_cost = np.where(y_arr == 1, float(costeP), float(costeN))
    return w_base * class_cost


def _extract_positive_scores(model, x):
    """
    Extract positive-class scores from a fitted estimator.

    The function first tries predict_proba(). If unavailable, it falls back to
    decision_function() followed by a sigmoid mapping.

    Parameters
    ----------
    model : estimator
        Fitted sklearn-compatible model.
    x : np.ndarray
        Input matrix.

    Returns
    -------
    np.ndarray
        Positive-class scores in [0, 1].
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)

    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(x), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-raw))

    raise TypeError("The provided model does not expose predict_proba() or decision_function().")


def _fixed_fuse_scores(p_alarm, p_context, fusion_mode, alpha):
    """
    Fuse alarm and context probabilities using a fixed rule.

    Supported modes
    ---------------
    - linear
    - max
    - min
    - product
    - geometric
    - alarm_only_gate
    - context_only_gate

    Parameters
    ----------
    p_alarm : array-like
        Alarm branch probabilities.
    p_context : array-like
        Context branch probabilities.
    fusion_mode : str
        Fusion rule name.
    alpha : float
        Alarm weight or gate threshold depending on the selected mode.

    Returns
    -------
    np.ndarray
        Fused probability vector.
    """
    p_alarm = np.asarray(p_alarm, dtype=np.float64)
    p_context = np.asarray(p_context, dtype=np.float64)
    alpha = float(alpha)

    if fusion_mode == "linear":
        p = alpha * p_alarm + (1.0 - alpha) * p_context
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "max":
        p = np.maximum(alpha * p_alarm, (1.0 - alpha) * p_context)
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "min":
        p = np.minimum(alpha * p_alarm, (1.0 - alpha) * p_context)
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "product":
        p = p_alarm * p_context
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "geometric":
        p = np.sqrt(_safe_prob(p_alarm) * _safe_prob(p_context))
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "alarm_only_gate":
        gate = (p_alarm >= alpha).astype(np.float64)
        p = gate * p_alarm + (1.0 - gate) * p_context
        return np.clip(p, 0.0, 1.0)

    if fusion_mode == "context_only_gate":
        gate = (p_context >= alpha).astype(np.float64)
        p = gate * p_context + (1.0 - gate) * p_alarm
        return np.clip(p, 0.0, 1.0)

    raise ValueError(f"Unsupported fixed fusion mode: {fusion_mode}")


class AlarmContextEnsemble:
    """
    Fixed-rule alarm-context ensemble.

    This class supports several deterministic fusion rules between the alarm
    specialist and the context specialist. The final decision is obtained by
    thresholding the fused positive-class probability.
    """

    def __init__(self, model_alarm, model_context, weight_alarm=0.75, threshold=0.42, fusion_mode="linear"):
        """
        Initialize the fixed ensemble.

        Parameters
        ----------
        model_alarm : estimator
            Fitted specialist for alarm features.
        model_context : estimator
            Fitted specialist for context features.
        weight_alarm : float, optional
            Alarm weight alpha. Its meaning depends on the fusion mode.
        threshold : float, optional
            Final decision threshold.
        fusion_mode : str, optional
            Fixed fusion rule.
        """
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.weight_alarm = float(weight_alarm)
        self.weight_context = 1.0 - float(weight_alarm)
        self.threshold = float(threshold)
        self.fusion_mode = str(fusion_mode)

    def _get_branch_scores(self, X_full, alarm_cols, context_cols):
        """
        Compute branch probabilities from the full concatenated matrix.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.

        Returns
        -------
        tuple
            Alarm probabilities and context probabilities.
        """
        p_alarm = _extract_positive_scores(self.model_alarm, X_full[:, alarm_cols])
        p_context = _extract_positive_scores(self.model_context, X_full[:, context_cols])
        return p_alarm, p_context

    def predict_proba(self, X_full, alarm_cols, context_cols):
        """
        Predict class probabilities.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.

        Returns
        -------
        np.ndarray
            Probability matrix with columns [P(class=0), P(class=1)].
        """
        p_alarm, p_context = self._get_branch_scores(X_full, alarm_cols, context_cols)
        p = _fixed_fuse_scores(
            p_alarm=p_alarm,
            p_context=p_context,
            fusion_mode=self.fusion_mode,
            alpha=self.weight_alarm,
        )
        return np.column_stack([1.0 - p, p])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        """
        Predict binary labels.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.
        threshold : float or None, optional
            Override decision threshold.

        Returns
        -------
        np.ndarray
            Binary predictions.
        """
        thresh = float(threshold) if threshold is not None else self.threshold
        p = self.predict_proba(X_full, alarm_cols, context_cols)[:, 1]
        return (p >= thresh).astype(int)


class AlarmContextMetaEnsemble:
    """
    Meta ensemble combining:
    - a fixed linear base fusion p_lin
    - a learned meta-model p_meta

    The final probability is:
        p_final = (1 - lambda_mix) * p_lin + lambda_mix * p_meta
    """

    def __init__(self, model_alarm, model_context, meta_model, alpha, lambda_mix, threshold, eps=1e-6):
        """
        Initialize the meta ensemble.

        Parameters
        ----------
        model_alarm : estimator
            Fitted alarm specialist.
        model_context : estimator
            Fitted context specialist.
        meta_model : estimator
            Fitted meta-model operating on robust score-derived features.
        alpha : float
            Alarm weight used to define p_lin.
        lambda_mix : float
            Mixing coefficient between p_lin and p_meta.
        threshold : float
            Final decision threshold.
        eps : float, optional
            Numerical epsilon.
        """
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.meta_model = meta_model
        self.alpha = float(alpha)
        self.lambda_mix = float(lambda_mix)
        self.threshold = float(threshold)
        self.eps = float(eps)

    def _meta_features_from_probs(self, p_alarm, p_context):
        """
        Build robust meta-features from branch probabilities.

        Parameters
        ----------
        p_alarm : array-like
            Alarm probabilities.
        p_context : array-like
            Context probabilities.

        Returns
        -------
        tuple
            Meta-feature matrix and linear fusion probability.
        """
        p_alarm = _safe_prob(p_alarm, eps=self.eps)
        p_context = _safe_prob(p_context, eps=self.eps)

        p_lin = self.alpha * p_alarm + (1.0 - self.alpha) * p_context
        p_lin = _safe_prob(p_lin, eps=self.eps)

        Z = np.column_stack([
            _logit(p_alarm, eps=self.eps),
            _logit(p_context, eps=self.eps),
            _logit(p_lin, eps=self.eps),
        ])
        return Z, p_lin

    def predict_proba(self, X_full, alarm_cols, context_cols):
        """
        Predict class probabilities.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.

        Returns
        -------
        np.ndarray
            Probability matrix with columns [P(class=0), P(class=1)].
        """
        p_alarm = _extract_positive_scores(self.model_alarm, X_full[:, alarm_cols])
        p_context = _extract_positive_scores(self.model_context, X_full[:, context_cols])

        Z, p_lin = self._meta_features_from_probs(p_alarm, p_context)
        p_meta = np.asarray(self.meta_model.predict_proba(Z)[:, 1], dtype=np.float64)

        p_final = (1.0 - self.lambda_mix) * p_lin + self.lambda_mix * p_meta
        p_final = np.clip(p_final, 0.0, 1.0)

        return np.column_stack([1.0 - p_final, p_final])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        """
        Predict binary labels.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.
        threshold : float or None, optional
            Override decision threshold.

        Returns
        -------
        np.ndarray
            Binary predictions.
        """
        thresh = float(threshold) if threshold is not None else self.threshold
        p = self.predict_proba(X_full, alarm_cols, context_cols)[:, 1]
        return (p >= thresh).astype(int)


def _em_gate_fit(p_alarm, p_context, y, sample_weight=None, max_iter=50, tol=1e-5, eps=1e-6, C=10.0):
    """
    Fit a 2-expert EM-based gating model.

    The experts are fixed. The gate is learned from score-derived features and
    returns a per-sample mixture weight over the alarm and context experts.

    Parameters
    ----------
    p_alarm : array-like
        Alarm branch probabilities.
    p_context : array-like
        Context branch probabilities.
    y : array-like
        Binary labels.
    sample_weight : array-like or None, optional
        External sample weights.
    max_iter : int, optional
        Maximum number of EM iterations.
    tol : float, optional
        Convergence tolerance on the weighted log-likelihood.
    eps : float, optional
        Numerical epsilon.
    C : float, optional
        Regularization inverse for the gate logistic regression.

    Returns
    -------
    tuple
        Fitted gate model and final gate probabilities.
    """
    y = np.asarray(y).astype(int).ravel()
    pA = _safe_prob(p_alarm, eps=eps)
    pC = _safe_prob(p_context, eps=eps)

    zA = _logit(pA, eps=eps)
    zC = _logit(pC, eps=eps)
    Z = np.column_stack([zA, zC])

    n = y.shape[0]
    if sample_weight is None:
        sw = np.ones(n, dtype=np.float64)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64).ravel()
        if sw.shape[0] != n:
            sw = np.ones(n, dtype=np.float64)

    LA = np.where(y == 1, pA, 1.0 - pA)
    LC = np.where(y == 1, pC, 1.0 - pC)

    g = np.full((n, 2), 0.5, dtype=np.float64)

    gate = LogisticRegression(
        C=float(C),
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )

    prev_ll = -np.inf

    for _ in range(int(max_iter)):
        numA = g[:, 0] * LA
        numC = g[:, 1] * LC
        den = np.maximum(numA + numC, eps)

        rA = numA / den
        rC = numC / den

        Z2 = np.vstack([Z, Z])
        y2 = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
        w2 = np.concatenate([sw * rA, sw * rC])

        if np.sum(w2) <= 0:
            break

        gate.fit(Z2, y2, sample_weight=w2)

        g = gate.predict_proba(Z)
        if g.shape[1] != 2:
            g = np.column_stack([1.0 - g.ravel(), g.ravel()])

        mix = np.maximum(g[:, 0] * LA + g[:, 1] * LC, eps)
        ll = float(np.sum(sw * np.log(mix)))

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return gate, g


class AlarmContextEMGatedEnsemble:
    """
    EM-gated alarm-context ensemble.

    The final probability is:
        p = gate_alarm * p_alarm + gate_context * p_context
    """

    def __init__(self, model_alarm, model_context, gate_model, threshold=0.5, eps=1e-6):
        """
        Initialize the EM-gated ensemble.

        Parameters
        ----------
        model_alarm : estimator
            Fitted alarm specialist.
        model_context : estimator
            Fitted context specialist.
        gate_model : estimator
            Fitted gating model.
        threshold : float, optional
            Final decision threshold.
        eps : float, optional
            Numerical epsilon.
        """
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.gate_model = gate_model
        self.threshold = float(threshold)
        self.eps = float(eps)

    def _gate_features(self, p_alarm, p_context):
        """
        Build gate features from branch probabilities.

        Parameters
        ----------
        p_alarm : array-like
            Alarm probabilities.
        p_context : array-like
            Context probabilities.

        Returns
        -------
        np.ndarray
            Gate feature matrix.
        """
        p_alarm = _safe_prob(p_alarm, eps=self.eps)
        p_context = _safe_prob(p_context, eps=self.eps)

        zA = _logit(p_alarm, eps=self.eps)
        zC = _logit(p_context, eps=self.eps)
        return np.column_stack([zA, zC])

    def predict_proba(self, X_full, alarm_cols, context_cols):
        """
        Predict class probabilities.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.

        Returns
        -------
        np.ndarray
            Probability matrix with columns [P(class=0), P(class=1)].
        """
        p_alarm = _extract_positive_scores(self.model_alarm, X_full[:, alarm_cols])
        p_context = _extract_positive_scores(self.model_context, X_full[:, context_cols])

        Z = self._gate_features(p_alarm, p_context)
        g = self.gate_model.predict_proba(Z)

        if g.shape[1] != 2:
            g = np.column_stack([1.0 - g.ravel(), g.ravel()])

        p = g[:, 0] * p_alarm + g[:, 1] * p_context
        p = np.clip(p, 0.0, 1.0)

        return np.column_stack([1.0 - p, p])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        """
        Predict binary labels.

        Parameters
        ----------
        X_full : np.ndarray
            Full concatenated matrix.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.
        threshold : float or None, optional
            Override decision threshold.

        Returns
        -------
        np.ndarray
            Binary predictions.
        """
        t = float(threshold) if threshold is not None else self.threshold
        p = self.predict_proba(X_full, alarm_cols, context_cols)[:, 1]
        return (p >= t).astype(int)


class AlarmContextOptimizer:
    """
    Optimizer for alarm-context ensembles.

    Supported fusion layers
    -----------------------
    - fixed:
        Grid-search a deterministic fusion rule from a list of fixed modes.
    - logreg:
        Learn a logistic-regression meta-model on robust score-derived features.
    - mlp:
        Learn a small MLP meta-model on robust score-derived features.
    - em_gate:
        Learn a per-sample gating model with EM.

    Notes
    -----
    This optimizer does not refit the base specialists. It assumes that the
    supplied optimization split is valid for fusion selection.
    """

    def __init__(self, model_alarm, model_context):
        """
        Initialize the optimizer.

        Parameters
        ----------
        model_alarm : estimator
            Fitted alarm specialist.
        model_context : estimator
            Fitted context specialist.
        """
        self.model_alarm = model_alarm
        self.model_context = model_context

    def _check_branch_models(self):
        """
        Validate that branch models can provide usable scores.
        """
        if not (hasattr(self.model_alarm, "predict_proba") or hasattr(self.model_alarm, "decision_function")):
            raise TypeError("model_alarm must implement predict_proba() or decision_function().")

        if not (hasattr(self.model_context, "predict_proba") or hasattr(self.model_context, "decision_function")):
            raise TypeError("model_context must implement predict_proba() or decision_function().")

    def _select_best_threshold(self, y_true, p_score, thresholds, criteria, costeN, costeP):
        """
        Select the best threshold for a fixed score vector.

        Parameters
        ----------
        y_true : np.ndarray
            Binary labels.
        p_score : np.ndarray
            Score vector.
        thresholds : iterable
            Candidate thresholds.
        criteria : str
            Selection criterion.
        costeN : float
            Negative-class cost.
        costeP : float
            Positive-class cost.

        Returns
        -------
        tuple
            Best benefit, best FN, best threshold, and best confusion matrix.
        """
        best_benef = -np.inf
        best_fn = np.inf
        best_thresh = None
        best_cm = None

        for thresh in thresholds:
            thresh = float(thresh)
            y_pred = (p_score >= thresh).astype(int)
            beneficio = _beneficio_metric(y_true, y_pred, costeN, costeP)

            cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            if cm.size == 4:
                tn, fp, fn, tp = cm
            else:
                tn, fp, fn, tp = 0, 0, 0, 0

            update = False
            if criteria == "min_fn":
                if fn < best_fn or (fn == best_fn and beneficio > best_benef):
                    update = True
            else:
                if beneficio > best_benef:
                    update = True

            if update:
                best_benef = beneficio
                best_fn = fn
                best_thresh = thresh
                best_cm = (tn, fp, fn, tp)

        return best_benef, best_fn, best_thresh, best_cm

    def _optimize_fixed(self, p_alarm, p_context, y_arr, alphas, thresholds, criteria, costeN, costeP, fixed_modes):
        """
        Optimize deterministic fixed fusion rules.

        Parameters
        ----------
        p_alarm : np.ndarray
            Alarm probabilities.
        p_context : np.ndarray
            Context probabilities.
        y_arr : np.ndarray
            Binary labels.
        alphas : iterable
            Candidate alpha values.
        thresholds : iterable
            Candidate thresholds.
        criteria : str
            Selection criterion.
        costeN : float
            Negative-class cost.
        costeP : float
            Positive-class cost.
        fixed_modes : list
            Fixed fusion modes to evaluate.

        Returns
        -------
        tuple
            Best ensemble, best benefit, and metadata.
        """
        best_benef = -np.inf
        best_fn = np.inf
        best_ensemble = None
        best_meta = None

        for fusion_mode in fixed_modes:
            alpha_values = alphas
            if fusion_mode in ("product", "geometric"):
                alpha_values = [0.5]

            for alpha in alpha_values:
                alpha = float(alpha)

                p_fused = _fixed_fuse_scores(
                    p_alarm=p_alarm,
                    p_context=p_context,
                    fusion_mode=fusion_mode,
                    alpha=alpha,
                )

                benef, fn, thresh, cm = self._select_best_threshold(
                    y_true=y_arr,
                    p_score=p_fused,
                    thresholds=thresholds,
                    criteria=criteria,
                    costeN=costeN,
                    costeP=costeP,
                )

                is_better = False
                if criteria == "min_fn":
                    if fn < best_fn or (fn == best_fn and benef > best_benef):
                        is_better = True
                else:
                    if benef > best_benef:
                        is_better = True

                if is_better:
                    best_benef = benef
                    best_fn = fn
                    best_ensemble = AlarmContextEnsemble(
                        model_alarm=self.model_alarm,
                        model_context=self.model_context,
                        weight_alarm=alpha,
                        threshold=thresh,
                        fusion_mode=fusion_mode,
                    )
                    best_meta = {
                        "fusion_layer": "fixed",
                        "fusion_mode": fusion_mode,
                        "alpha": None if fusion_mode in ("product", "geometric") else round(alpha, 3),
                        "lambda": None,
                        "threshold": round(float(thresh), 3),
                        "confusion_matrix_opt": list(cm) if cm is not None else None,
                    }

        metadata = {
            **best_meta,
            "beneficio": round(float(best_benef), 5),
            "FN": int(best_fn),
            "criteria": criteria,
            "costeN": int(costeN),
            "costeP": int(costeP),
        }

        return best_ensemble, best_benef, metadata

    def _optimize_em_gate(self, p_alarm, p_context, y_arr, thresholds, criteria, costeN, costeP, base_weight, eps):
        """
        Optimize an EM-based gated fusion.

        Parameters
        ----------
        p_alarm : np.ndarray
            Alarm probabilities.
        p_context : np.ndarray
            Context probabilities.
        y_arr : np.ndarray
            Binary labels.
        thresholds : iterable
            Candidate thresholds.
        criteria : str
            Selection criterion.
        costeN : float
            Negative-class cost.
        costeP : float
            Positive-class cost.
        base_weight : array-like or None
            Base sample weights.
        eps : float
            Numerical epsilon.

        Returns
        -------
        tuple
            Best ensemble, best benefit, and metadata.
        """
        sw = None
        if base_weight is not None:
            sw = _build_cost_sensitive_sample_weight(base_weight, y_arr, costeN, costeP)

        gate_model, g = _em_gate_fit(
            p_alarm=p_alarm,
            p_context=p_context,
            y=y_arr,
            sample_weight=sw,
            max_iter=50,
            tol=1e-5,
            eps=eps,
            C=10.0,
        )

        p_ens = g[:, 0] * p_alarm + g[:, 1] * p_context
        p_ens = np.clip(p_ens, 0.0, 1.0)

        benef, fn, thresh, cm = self._select_best_threshold(
            y_true=y_arr,
            p_score=p_ens,
            thresholds=thresholds,
            criteria=criteria,
            costeN=costeN,
            costeP=costeP,
        )

        best_ensemble = AlarmContextEMGatedEnsemble(
            model_alarm=self.model_alarm,
            model_context=self.model_context,
            gate_model=gate_model,
            threshold=thresh,
            eps=eps,
        )

        metadata = {
            "fusion_layer": "em_gate",
            "fusion_mode": "em_gate",
            "alpha": None,
            "lambda": None,
            "threshold": round(float(thresh), 3),
            "beneficio": round(float(benef), 5),
            "FN": int(fn),
            "criteria": criteria,
            "costeN": int(costeN),
            "costeP": int(costeP),
            "gate_C": 10.0,
            "confusion_matrix_opt": list(cm) if cm is not None else None,
        }

        return best_ensemble, benef, metadata

    def _optimize_meta(self, fusion_layer, p_alarm, p_context, y_arr, alphas, lambdas, thresholds,
                       criteria, costeN, costeP, base_weight, logreg_C, logreg_max_iter,
                       logreg_solver, mlp_hidden, mlp_alpha, mlp_max_iter, eps):
        """
        Optimize a meta-model-based fusion.

        Parameters
        ----------
        fusion_layer : str
            Either "logreg" or "mlp".
        p_alarm : np.ndarray
            Alarm probabilities.
        p_context : np.ndarray
            Context probabilities.
        y_arr : np.ndarray
            Binary labels.
        alphas : iterable
            Candidate alpha values.
        lambdas : iterable
            Candidate lambda values.
        thresholds : iterable
            Candidate thresholds.
        criteria : str
            Selection criterion.
        costeN : float
            Negative-class cost.
        costeP : float
            Positive-class cost.
        base_weight : array-like or None
            Base sample weights.
        logreg_C : float
            Logistic regression C.
        logreg_max_iter : int
            Logistic regression max_iter.
        logreg_solver : str
            Logistic regression solver.
        mlp_hidden : tuple
            MLP hidden structure.
        mlp_alpha : float
            MLP regularization.
        mlp_max_iter : int
            MLP max_iter.
        eps : float
            Numerical epsilon.

        Returns
        -------
        tuple
            Best ensemble, best benefit, and metadata.
        """
        best_benef = -np.inf
        best_fn = np.inf
        best_ensemble = None
        best_meta = None

        pa = _safe_prob(p_alarm, eps=eps)
        pc = _safe_prob(p_context, eps=eps)
        Z_base = np.column_stack([_logit(pa, eps=eps), _logit(pc, eps=eps)])

        sw = None
        if base_weight is not None:
            sw = _build_cost_sensitive_sample_weight(base_weight, y_arr, costeN, costeP)

        for alpha in alphas:
            alpha = float(alpha)

            p_lin = alpha * p_alarm + (1.0 - alpha) * p_context
            p_lin = np.clip(p_lin, 0.0, 1.0)

            pl = _safe_prob(p_lin, eps=eps)
            Z = np.column_stack([Z_base, _logit(pl, eps=eps)])

            if fusion_layer == "logreg":
                meta_model = LogisticRegression(
                    C=float(logreg_C),
                    max_iter=int(logreg_max_iter),
                    solver=str(logreg_solver),
                    class_weight=None,
                    random_state=42,
                )
                meta_model.fit(Z, y_arr, sample_weight=sw)
            else:
                meta_model = MLPClassifier(
                    hidden_layer_sizes=tuple(mlp_hidden),
                    activation="relu",
                    solver="adam",
                    alpha=float(mlp_alpha),
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=int(mlp_max_iter),
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=42,
                )

                if sw is not None:
                    try:
                        meta_model.fit(Z, y_arr, sample_weight=sw)
                    except TypeError:
                        meta_model.fit(Z, y_arr)
                else:
                    meta_model.fit(Z, y_arr)

            p_meta = np.asarray(meta_model.predict_proba(Z)[:, 1], dtype=np.float64)

            for lam in lambdas:
                lam = float(lam)

                p_final = (1.0 - lam) * p_lin + lam * p_meta
                p_final = np.clip(p_final, 0.0, 1.0)

                benef, fn, thresh, cm = self._select_best_threshold(
                    y_true=y_arr,
                    p_score=p_final,
                    thresholds=thresholds,
                    criteria=criteria,
                    costeN=costeN,
                    costeP=costeP,
                )

                is_better = False
                if criteria == "min_fn":
                    if fn < best_fn or (fn == best_fn and benef > best_benef):
                        is_better = True
                else:
                    if benef > best_benef:
                        is_better = True

                if is_better:
                    best_benef = benef
                    best_fn = fn
                    best_ensemble = AlarmContextMetaEnsemble(
                        model_alarm=self.model_alarm,
                        model_context=self.model_context,
                        meta_model=meta_model,
                        alpha=alpha,
                        lambda_mix=lam,
                        threshold=thresh,
                        eps=eps,
                    )
                    best_meta = {
                        "fusion_layer": fusion_layer,
                        "fusion_mode": "meta_logistic" if fusion_layer == "logreg" else "meta_mlp",
                        "alpha": round(alpha, 3),
                        "lambda": round(lam, 3),
                        "threshold": round(float(thresh), 3),
                        "meta_model": meta_model,
                        "confusion_matrix_opt": list(cm) if cm is not None else None,
                    }

        metadata = {
            "fusion_layer": best_meta.get("fusion_layer", fusion_layer),
            "fusion_mode": best_meta.get("fusion_mode", fusion_layer),
            "alpha": best_meta.get("alpha", None),
            "lambda": best_meta.get("lambda", None),
            "threshold": best_meta.get("threshold", None),
            "beneficio": round(float(best_benef), 5),
            "FN": int(best_fn),
            "criteria": criteria,
            "costeN": int(costeN),
            "costeP": int(costeP),
            "confusion_matrix_opt": best_meta.get("confusion_matrix_opt", None),
        }

        if best_meta.get("fusion_layer") == "logreg":
            meta = best_meta["meta_model"]
            metadata["logreg_C"] = float(logreg_C)
            metadata["logreg_solver"] = str(logreg_solver)
            metadata["meta_coef"] = getattr(meta, "coef_", None).tolist() if hasattr(meta, "coef_") else None
            metadata["meta_intercept"] = getattr(meta, "intercept_", None).tolist() if hasattr(meta, "intercept_") else None

        if best_meta.get("fusion_layer") == "mlp":
            metadata["mlp_hidden"] = list(mlp_hidden)
            metadata["mlp_alpha"] = float(mlp_alpha)
            metadata["mlp_max_iter"] = int(mlp_max_iter)

        return best_ensemble, best_benef, metadata

    def optimize(
        self,
        X_test_full,
        y_test,
        alarm_cols,
        context_cols,
        alphas=np.linspace(0.0, 1.0, 21),
        lambdas=np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]),
        thresholds=np.linspace(0.1, 0.9, 17),
        criteria="max_beneficio",
        costeN=1,
        costeP=3,
        fusion_layer="fixed",
        fixed_modes=None,
        base_weight=None,
        logreg_C=10.0,
        logreg_max_iter=5000,
        logreg_solver="lbfgs",
        mlp_hidden=(4,),
        mlp_alpha=1e-3,
        mlp_max_iter=500,
        eps=1e-6,
    ):
        """
        Optimize the ensemble on a given optimization split.

        Parameters
        ----------
        X_test_full : np.ndarray
            Full concatenated optimization matrix.
        y_test : array-like
            Binary labels for the optimization split.
        alarm_cols : slice or array-like
            Alarm feature columns.
        context_cols : slice or array-like
            Context feature columns.
        alphas : iterable, optional
            Candidate alpha values.
        lambdas : iterable, optional
            Candidate lambda values for meta fusion.
        thresholds : iterable, optional
            Candidate decision thresholds.
        criteria : str, optional
            Selection criterion: "max_beneficio" or "min_fn".
        costeN : float, optional
            Negative-class cost.
        costeP : float, optional
            Positive-class cost.
        fusion_layer : str, optional
            Fusion family: "fixed", "logreg", "mlp", "em_gate".
        fixed_modes : list or None, optional
            Fixed fusion modes to test when fusion_layer == "fixed".
        base_weight : array-like or None, optional
            Base sample weights.
        logreg_C : float, optional
            Logistic regression C for meta fusion.
        logreg_max_iter : int, optional
            Logistic regression max_iter.
        logreg_solver : str, optional
            Logistic regression solver.
        mlp_hidden : tuple, optional
            Hidden structure for MLP meta fusion.
        mlp_alpha : float, optional
            MLP regularization strength.
        mlp_max_iter : int, optional
            MLP max_iter.
        eps : float, optional
            Numerical epsilon.

        Returns
        -------
        tuple
            Best ensemble object, best benefit, and metadata.
        """
        self._check_branch_models()

        y_arr = np.asarray(y_test).astype(int).ravel()
        if y_arr.ndim != 1:
            raise ValueError("y_test must be a 1D binary array.")

        fusion_layer = str(fusion_layer).lower()

        if fixed_modes is None:
            fixed_modes = ["linear", "min", "product", "geometric", "alarm_only_gate"]

        p_alarm = _extract_positive_scores(self.model_alarm, X_test_full[:, alarm_cols])
        p_context = _extract_positive_scores(self.model_context, X_test_full[:, context_cols])

        if fusion_layer == "fixed":
            return self._optimize_fixed(
                p_alarm=p_alarm,
                p_context=p_context,
                y_arr=y_arr,
                alphas=alphas,
                thresholds=thresholds,
                criteria=criteria,
                costeN=costeN,
                costeP=costeP,
                fixed_modes=fixed_modes,
            )

        if fusion_layer == "em_gate":
            return self._optimize_em_gate(
                p_alarm=p_alarm,
                p_context=p_context,
                y_arr=y_arr,
                thresholds=thresholds,
                criteria=criteria,
                costeN=costeN,
                costeP=costeP,
                base_weight=base_weight,
                eps=eps,
            )

        if fusion_layer in ("logreg", "mlp"):
            return self._optimize_meta(
                fusion_layer=fusion_layer,
                p_alarm=p_alarm,
                p_context=p_context,
                y_arr=y_arr,
                alphas=alphas,
                lambdas=lambdas,
                thresholds=thresholds,
                criteria=criteria,
                costeN=costeN,
                costeP=costeP,
                base_weight=base_weight,
                logreg_C=logreg_C,
                logreg_max_iter=logreg_max_iter,
                logreg_solver=logreg_solver,
                mlp_hidden=mlp_hidden,
                mlp_alpha=mlp_alpha,
                mlp_max_iter=mlp_max_iter,
                eps=eps,
            )

        raise ValueError(
            "Unknown fusion_layer. Supported values are: "
            "'fixed', 'logreg', 'mlp', 'em_gate'."
        )