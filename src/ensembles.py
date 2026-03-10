# src/ensembles.py
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from src.utils import _beneficio_metric

def _safe_prob(p, eps=1e-6):
    """
    Clip probabilities to avoid logit infinities and keep numeric stability.
    """
    p = np.asarray(p, dtype=np.float64)
    return np.clip(p, eps, 1.0 - eps)


def _logit(p, eps=1e-6):
    """
    Compute logit(p) in a numerically stable way.
    """
    p = _safe_prob(p, eps=eps)
    return np.log(p / (1.0 - p))


def _build_cost_sensitive_sample_weight(base_weight, y, costeN, costeP):
    """
    Build per-sample weights for cost-sensitive learning.

    The weight is:
        w_i = base_weight_i * (costeP if y_i==1 else costeN)

    If base_weight is None or invalid, it falls back to ones.
    No clipping or normalization is applied by design.

    Parameters
    ----------
    base_weight : array-like or None
        Base per-sample weights (e.g., analyst experience). Can be None.
    y : array-like
        Binary labels (0/1).
    costeN : float
        Negative class multiplier.
    costeP : float
        Positive class multiplier.

    Returns
    -------
    np.ndarray
        Cost-sensitive sample weights (float64).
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



class AlarmContextEnsemble:
    """
    Linear convex ensemble:
        p = alpha * p_alarm + (1 - alpha) * p_context
    """
    def __init__(self, model_alarm, model_context, weight_alarm=0.75, threshold=0.42):
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.weight_alarm = float(weight_alarm)
        self.weight_context = 1.0 - float(weight_alarm)
        self.threshold = float(threshold)

    def predict_proba(self, X_full, alarm_cols, context_cols):
        p_alarm = self.model_alarm.predict_proba(X_full[:, alarm_cols])[:, 1]
        p_context = self.model_context.predict_proba(X_full[:, context_cols])[:, 1]
        p = self.weight_alarm * p_alarm + self.weight_context * p_context
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        thresh = float(threshold) if threshold is not None else self.threshold
        return (self.predict_proba(X_full, alarm_cols, context_cols)[:, 1] >= thresh).astype(int)


class AlarmContextMetaEnsemble:
    """
    Fail-safe meta ensemble:
    - Compute p_lin from alpha
    - Compute p_meta from a meta-model (logreg or small MLP) using robust features
    - Final probability:
        p_final = (1-lambda) * p_lin + lambda * p_meta

    If lambda == 0, this reduces exactly to the linear ensemble.
    """
    def __init__(self, model_alarm, model_context, meta_model, alpha, lambda_mix, threshold, eps=1e-6):
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.meta_model = meta_model
        self.alpha = float(alpha)
        self.lambda_mix = float(lambda_mix)
        self.threshold = float(threshold)
        self.eps = float(eps)

    def _meta_features_from_probs(self, p_alarm, p_context):
        """
        Build robust meta-features from base probabilities.
        Uses logits (better behaved than raw probabilities under extreme imbalance).
        Includes logit(p_lin) as a stabilizer feature.
        """
        p_alarm = _safe_prob(p_alarm, eps=self.eps)
        p_context = _safe_prob(p_context, eps=self.eps)

        p_lin = self.alpha * p_alarm + (1.0 - self.alpha) * p_context
        p_lin = _safe_prob(p_lin, eps=self.eps)

        z = np.column_stack([
            _logit(p_alarm, eps=self.eps),
            _logit(p_context, eps=self.eps),
            _logit(p_lin, eps=self.eps),
        ])
        return z, p_lin

    def predict_proba(self, X_full, alarm_cols, context_cols):
        p_alarm = self.model_alarm.predict_proba(X_full[:, alarm_cols])[:, 1]
        p_context = self.model_context.predict_proba(X_full[:, context_cols])[:, 1]

        Z, p_lin = self._meta_features_from_probs(p_alarm, p_context)
        p_meta = self.meta_model.predict_proba(Z)[:, 1]

        p_final = (1.0 - self.lambda_mix) * p_lin + self.lambda_mix * p_meta
        p_final = np.clip(p_final, 0.0, 1.0)

        return np.column_stack([1.0 - p_final, p_final])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        thresh = float(threshold) if threshold is not None else self.threshold
        return (self.predict_proba(X_full, alarm_cols, context_cols)[:, 1] >= thresh).astype(int)


def _em_gate_fit(p_alarm, p_context, y, sample_weight=None, max_iter=50, tol=1e-5, eps=1e-6, C=10.0):
    """
    Fit a 2-expert mixture-of-experts gate using EM.

    Experts are fixed Bernoulli predictors with probabilities p_alarm and p_context.
    Gate is a softmax over linear logits: g(x) = softmax(W * z + b), where z are features
    derived from p_alarm/p_context (logits).

    Returns
    -------
    gate_model : sklearn LogisticRegression
        Multinomial logistic regression modelling responsibilities as "soft labels".
    g : np.ndarray
        Gate probabilities shape (n_samples, 2): [g_alarm, g_context]
    """
    y = np.asarray(y).astype(int).ravel()
    pA = np.clip(np.asarray(p_alarm, dtype=np.float64), eps, 1.0 - eps)
    pC = np.clip(np.asarray(p_context, dtype=np.float64), eps, 1.0 - eps)

    # Features for gating: logits are much more informative under heavy imbalance
    zA = np.log(pA / (1.0 - pA))
    zC = np.log(pC / (1.0 - pC))
    Z = np.column_stack([zA, zC])

    n = y.shape[0]
    if sample_weight is None:
        sw = np.ones(n, dtype=np.float64)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64).ravel()
        if sw.shape[0] != n:
            sw = np.ones(n, dtype=np.float64)

    # Likelihoods under each expert (Bernoulli)
    # Lk = p_k^y * (1-p_k)^(1-y)
    LA = np.where(y == 1, pA, 1.0 - pA)
    LC = np.where(y == 1, pC, 1.0 - pC)

    # Initialize gate uniformly
    g = np.full((n, 2), 0.5, dtype=np.float64)

    # Gate model (multinomial for 2 classes)
    gate = LogisticRegression(
        C=float(C),
        max_iter=2000,
        solver="lbfgs",
        # multi_class="multinomial",
        random_state=42,
    )

    prev_ll = -np.inf

    for _ in range(int(max_iter)):
        # -----------------------
        # E-step: responsibilities
        # r_i,k ∝ g_i,k * L_i,k
        # -----------------------
        numA = g[:, 0] * LA
        numC = g[:, 1] * LC
        den = numA + numC
        den = np.maximum(den, eps)

        rA = numA / den
        rC = numC / den

        # -----------------------
        # M-step: fit gate to soft labels r (weighted)
        # We convert soft responsibilities to a "hard" label with weights:
        # - sample i contributes to class 0 with weight sw_i*rA
        # - sample i contributes to class 1 with weight sw_i*rC
        # This is a standard trick to fit soft labels with sklearn.
        # -----------------------
        Z2 = np.vstack([Z, Z])
        y2 = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
        w2 = np.concatenate([sw * rA, sw * rC])

        # Avoid all-zero weights corner case
        if np.sum(w2) <= 0:
            break

        gate.fit(Z2, y2, sample_weight=w2)

        # Update gate probabilities
        g = gate.predict_proba(Z)  # columns correspond to classes [0,1]
        # Ensure shape (n,2)
        if g.shape[1] != 2:
            # Defensive fallback
            g = np.column_stack([1.0 - g.ravel(), g.ravel()])

        # Monitor (weighted) log-likelihood
        # ll = sum_i sw_i * log( g_i0*LA_i + g_i1*LC_i )
        mix = g[:, 0] * LA + g[:, 1] * LC
        mix = np.maximum(mix, eps)
        ll = float(np.sum(sw * np.log(mix)))

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return gate, g

class AlarmContextEMGatedEnsemble:
    """
    EM-gated ensemble with a learned gate_model (LogisticRegression) that outputs
    per-sample mixture weights for combining p_alarm and p_context.
    """
    def __init__(self, model_alarm, model_context, gate_model, threshold=0.5, eps=1e-6):
        self.model_alarm = model_alarm
        self.model_context = model_context
        self.gate_model = gate_model
        self.threshold = float(threshold)
        self.eps = float(eps)

    def _gate_features(self, pA, pC):
        pA = np.clip(np.asarray(pA, dtype=np.float64), self.eps, 1.0 - self.eps)
        pC = np.clip(np.asarray(pC, dtype=np.float64), self.eps, 1.0 - self.eps)
        zA = np.log(pA / (1.0 - pA))
        zC = np.log(pC / (1.0 - pC))
        return np.column_stack([zA, zC])

    def predict_proba(self, X_full, alarm_cols, context_cols):
        pA = self.model_alarm.predict_proba(X_full[:, alarm_cols])[:, 1]
        pC = self.model_context.predict_proba(X_full[:, context_cols])[:, 1]
        Z = self._gate_features(pA, pC)
        g = self.gate_model.predict_proba(Z)  # shape (n,2): [gate_alarm, gate_context]
        p = g[:, 0] * pA + g[:, 1] * pC
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X_full, alarm_cols, context_cols, threshold=None):
        t = float(threshold) if threshold is not None else self.threshold
        return (self.predict_proba(X_full, alarm_cols, context_cols)[:, 1] >= t).astype(int)

class AlarmContextOptimizer:
    """
    Optimizer for combining alarm+context models.

    Supported fusion layers:
    - "linear": grid-search alpha and threshold on p_lin.
    - "logreg": train a logistic regression meta-model on robust features and search lambda+threshold.
    - "mlp": train a small MLP meta-model on robust features and search lambda+threshold.

    IMPORTANT:
    - This optimizer does not refit base models.
    - Provide a proper optimization split (not final test) to avoid leakage.
    """
    def __init__(self, model_alarm, model_context):
        self.model_alarm = model_alarm
        self.model_context = model_context

    def _check_predict_proba(self):
        if not hasattr(self.model_alarm, "predict_proba"):
            raise TypeError("model_alarm must implement predict_proba().")
        if not hasattr(self.model_context, "predict_proba"):
            raise TypeError("model_context must implement predict_proba().")

    def _select_best(self, y_true, p_score, thresholds, criteria, costeN, costeP, best_benef, best_fn, best_thresh):
        """
        Given a probability score vector and candidate thresholds, pick the best threshold.
        """
        for thresh in thresholds:
            thresh = float(thresh)
            y_pred = (p_score >= thresh).astype(int)

            beneficio = _beneficio_metric(y_true, y_pred, costeN, costeP)
            fn = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()[2]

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

        return best_benef, best_fn, best_thresh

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
        fusion_layer="linear",
        base_weight=None,
        # logreg params
        logreg_C=10.0,
        logreg_max_iter=5000,
        logreg_solver="lbfgs",
        # mlp params (tiny)
        mlp_hidden=(4,),
        mlp_alpha=1e-3,
        mlp_max_iter=500,
        eps=1e-6
    ):
        """
        Optimize ensemble maximizing the Bayes benefit on the provided optimization set.
    
        Supported fusion_layer:
          - "linear": grid-search alpha + threshold on p_lin
          - "logreg": meta-model (logistic regression) on logits + lambda mixing + threshold
          - "mlp": tiny MLP meta-model on logits + lambda mixing + threshold
          - "em_gate": EM-trained gating network (per-sample mixing) + threshold
    
        Returns
        -------
        (best_ensemble, best_beneficio, metadata)
        """
        self._check_predict_proba()
    
        y_arr = np.asarray(y_test).astype(int).ravel()
        if y_arr.ndim != 1:
            raise ValueError("y_test must be a 1D binary array")
    
        # Base probabilities on the optimization set
        p_alarm = self.model_alarm.predict_proba(X_test_full[:, alarm_cols])[:, 1]
        p_context = self.model_context.predict_proba(X_test_full[:, context_cols])[:, 1]
        p_alarm = np.asarray(p_alarm, dtype=np.float64)
        p_context = np.asarray(p_context, dtype=np.float64)
    
        # Consistent comparator
        def is_better(new_benef, new_fn, best_benef, best_fn):
            if criteria == "min_fn":
                return (new_fn < best_fn) or (new_fn == best_fn and new_benef > best_benef)
            return new_benef > best_benef
    
        best_benef = -np.inf
        best_fn = np.inf
        best_ensemble = None
        best_meta = {}
    
        # ------------------------------------------------------------------
        # LINEAR
        # ------------------------------------------------------------------
        if fusion_layer == "linear":
            for alpha in alphas:
                alpha = float(alpha)
                p_lin = alpha * p_alarm + (1.0 - alpha) * p_context
                p_lin = np.clip(p_lin, 0.0, 1.0)
    
                benef, fn, thresh = self._select_best(
                    y_arr, p_lin, thresholds, criteria, costeN, costeP, -np.inf, np.inf, None
                )
    
                if is_better(benef, fn, best_benef, best_fn):
                    best_benef = benef
                    best_fn = fn
                    best_ensemble = AlarmContextEnsemble(
                        self.model_alarm, self.model_context,
                        weight_alarm=alpha, threshold=thresh
                    )
                    best_meta = {
                        "fusion_layer": "linear",
                        "alpha": round(alpha, 3),
                        "lambda": 0.0,
                        "threshold": round(float(thresh), 3),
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
    
        # ------------------------------------------------------------------
        # EM GATE
        # ------------------------------------------------------------------
        if fusion_layer == "em_gate":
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
    
            benef, fn, thresh = self._select_best(
                y_arr, p_ens, thresholds, criteria, costeN, costeP, -np.inf, np.inf, None
            )
    
            best_ensemble = AlarmContextEMGatedEnsemble(
                self.model_alarm, self.model_context, gate_model,
                threshold=thresh, eps=eps
            )
    
            metadata = {
                "fusion_layer": "em_gate",
                "alpha": None,
                "lambda": None,
                "threshold": round(float(thresh), 3),
                "beneficio": round(float(benef), 5),
                "FN": int(fn),
                "criteria": criteria,
                "costeN": int(costeN),
                "costeP": int(costeP),
                "gate_C": 10.0,
            }
            return best_ensemble, benef, metadata
    
        # Precompute base logits for meta-feature construction (logreg/mlp)
        pa = _safe_prob(p_alarm, eps=eps)
        pc = _safe_prob(p_context, eps=eps)
        Z_base = np.column_stack([_logit(pa, eps=eps), _logit(pc, eps=eps)])
    
        # ------------------------------------------------------------------
        # LOGREG / MLP meta-model + lambda mixing + threshold
        # ------------------------------------------------------------------
        if fusion_layer not in ("logreg", "mlp"):
            raise ValueError("Unknown fusion_layer. Use 'linear', 'logreg', 'mlp' or 'em_gate'.")
    
        for alpha in alphas:
            alpha = float(alpha)
            p_lin = alpha * p_alarm + (1.0 - alpha) * p_context
            p_lin = np.clip(p_lin, 0.0, 1.0)
    
            pl = _safe_prob(p_lin, eps=eps)
            Z = np.column_stack([Z_base, _logit(pl, eps=eps)])
    
            sw = None
            if base_weight is not None:
                sw = _build_cost_sensitive_sample_weight(base_weight, y_arr, costeN, costeP)
    
            if fusion_layer == "logreg":
                meta = LogisticRegression(
                    C=float(logreg_C),
                    max_iter=int(logreg_max_iter),
                    solver=str(logreg_solver),
                    class_weight=None,
                    random_state=42
                )
                meta.fit(Z, y_arr, sample_weight=sw)
            else:
                meta = MLPClassifier(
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
                        meta.fit(Z, y_arr, sample_weight=sw)
                    except TypeError:
                        meta.fit(Z, y_arr)
                else:
                    meta.fit(Z, y_arr)
    
            p_meta = meta.predict_proba(Z)[:, 1]
            p_meta = np.asarray(p_meta, dtype=np.float64)
    
            for lam in lambdas:
                lam = float(lam)
                p_final = (1.0 - lam) * p_lin + lam * p_meta
                p_final = np.clip(p_final, 0.0, 1.0)
    
                benef, fn, thresh = self._select_best(
                    y_arr, p_final, thresholds, criteria, costeN, costeP, -np.inf, np.inf, None
                )
    
                if is_better(benef, fn, best_benef, best_fn):
                    best_benef = benef
                    best_fn = fn
                    best_ensemble = AlarmContextMetaEnsemble(
                        self.model_alarm, self.model_context,
                        meta_model=meta,
                        alpha=alpha,
                        lambda_mix=lam,
                        threshold=thresh,
                        eps=eps
                    )
                    best_meta = {
                        "fusion_layer": fusion_layer,
                        "alpha": round(alpha, 3),
                        "lambda": round(lam, 3),
                        "threshold": round(float(thresh), 3),
                        "meta_model": meta,
                    }
    
        metadata = {
            "fusion_layer": best_meta.get("fusion_layer", fusion_layer),
            "alpha": best_meta.get("alpha", None),
            "lambda": best_meta.get("lambda", None),
            "threshold": best_meta.get("threshold", None),
            "beneficio": round(float(best_benef), 5),
            "FN": int(best_fn),
            "criteria": criteria,
            "costeN": int(costeN),
            "costeP": int(costeP),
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