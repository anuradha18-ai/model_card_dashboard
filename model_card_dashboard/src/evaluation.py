"""Metric computation, threshold selection and result containers."""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import Config


@dataclass
class ModelResult:
    name: str
    y_proba: np.ndarray
    threshold: float          # operating threshold chosen on training data only
    metrics_default: dict     # at the default 0.5 threshold
    metrics_tuned: dict       # at the tuned threshold
    cm_default: np.ndarray
    cm_tuned: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    prec_curve: np.ndarray
    rec_curve: np.ndarray


def compute_metrics(y_true, y_proba, threshold: float, config: Config) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),      # threshold independent
        "PR-AUC": average_precision_score(y_true, y_proba),  # threshold independent
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Business cost": float(fn * config.cost_false_negative + fp * config.cost_false_positive),
    }


def tune_threshold(model, X_train, y_train, config: Config) -> float:
    """Pick the F1-maximising threshold from out-of-fold predictions on the
    training set, so the test set is never used for tuning (no leakage)."""
    cv = StratifiedKFold(config.cv_folds, shuffle=True, random_state=config.random_state)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def evaluate_model(name, model, X_train, X_test, y_train, y_test, config: Config) -> ModelResult:
    threshold = tune_threshold(model, X_train, y_train, config)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
    default = compute_metrics(y_test, y_proba, config.default_threshold, config)
    tuned = compute_metrics(y_test, y_proba, threshold, config)
    cm = lambda m: np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    return ModelResult(name, y_proba, threshold, default, tuned, cm(default), cm(tuned),
                       fpr, tpr, prec_curve, rec_curve)
