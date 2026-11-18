"""
Post-hoc recalibration of a trained classifier head.

Fits a per-class additive offset b on the VALIDATION logits and applies it to the TEST logits:

    pred = argmax_k (logit_k + b_k)

Adding b_k to logit k shifts only the argmax decision. 

Two methods, both fitted on validation only:

    logitadj  Logit adjustment, b = -tau * log(prior). One parameter (tau), chosen on a grid to
              maximise validation balanced accuracy. Robust even when validation has few samples
              of the rare classes. tau = 0 is the uncalibrated head.
    biasoff   One free offset per class, coordinate ascent on validation balanced accuracy,
              started from the logit-adjustment solution. More flexible, but can overfit when a
              class has only a handful of validation samples: compare it with logitadj.

"""
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

METHODS = ("logitadj", "biasoff")


def _balanced_acc(labels: np.ndarray, logits: np.ndarray, offsets: np.ndarray) -> float:
    return balanced_accuracy_score(labels, (logits + offsets).argmax(axis=1))


def log_prior(labels: np.ndarray, n_classes: int, smoothing: float = 1.0) -> np.ndarray:
    counts = np.bincount(labels, minlength=n_classes).astype(float) + smoothing
    return np.log(counts / counts.sum())


def fit_logit_adjustment(val_logits: np.ndarray, val_labels: np.ndarray, log_p: np.ndarray,
                         taus: np.ndarray = np.linspace(0.0, 3.0, 61)):
    """Best tau on validation; ties go to the smallest tau (closest to the uncalibrated head)."""
    scores = [_balanced_acc(val_labels, val_logits, -t * log_p) for t in taus]
    i = int(np.argmax(scores))  # argmax returns the first (= smallest tau) on ties
    return float(taus[i]), -taus[i] * log_p, float(scores[i])


def fit_bias_offsets(val_logits: np.ndarray, val_labels: np.ndarray, init: Optional[np.ndarray] = None,
                     n_steps: int = 41, span: float = 3.0, n_rounds: int = 3):
    """Coordinate ascent on validation balanced accuracy.

    The search range for each class is init_k +- span * std(logits), so it adapts to the logit scale
    of each geometry (hyperbolic and spherical heads have very different logit magnitudes).
    Only strict improvements are accepted, so offsets stay at init unless validation says otherwise.
    """
    n_classes = val_logits.shape[1]
    offsets = np.zeros(n_classes) if init is None else np.asarray(init, dtype=float).copy()
    scale = float(val_logits.std()) or 1.0
    deltas = np.linspace(-span, span, n_steps) * scale
    best = _balanced_acc(val_labels, val_logits, offsets)

    for _ in range(n_rounds):
        improved = False
        for k in range(n_classes):
            base = offsets[k]
            for d in deltas:
                cand = offsets.copy()
                cand[k] = base + d
                score = _balanced_acc(val_labels, val_logits, cand)
                if score > best + 1e-12:
                    best, offsets, improved = score, cand, True
        if not improved:
            break
    return offsets - offsets.mean(), float(best)  # argmax is invariant to a common shift


def decision_metrics(labels: np.ndarray, logits: np.ndarray, offsets: np.ndarray, n_classes: int) -> Dict:
    preds = (logits + offsets).argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", labels=np.arange(n_classes), zero_division=0)),
        "recall_per_class": recall_score(labels, preds, average=None, labels=np.arange(n_classes),
                                         zero_division=0),
    }


def calibrate(val_logits: np.ndarray, val_labels: np.ndarray,
              test_logits: np.ndarray, test_labels: np.ndarray, n_classes: int) -> Dict:
    """Fit both methods on validation, evaluate on test. Returns {method: {...}} plus validation counts."""
    val_logits = np.asarray(val_logits, dtype=np.float64)
    test_logits = np.asarray(test_logits, dtype=np.float64)
    val_labels = np.asarray(val_labels).astype(int)
    test_labels = np.asarray(test_labels).astype(int)

    log_p = log_prior(val_labels, n_classes)
    zeros = np.zeros(n_classes)
    out = {
        "val_class_counts": np.bincount(val_labels, minlength=n_classes),
        "val_balanced_accuracy_uncalibrated": _balanced_acc(val_labels, val_logits, zeros),
    }

    tau, la_offsets, la_val = fit_logit_adjustment(val_logits, val_labels, log_p)
    out["logitadj"] = {"tau": tau, "offsets": la_offsets, "val_balanced_accuracy": la_val,
                       "test": decision_metrics(test_labels, test_logits, la_offsets, n_classes)}

    bo_offsets, bo_val = fit_bias_offsets(val_logits, val_labels, init=la_offsets)
    out["biasoff"] = {"offsets": bo_offsets, "val_balanced_accuracy": bo_val,
                      "test": decision_metrics(test_labels, test_logits, bo_offsets, n_classes)}
    return out