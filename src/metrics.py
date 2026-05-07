"""
Métriques d'évaluation pour la régression de score.
"""
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def compute_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    corr, _ = pearsonr(y_true, y_pred)
    return float(corr)


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray, min_score: int = 0, max_score: int = 5) -> float:
    """Quadratic Weighted Kappa — arrondi et clipping pour scores discrets."""
    y_true_int = np.clip(np.round(y_true).astype(int), min_score, max_score)
    y_pred_int = np.clip(np.round(y_pred).astype(int), min_score, max_score)
    labels = list(range(min_score, max_score + 1))
    return float(cohen_kappa_score(y_true_int, y_pred_int, labels=labels, weights="quadratic"))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse":    compute_rmse(y_true, y_pred),
        "mae":     compute_mae(y_true, y_pred),
        "r2":      compute_r2(y_true, y_pred),
        "pearson": compute_pearson(y_true, y_pred),
        "qwk":     compute_qwk(y_true, y_pred),
    }


def compute_metrics_for_trainer(eval_pred) -> dict:
    """
    Fonction passée à Trainer(compute_metrics=...).
    eval_pred est un objet EvalPrediction(predictions, label_ids).
    """
    predictions, labels = eval_pred
    predictions = predictions.flatten()
    labels = labels.flatten()
    return {
        "rmse":    compute_rmse(labels, predictions),
        "mae":     compute_mae(labels, predictions),
        "r2":      compute_r2(labels, predictions),
        "pearson": compute_pearson(labels, predictions),
        "qwk":     compute_qwk(labels, predictions),
    }
