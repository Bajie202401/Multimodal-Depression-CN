import numpy as np
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, mean_absolute_error,
    mean_squared_error
)
from scipy.stats import pearsonr, spearmanr
def classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    out = {}
    out['accuracy'] = accuracy_score(y_true, y_pred)
    out['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    out['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    try:
        out['auroc'] = roc_auc_score(y_true, y_prob)
    except Exception:
        out['auroc'] = np.nan
    try:
        out['pr_auc'] = average_precision_score(y_true, y_prob)
    except Exception:
        out['pr_auc'] = np.nan
    out['precision'] = precision_score(y_true, y_pred, zero_division=0)
    out['recall'] = recall_score(y_true, y_pred, zero_division=0)
    return out
def regression_metrics(y_true, y_pred):
    out = {}
    out['mae'] = mean_absolute_error(y_true, y_pred)
    out['rmse'] = mean_squared_error(y_true, y_pred) ** 0.5
    try:
        out['pearson_r'] = pearsonr(y_true, y_pred)[0]
    except Exception:
        out['pearson_r'] = np.nan
    try:
        out['spearman_rho'] = spearmanr(y_true, y_pred)[0]
    except Exception:
        out['spearman_rho'] = np.nan
    y_t = np.asarray(y_true); y_p = np.asarray(y_pred)
    mu_t, mu_p = y_t.mean(), y_p.mean()
    var_t, var_p = y_t.var(), y_p.var()
    cov = np.mean((y_t - mu_t)*(y_p - mu_p))
    ccc = (2*cov) / (var_t + var_p + (mu_t - mu_p)**2 + 1e-8)
    out['ccc'] = float(ccc)
    return out
