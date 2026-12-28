"""Compute visit-level medication recommendation metrics."""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


def multihot(meds, n_med):
    """Encode the selected medications as a binary vector."""
    v = np.zeros(n_med, dtype=np.float32)
    v[list(meds)] = 1.0
    return v


def multi_label_metric(y_gt, y_pred_prob, threshold=0.5):
    """Compute overlap scores at the threshold and integrate the precision-recall curve."""
    y_gt = np.asarray(y_gt, dtype=np.float32)
    y_pred_prob = np.asarray(y_pred_prob, dtype=np.float32)
    y_pred_bin = (y_pred_prob >= threshold).astype(np.float32)
    inter = float((y_gt * y_pred_bin).sum())
    union = float(((y_gt + y_pred_bin) > 0).sum())
    jaccard = inter / union if union > 0 else 0.0
    tp = inter
    fp = float((y_pred_bin * (1 - y_gt)).sum())
    fn = float(((1 - y_pred_bin) * y_gt).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    if 0 < y_gt.sum() < len(y_gt):
        pr, rec, _ = precision_recall_curve(y_gt, y_pred_prob)
        prauc = float(auc(rec, pr))
    else:
        prauc = 0.0
    return jaccard, precision, recall, f1, prauc


def ddi_rate_score(ddi_A, pred_bin):
    """Return the fraction of predicted medication pairs with a known interaction."""
    idx = np.nonzero(pred_bin)[0]
    if len(idx) < 2:
        return 0.0
    pairs = len(idx) * (len(idx) - 1) / 2.0
    ddi_cnt = 0.0
    for i, a in enumerate(idx):
        for b in idx[i + 1 :]:
            if ddi_A[a, b] > 0:
                ddi_cnt += 1.0
    return ddi_cnt / pairs
