from __future__ import annotations
import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, confusion_matrix

def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    result = {"ba": float(balanced_accuracy_score(y_true,y_pred)), "kappa": float(cohen_kappa_score(y_true,y_pred)), "f1": float(f1_score(y_true,y_pred,average="binary" if len(np.unique(y_true))==2 else "macro"))}
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
        result.update({"tpr": float(tp/(tp+fn+1e-12)), "fpr": float(fp/(fp+tn+1e-12))})
    return result
