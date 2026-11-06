"""
Evaluation metrics for ENT endoscopic image classification.
"""
from typing import Dict, List, Union
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    num_classes: int
) -> Dict[str, float]:
    """
    Computes macro-F1 and overall accuracy.
    Zero division is treated conservatively (f1=0.0).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    return {
        "macro_f1": macro_f1,
        "accuracy": acc
    }

