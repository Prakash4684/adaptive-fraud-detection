"""
Predictive and operational evaluation metrics for the
adaptive credit card fraud detection system.

Includes classification metrics, ranking metrics
and delayed-label operational evaluation.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# Classification evaluation function
def evaluate_model(y_true, y_scores, threshold=0.5): # Function parameters

    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    assert y_true.ndim == y_scores.ndim == 1
    assert len(y_true) == len(y_scores) > 0
    assert np.isin(y_true, [0, 1]).all()
    assert np.isfinite(y_scores).all()
    assert 0 <= threshold <= 1

    # Conversion scores into classifications
    y_pred = (y_scores >= threshold).astype(int)

    # Extract confusion matrix
    tn, fp, fn, tp = confusion_matrix( 
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    both_classes_present = np.unique(y_true).size == 2

    results = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred, zero_division=0 # Deal with undefined metrics
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "average_precision": (
            average_precision_score(y_true, y_scores)
            if both_classes_present else np.nan
        ),

        "roc_auc": (
            roc_auc_score(y_true, y_scores)
            if both_classes_present else np.nan
        ),

        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }

    return results

# Ranking evaluation function

def precision_at_k(y_true, y_scores, k=100):

    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    assert y_true.ndim == y_scores.ndim == 1
    assert len(y_true) == len(y_scores) > 0
    assert np.isin(y_true, [0, 1]).all()
    assert np.isfinite(y_scores).all()
    assert isinstance(k, (int, np.integer)) and k > 0

    effective_k = min(k, len(y_true))

    ranked_indices = np.argsort(
        -y_scores,
        kind="stable"
    )

    top_k_indices = ranked_indices[:effective_k]

    top_k_labels = y_true[top_k_indices]

    return float(top_k_labels.mean())


# Daily operational evaluation function
def daily_precision_at_k(predictions_df, evaluation_time, k=100): # Parameters

    assert isinstance(k, (int, np.integer)) and k > 0

    evaluation_time = pd.Timestamp(evaluation_time)

    daily_df = predictions_df.copy()

    daily_df["DATE"] = daily_df["TX_DATETIME"].dt.normalize() # Extract transaction date

    daily_df = daily_df.sort_values( # Establish consistent ordering
        ["TX_DATETIME", "TRANSACTION_ID"]
    )

    results = []

    for date, group in daily_df.groupby("DATE"): # Group transactions by day

        # Ensure the transaction day has ended
        if date + pd.Timedelta(days=1) > evaluation_time:
            continue

        # Skip days with unavailable fraud labels
        if not (
            group["LABEL_AVAILABLE_AT"] <= evaluation_time # Prevent premature evaluation
        ).all():
            continue

        daily_precision = precision_at_k( # Reuse existing function
            group["TX_FRAUD"],
            group["FRAUD_SCORE"],
            k=k
        )

        results.append({
            "date": date,
            "transactions": len(group),
            "investigations": min(k, len(group)),
            "precision_at_k": daily_precision
        })

    return pd.DataFrame(
        results,
        columns=[
            "date",
            "transactions",
            "investigations",
            "precision_at_k"
        ]
    )