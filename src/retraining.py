"""
Adaptive retraining and candidate model management
for the adaptive credit card fraud detection system.

Includes leakage-safe historical data selection,
performance deterioration monitoring, retraining
decision logic and champion-challenger validation.
"""

import numpy as np
import pandas as pd

from .configuration import load_config


# Construct historical candidate training and validation sets

def get_retraining_data(
    data,
    retrain_time,
    config=None
):

    if config is None:
        config = load_config()

    retrain_time = pd.Timestamp(retrain_time)

    label_delay = pd.Timedelta(
        days=config["label_availability"]["delay_days"]
    )

    retraining_config = config["retraining"]

    training_window_days = (
        retraining_config["training_window_days"]
    )

    candidate_validation_days = (
        retraining_config["candidate_validation_days"]
    )

    assert 0 < candidate_validation_days < training_window_days

    eligible_end = retrain_time - label_delay

    window_start = eligible_end - pd.Timedelta(
        days=training_window_days
    )

    validation_start = eligible_end - pd.Timedelta(
        days=candidate_validation_days
    )

    candidate_train_df = data[
        (data["TX_DATETIME"] >= window_start)
        & (data["TX_DATETIME"] < validation_start)
        & (data["LABEL_AVAILABLE_AT"] <= retrain_time)
    ].copy()

    candidate_validation_df = data[
        (data["TX_DATETIME"] >= validation_start)
        & (data["TX_DATETIME"] < eligible_end)
        & (data["LABEL_AVAILABLE_AT"] <= retrain_time)
    ].copy()

    return candidate_train_df, candidate_validation_df


# Calculate relative deterioration in Average Precision

def calculate_performance_drop(reference_ap, recent_ap):

    if not (
        np.isfinite(reference_ap)
        and np.isfinite(recent_ap)
    ):
        return np.nan

    assert 0 <= reference_ap <= 1
    assert 0 <= recent_ap <= 1

    if reference_ap == 0:
        return np.nan

    performance_drop = (
        reference_ap - recent_ap
    ) / reference_ap

    return float(performance_drop)


# Determine whether adaptive retraining should be attempted

def should_retrain(
    substantial_drift,
    consecutive_drift_alerts,
    reference_ap,
    recent_ap,
    recent_fraud_cases,
    current_time,
    last_retrain_time=None,
    config=None
):

    if config is None:
        config = load_config()

    monitoring_config = config["monitoring"]

    performance_config = monitoring_config["performance"]

    retraining_config = config["retraining"]

    current_time = pd.Timestamp(current_time)

    assert consecutive_drift_alerts >= 0
    assert recent_fraud_cases >= 0

    # Evaluate performance deterioration

    relative_drop = calculate_performance_drop(
        reference_ap,
        recent_ap
    )

    performance_available = (
        np.isfinite(relative_drop)
        and recent_fraud_cases
        >= performance_config["min_fraud_cases"]
    )

    performance_alert = (
        performance_available
        and relative_drop
        >= performance_config["ap_drop_threshold"]
    )

    # Evaluate drift persistence

    persistent_drift = (
        consecutive_drift_alerts
        >= monitoring_config["min_consecutive_drift_alerts"]
    )

    # Record possible reasons for retraining

    reasons = []

    if substantial_drift:
        reasons.append(
            "Substantial distribution drift"
        )

    if persistent_drift:
        reasons.append(
            "Persistent distribution drift"
        )

    if performance_alert:
        reasons.append(
            "Performance deterioration"
        )

    # Evaluate cooldown restriction

    if last_retrain_time is None:

        cooldown_complete = True

    else:

        last_retrain_time = pd.Timestamp(
            last_retrain_time
        )

        assert last_retrain_time <= current_time

        cooldown_complete = (
            current_time - last_retrain_time
            >= pd.Timedelta(
                days=retraining_config["cooldown_days"]
            )
        )

    # Make final retraining decision

    retrain = (
        len(reasons) > 0
        and cooldown_complete
    )

    return {
        "retrain": bool(retrain),
        "reasons": reasons,
        "relative_ap_drop": relative_drop,
        "performance_available": bool(
            performance_available
        ),
        "performance_alert": bool(performance_alert),
        "persistent_drift": bool(persistent_drift),
        "cooldown_complete": bool(cooldown_complete)
    }


# Evaluate whether a candidate model should be deployed

def evaluate_candidate_model(
    champion_metrics,
    challenger_metrics,
    validation_fraud_cases,
    config=None
):

    if config is None:
        config = load_config()

    acceptance_config = config["candidate_acceptance"]

    required_metrics = [
        "average_precision",
        "recall",
        "daily_precision_at_k"
    ]

    assert validation_fraud_cases >= 0

    # Check metric availability

    metrics_available = all(
        metric in metrics
        and np.isfinite(metrics[metric])
        for metrics in [
            champion_metrics,
            challenger_metrics
        ]
        for metric in required_metrics
    )

    sufficient_fraud_cases = (
        validation_fraud_cases
        >= acceptance_config["min_validation_fraud_cases"]
    )

    rejection_reasons = []

    if not metrics_available:
        rejection_reasons.append(
            "Required evaluation metrics unavailable"
        )

    if not sufficient_fraud_cases:
        rejection_reasons.append(
            "Insufficient validation fraud cases"
        )

    # Calculate performance differences

    if metrics_available:

        ap_improvement = (
            challenger_metrics["average_precision"]
            - champion_metrics["average_precision"]
        )

        recall_change = (
            challenger_metrics["recall"]
            - champion_metrics["recall"]
        )

        precision_at_k_change = (
            challenger_metrics["daily_precision_at_k"]
            - champion_metrics["daily_precision_at_k"]
        )

        if ap_improvement < acceptance_config["min_ap_improvement"]:
            rejection_reasons.append(
                "Insufficient Average Precision improvement"
            )

        if recall_change < -acceptance_config["max_recall_drop"]:
            rejection_reasons.append(
                "Excessive recall deterioration"
            )

        if precision_at_k_change < -acceptance_config["max_precision_at_k_drop"]:
            rejection_reasons.append(
                "Excessive daily Precision at K deterioration"
            )

    else:

        ap_improvement = np.nan
        recall_change = np.nan
        precision_at_k_change = np.nan

    # Determine whether to accept the candidate

    accept_candidate = len(rejection_reasons) == 0

    return {
        "accept_candidate": accept_candidate,
        "ap_improvement": ap_improvement,
        "recall_change": recall_change,
        "precision_at_k_change": precision_at_k_change,
        "metrics_available": metrics_available,
        "sufficient_fraud_cases": sufficient_fraud_cases,
        "rejection_reasons": rejection_reasons
    }