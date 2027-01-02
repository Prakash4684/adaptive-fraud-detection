"""
Statistical distribution drift monitoring for the
adaptive credit card fraud detection system.

Includes Population Stability Index, the two-sample
Kolmogorov-Smirnov test and drift persistence tracking.
"""

import numpy as np

from scipy.stats import ks_2samp

from .configuration import load_config


# Calculate Population Stability Index

def calculate_psi(
    reference,
    recent,
    n_bins=10,
    epsilon=1e-6
):

    reference = np.asarray(reference, dtype=float)
    recent = np.asarray(recent, dtype=float)

    assert reference.ndim == recent.ndim == 1
    assert len(reference) > 0
    assert len(recent) > 0
    assert np.isfinite(reference).all()
    assert np.isfinite(recent).all()

    assert isinstance(n_bins, (int, np.integer))
    assert n_bins >= 2
    assert epsilon > 0

    # Create bins using the reference distribution

    bin_edges = np.quantile(
        reference,
        np.linspace(0, 1, n_bins + 1)
    )

    bin_edges = np.unique(bin_edges)

    # Handle constant reference distributions

    if len(bin_edges) == 1:

        constant = bin_edges[0]

        reference_proportions = np.array([
            0.0, 1.0, 0.0
        ])

        recent_proportions = np.array([
            (recent < constant).mean(),
            (recent == constant).mean(),
            (recent > constant).mean()
        ])

    else:

        # Include observations outside the reference range

        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        reference_counts, _ = np.histogram(
            reference,
            bins=bin_edges
        )

        recent_counts, _ = np.histogram(
            recent,
            bins=bin_edges
        )

        reference_proportions = (
            reference_counts / len(reference)
        )

        recent_proportions = (
            recent_counts / len(recent)
        )

    # Smooth zero proportions and renormalize

    p = np.maximum(reference_proportions, epsilon)
    q = np.maximum(recent_proportions, epsilon)

    p = p / p.sum()
    q = q / q.sum()

    # Calculate PSI

    psi = np.sum(
        (q - p) * np.log(q / p)
    )

    return float(psi)


# Calculate the two-sample Kolmogorov-Smirnov test

def calculate_ks(reference, recent):

    reference = np.asarray(reference, dtype=float)
    recent = np.asarray(recent, dtype=float)

    assert reference.ndim == recent.ndim == 1

    assert len(reference) > 0
    assert len(recent) > 0

    assert np.isfinite(reference).all()
    assert np.isfinite(recent).all()

    result = ks_2samp(
        reference,
        recent,
        alternative="two-sided",
        method="auto"
    )

    return {
        "ks_statistic": float(result.statistic),
        "p_value": float(result.pvalue)
    }


# Combine PSI and KS distribution monitoring signals

def evaluate_distribution_drift(
    psi_value,
    ks_statistic,
    ks_p_value,
    config=None
):

    if config is None:
        config = load_config()

    psi_config = config["monitoring"]["psi"]

    ks_config = config["monitoring"]["ks"]

    assert np.isfinite(psi_value)
    assert psi_value >= 0

    assert 0 <= ks_statistic <= 1
    assert 0 <= ks_p_value <= 1

    psi_warning = (
        psi_value >= psi_config["warning_threshold"]
    )

    substantial_drift = (
        psi_value >= psi_config["drift_threshold"]
    )

    ks_alert = (
        ks_p_value <= ks_config["alpha"]
        and ks_statistic
        >= ks_config["statistic_threshold"]
    )

    distribution_alert = (
        psi_warning or ks_alert
    )

    return {
        "psi_warning": bool(psi_warning),
        "substantial_drift": bool(substantial_drift),
        "ks_alert": bool(ks_alert),
        "distribution_alert": bool(distribution_alert)
    }


# Track consecutive distribution alerts

def update_drift_streak(
    previous_streak,
    distribution_alert
):

    assert isinstance(
        previous_streak, (int, np.integer)
    )

    assert previous_streak >= 0

    if distribution_alert:

        return previous_streak + 1

    else:

        return 0