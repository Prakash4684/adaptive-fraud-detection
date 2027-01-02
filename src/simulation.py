"""
Controlled drift simulation utilities for the
adaptive credit card fraud detection system.

Provides functions for introducing controlled
distribution changes during simulated deployment.
"""

import numpy as np
import pandas as pd

from .configuration import load_config


# Calculate gradual drift intensity at a given timestamp

def calculate_drift_intensity(
    current_time,
    drift_start=None,
    duration_days=None,
    config=None
):

    if config is None:
        config = load_config()

    drift_config = config["controlled_drift"]

    # Retrieve default experimental settings

    if drift_start is None:
        drift_start = drift_config["primary_start"]

    if duration_days is None:
        duration_days = drift_config["gradual_duration_days"]

    # Convert inputs into timestamps

    current_time = pd.Timestamp(current_time)

    drift_start = pd.Timestamp(drift_start)

    assert duration_days > 0

    # Calculate elapsed time in days

    elapsed_days = (
        current_time - drift_start
    ).total_seconds() / 86400

    # Restrict drift intensity to between zero and one

    intensity = np.clip(
        elapsed_days / duration_days,
        0,
        1
    )

    return float(intensity)