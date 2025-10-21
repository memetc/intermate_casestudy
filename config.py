import numpy as np
from typing import Dict

# --- GENERAL CONSTANTS ---
READABILITY_IDEAL = 7.0
READABILITY_PENALTY_RANGE = 7.0  # Used in normalization (14.0 - 7.0 = 7.0)
ASPECT_IDEAL = 1.0
ASPECT_TOLERANCE = 0.5
MAX_KEYWORDS = 15.0

# --- WEIGHTS AND FEATURE CONFIG ---
WEIGHTS: Dict[str, float] = {
    "clip_alignment_score_norm": 0.40,
    "sentiment_compound_score_norm": 0.30,
    "readability_grade_norm": 0.15,
    "keyword_count_norm": 0.10,
    "image_aspect_ratio_norm": 0.05
}

FEATURE_ORDER = list(WEIGHTS.keys())
FIXED_COEFFICIENTS = np.array([WEIGHTS[f] for f in FEATURE_ORDER])


# --- MOCK TRAINING DATA ---
MOCK_TRAINING_DATA = {
    'X': np.array([
        [0.90, 0.80, 0.95, 0.80, 0.90],
        [0.40, 0.20, 0.50, 0.30, 0.70],
        [0.85, 0.70, 0.80, 0.90, 0.85],
        [0.60, 0.90, 0.30, 0.70, 0.90],
        [0.99, 0.10, 0.99, 0.10, 0.10]
    ]),
    'y': np.array([0.85, 0.30, 0.92, 0.60, 0.55])
}