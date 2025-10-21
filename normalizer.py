from typing import Dict
from config import (
    READABILITY_IDEAL, READABILITY_PENALTY_RANGE, 
    ASPECT_IDEAL, ASPECT_TOLERANCE, MAX_KEYWORDS
)

class FeatureNormalizer:
    """
    Manages all feature normalization methods. Converts raw feature values 
    to a standardized [0, 1] range based on predefined business logic/ideals.
    """
    
    @staticmethod
    def normalize_features(raw_features: Dict[str, float]) -> Dict[str, float]:
        """
        Applies normalization logic to all raw feature values.

        Args:
            raw_features: Dictionary of unnormalized features (e.g., clip_alignment_score, readability_grade).

        Returns:
            Dictionary of normalized features (e.g., clip_alignment_score_norm), all in [0, 1].
        """

        # 1. Scores in [-1, 1] (CLIP, Sentiment) -> [0, 1]
        # Shifts the range to be positive and scales it.
        clip_norm = (raw_features['clip_alignment_score'] + 1.0) / 2.0
        sentiment_norm = (raw_features['sentiment_compound_score'] + 1.0) / 2.0
        
        # 2. Readability Normalization (Penalty for deviation from ideal)
        # 1.0 is max ideal score (Grade 7.0). Score drops as deviation increases.
        grade_deviation = abs(raw_features['readability_grade'] - READABILITY_IDEAL)
        readability_norm = 1.0 - min(grade_deviation / READABILITY_PENALTY_RANGE, 1.0)
        
        # 3. Keyword Count Normalization (Clipping at MAX_KEYWORDS)
        # Prevents excessive keyword counts from over-contributing.
        keyword_norm = min(raw_features['keyword_count'] / MAX_KEYWORDS, 1.0)
        
        # 4. Aspect Ratio Normalization (Penalty for non-square ratio)
        # Penalizes ratios deviating from the ideal 1.0 (square).
        aspect_deviation = abs(raw_features['image_aspect_ratio'] - ASPECT_IDEAL)
        aspect_norm = 1.0 - min(aspect_deviation / ASPECT_TOLERANCE, 1.0)

        return {
            "clip_alignment_score_norm": clip_norm,
            "sentiment_compound_score_norm": sentiment_norm,
            "readability_grade_norm": readability_norm,
            "keyword_count_norm": keyword_norm,
            "image_aspect_ratio_norm": aspect_norm
        }