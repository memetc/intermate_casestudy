import requests
import numpy as np
import textstat
from io import BytesIO
from PIL import Image
from typing import Dict
import torch

# Import constants
from config import  FEATURE_ORDER

# Import the Model Manager logic and the initialized components
from model_manager import ModelManager
from feature_extractor import FeatureExtractor
from normalizer import FeatureNormalizer
from gpt_integration import generate_gpt_explanation    


# --- INITIALIZATION ---
(CLIP_MODEL, CLIP_PROCESSOR, DEVICE, VADER_ANALYZER, COMMON_WORDS, SKLEARN_MODEL, IS_TRAINED) = \
    ModelManager.setup_multimodal_components(enable_training=False) # Set to True to train


# --- SCORING AND INTEGRATION FUNCTION (SLIGHTLY MODIFIED) ---

async def run_multi_modal_analysis(text: str, image_url: str):
    """
    The main integration function: extracts, normalizes, scores, and generates CI.
    """
    # 1. Feature Extraction 
    text_features = FeatureExtractor.get_text_features(
        text, VADER_ANALYZER, COMMON_WORDS
    )
    image_features = FeatureExtractor.get_image_features(
        image_url, text, CLIP_MODEL, CLIP_PROCESSOR, DEVICE
    )
    raw_features = {**text_features, **image_features}
    normalized_features = FeatureNormalizer.normalize_features(raw_features)

    # 2. SKLEARN PREDICTION
    X = np.array([
        normalized_features[f] for f in FEATURE_ORDER
    ]).reshape(1, -1) 
    
    raw_prediction = SKLEARN_MODEL.predict(X)[0]
    engagement_score = round(raw_prediction * 100.0, 2)
    
    # 3. Confidence Interval (CI) - Use learned coefficients if trained
    # Use the coefficients currently loaded in the model for the uncertainty calculation
    current_clip_weight = SKLEARN_MODEL.coef_[FEATURE_ORDER.index("clip_alignment_score_norm")]
    current_sentiment_weight = SKLEARN_MODEL.coef_[FEATURE_ORDER.index("sentiment_compound_score_norm")]

    CLIP_SENTIMENT_WEIGHT = current_clip_weight + current_sentiment_weight 
    
    # Scale the uncertainty based on the *current* model's reliance on these features
    uncertainty_delta = CLIP_SENTIMENT_WEIGHT * 0.15 * 100 
    
    lower_bound = round(max(0, engagement_score - uncertainty_delta), 2)
    upper_bound = round(min(100, engagement_score + uncertainty_delta), 2)
    confidence_interval = [lower_bound, upper_bound]
    

    # 4. Explanation Generation
    model_state = "Trained" if IS_TRAINED else "Fixed"

    print("SKLEARN_MODEL.coef_ (WEIGHTS)", SKLEARN_MODEL.coef_)
    print("IS_TRAINED:", IS_TRAINED)
    print("model_state:", model_state)

    current_weights_dict = dict(zip(FEATURE_ORDER, SKLEARN_MODEL.coef_))

    # Await the asynchronous GPT call
    explanation = await generate_gpt_explanation(
        raw_features=raw_features,
        normalized_features=normalized_features,
        score=engagement_score,
        weights=current_weights_dict,  # Pass the current weights
        model_state=model_state
    )


    # explanation = (
    #     f"**Model State: {model_state}** (Weights: CLIP={current_clip_weight:.2f}, Sent={current_sentiment_weight:.2f}). "
    #     f"The post scored highly on **Text-Image Alignment (CLIP: {raw_features['clip_alignment_score']:.2f})** "
    #     f"and **Positive Sentiment ({raw_features['sentiment_compound_score']:.2f})**. "
    #     f"These two multimodal factors contributed {CLIP_SENTIMENT_WEIGHT*100:.1f}% of the weighted score. "
    #     f"Readability was rated as grade {raw_features['readability_grade']:.1f} ({round(normalized_features['readability_grade_norm']*100)}% ideal). "
    #     "A strong alignment score (close to 1.0) is the most significant indicator for engagement."
    # )

    return engagement_score, confidence_interval, raw_features, explanation