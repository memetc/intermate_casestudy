import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from transformers import CLIPProcessor, CLIPModel
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords # ADD THIS IMPORT at the top of model_manager.py
from typing import Tuple

# Import constants from our config file
from config import MOCK_TRAINING_DATA, FIXED_COEFFICIENTS, FEATURE_ORDER

# Global variable to track the model's state (managed internally by this module)
IS_TRAINED = False

class ModelManager:
    """Manages the initialization and training of all multi-modal components."""
    
    @staticmethod
    def train_model_with_data(data: dict) -> LinearRegression:
        """Trains the Linear Regression model using provided data and updates global state."""
        global IS_TRAINED
        
        X_train = data['X']
        y_train = data['y']
        
        # 1. Instantiate and Train the model
        trained_model = LinearRegression(fit_intercept=False)
        trained_model.fit(X_train, y_train)
        
        # 2. Update global state for transparency
        IS_TRAINED = True
        print("\n✅ Model Trained Successfully. Using new coefficients for prediction.")
        print(f"New Learned Coefficients: {trained_model.coef_}")
        
        return trained_model

    @staticmethod
    def setup_multimodal_components(enable_training: bool = False) -> Tuple:
        """Initializes all external models and the core SKLEARN model."""
        
        # --- 1. Load Pre-trained Models ---
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model.to(device)
        vader_analyzer = SentimentIntensityAnalyzer()
        # common_words = set(vader_analyzer.lexicon.keys())
        common_words = set(stopwords.words('english')) # Use official stopwords

        # --- 2. Conditional SKLEARN Setup ---
        if enable_training and len(MOCK_TRAINING_DATA['y']) > 0:
            sklearn_model = ModelManager.train_model_with_data(MOCK_TRAINING_DATA)
        else:
            # Default: Use Fixed Coefficients (No training executed)
            sklearn_model = LinearRegression(fit_intercept=False)
            sklearn_model.coef_ = FIXED_COEFFICIENTS
            sklearn_model.n_features_in_ = len(FEATURE_ORDER)
            sklearn_model.intercept_ = np.array(0.0) # FIX for AttributeError
            print("Model initialized with FIXED coefficients (No training executed).")
        
        # Return all initialized objects
        return clip_model, clip_processor, device, vader_analyzer, common_words, sklearn_model, IS_TRAINED