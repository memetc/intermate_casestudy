
import requests
import numpy as np
import textstat
from io import BytesIO
from PIL import Image
from typing import Dict
import torch
import re 

class FeatureExtractor:
    """
    A modular class responsible for extracting all raw features 
    from text and images using initialized pre-trained models.
    """
    # ... (get_text_features remains unchanged) ...
    
    @staticmethod
    def get_text_features(text: str, VADER_ANALYZER, COMMON_WORDS) -> Dict[str, float]:
        """
        Extracts sentiment, readability, and keyword count with defensive error handling.
        """
        try:
            # 1. Sentiment Score
            sentiment_scores = VADER_ANALYZER.polarity_scores(text)
            sentiment_compound_score = sentiment_scores['compound']
            
            # 2. Readability Metrics
            readability_grade = textstat.flesch_kincaid_grade(text)
            
            # 3. Keyword Extraction 
            clean_text = re.sub(r'[^\w\s]', '', text) # Replaces non-word/non-space characters with nothing
            words = clean_text.lower().split()
            filtered_keywords = [
                word for word in words 
                if word not in COMMON_WORDS and len(word) > 1
            ]      
            keyword_count = len(filtered_keywords)
            display_keywords = filtered_keywords[:5]

            
            # Add '...' if there are more than 5 keywords
            if keyword_count > 5:
                display_keywords.append('...')
            
            print("\n--- DEBUG: TEXT EXTRACTION SUCCESS ---")
            print(f"Original Text: '{text[:70]}...'")
            print(f"Extracted Keywords (First 5): {display_keywords}")
            print(f"Final Keyword Count: {keyword_count}")
            print("--------------------------------------\n")
            return {
                "sentiment_compound_score": sentiment_compound_score,
                "readability_grade": float(readability_grade),
                "keyword_count": float(keyword_count)
            }
        
        except Exception as e:
            # --- FAILURE LOG ---
            print("--- FAILURE: TEXT PROCESSING ERROR ---")
            print(f"Text processing failed for input: '{text[:50]}...'")
            print(f"Error Type: {type(e).__name__}")
            print(f"Error Details: {e}")
            print("--------------------------------------\n")
            
            # Return safe values on failure maybe we can set negative values to indicate failure
            return {
                "sentiment_compound_score": 0.0,
                "readability_grade": 0.0, 
                "keyword_count": 0.0
            }

    @staticmethod
    def get_image_features(image_url: str, text: str, CLIP_MODEL, CLIP_PROCESSOR, DEVICE) -> Dict[str, float]:
        """
        Downloads image, extracts basic properties, and calculates CLIP alignment.
        
        CLIP_MODEL, CLIP_PROCESSOR, and DEVICE are passed as dependencies.
        """
        
        # --- DEBUG LOG: START OF PROCESSING ---
        print(f"\n--- DEBUG: IMAGE PROCESSING START ---")
        print(f"Attempting to download: {image_url}")
        
        try:
            # Download Image
            response = requests.get(image_url, stream=True, timeout=10)
            response.raise_for_status()
            
            # Basic Properties
            image_bytes = BytesIO(response.content)
            image = Image.open(image_bytes)
            
            width, height = image.size
            aspect_ratio = width / height if height > 0 else 0.0
            file_size_kb = len(response.content) / 1024
            
            # CLIP Alignment Score
            inputs = CLIP_PROCESSOR(text=[text], images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = CLIP_MODEL(**inputs)
            
            text_embeds = outputs.text_embeds
            image_embeds = outputs.image_embeds
            
            text_embeds /= text_embeds.norm(dim=-1, keepdim=True)
            image_embeds /= image_embeds.norm(dim=-1, keepdim=True)
            
            clip_alignment_score = (text_embeds @ image_embeds.T).item()
            
            # --- SUCCESS LOG ---
            print(f"SUCCESS: Image processed. CLIP Score: {clip_alignment_score:.4f}")
            print(f"Image Size: {width}x{height}, {file_size_kb:.2f} KB")
            print(f"-------------------------------------\n")
            
            return {
                "clip_alignment_score": clip_alignment_score,
                "image_aspect_ratio": aspect_ratio,
                "image_file_size_kb": file_size_kb
            }

        except Exception as e:
            # --- FAILURE LOG (CRUCIAL DEBUGGING STEP) ---
            print("--- FAILURE: IMAGE PROCESSING ERROR ---")
            print(f"URL: {image_url}")
            print(f"Error Type: {type(e).__name__}")
            print(f"Error Details: {e}")
            print(f"-------------------------------------\n")

            # Return values on failure
            return {
                "clip_alignment_score": 0.0,
                "image_aspect_ratio": 0.0,
                "image_file_size_kb": 0.0
            }