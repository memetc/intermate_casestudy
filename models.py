from pydantic import BaseModel, HttpUrl
from typing import List, Dict

# Input Model (for the POST request body)
class PostInput(BaseModel):
    text: str
    image_url: HttpUrl # Ensures the URL is valid

# Response Model (for the structured output)
class AnalysisResult(BaseModel):
    engagement_prediction_score: float # 0-100
    confidence_interval: List[float]   # [lower_bound, upper_bound]
    
    # Detailed data for the explanation
    raw_features: Dict[str, float]
    explanation: str