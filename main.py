from fastapi import FastAPI
from models import PostInput, AnalysisResult
from analysis_core import run_multi_modal_analysis # Import the core function
import uvicorn

app = FastAPI(title="Multi-Modal Content Analysis API")

@app.post(
    "/analyze-post", 
    response_model=AnalysisResult,
    summary="Predicts influencer post engagement potential."
)
async def analyze_post(post: PostInput):
    """
    Accepts text and a publicly accessible image URL to predict 
    the engagement score (0-100) using a weighted combination of 
    text (sentiment, readability) and image (CLIP alignment, properties) features.
    """
    
    # The core logic is called here
    engagement_score, confidence_interval, raw_features, explanation = await run_multi_modal_analysis(
        post.text, 
        str(post.image_url) # Convert pydantic HttpUrl to string
    )
    
    return AnalysisResult(
        engagement_prediction_score=engagement_score,
        confidence_interval=confidence_interval,
        raw_features=raw_features,
        explanation=explanation
    )

if __name__ == "__main__":
    # Example of how to run the server
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)