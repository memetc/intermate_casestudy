import openai
import os
import torch
import asyncio

from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor

# Initialize the OpenAI client globally (will pick up key from environment)
try:
    OPENAI_CLIENT = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
except Exception as e:
    print(f"Warning: OpenAI client initialization failed. {e}")
    OPENAI_CLIENT = None

# Use a ThreadPoolExecutor for blocking synchronous calls in an async FastAPI environment
# Max workers = number of concurrent requests you want to support for GPT calls
executor = ThreadPoolExecutor(max_workers=5)


def generate_gpt_explanation_sync(raw_features: Dict[str, float], normalized_features: Dict[str, float], score: float, weights: Dict[str, float], model_state: str) -> str:
    """
    (Synchronous) Calls the OpenAI API to generate a human-readable explanation 
    based on the input features and final prediction, using a complex system prompt.
    """
    if not OPENAI_CLIENT:
        return "ERROR: OpenAI service not available for generating advanced explanation."

    # --- 1. Construct the Detailed Prompt ---
    
    # Structure the data to give GPT all necessary inputs for complex reasoning
    feature_data = []
    
    for k_norm, weight in weights.items():
        # Map normalized key back to raw key
        k_raw = k_norm.replace('_norm', '')
        
        # Determine the raw value for CLIP and Sentiment (which are already in raw_features)
        raw_value = raw_features.get(k_raw)
        
        # Special handling for Readability Grade (better context than just the normalized score)
        if k_raw == 'readability_grade':
            raw_value = raw_features.get(k_raw)
        
        feature_data.append({
            "Feature": k_raw.replace('_', ' ').title(),
            "Raw_Value": raw_value,
            "Normalized_Input": normalized_features.get(k_norm),
            "Weight_Contribution": weight * normalized_features.get(k_norm)
        })

    # Format the data into a readable list for the LLM
    feature_analysis = "\n".join([
        f"- {item['Feature']} (W={weights.get(k_norm, 0):.2f}): Raw={item['Raw_Value']:.2f}, Normalized={item['Normalized_Input']:.2f}, Contribution={item['Weight_Contribution']:.3f}"
        for item, k_norm in zip(feature_data, weights.keys())
    ])
    
    # Combine the system and user prompts
    system_prompt = f"""
    You are a highly experienced and meticulous **Multimodal Content Strategy Consultant** for top-tier influencers. Your goal is to analyze quantitative data from a fixed-coefficient linear model and generate a sophisticated, actionable explanation (max 100 words).

    **Reasoning Rules:**
    1.  **Analyze Contribution:** Identify the 1-2 features with the highest weighted contribution to the final score.
    2.  **Evaluate Raw Scores:** For each feature, evaluate the raw score against its ideal range/value (e.g., CLIP score near 1.0 is excellent; Readability Grade near 7.0 is excellent).
    3.  **Identify Conflicts/Gaps:** Note any counter-intuitive results (e.g., High Sentiment but Poor Aspect Ratio) or large penalties.
    4.  **Tone & Format:** Maintain a professional, expert, and engaging tone. Use **bold markdown** for key metrics and score judgments. The explanation MUST be 100 words or less.
    """
    
    user_prompt = f"""
    **Model State:** {model_state}
    **Final Engagement Score:** {score:.2f} / 100
    
    **Feature Analysis (Raw Score, Normalized Input, Weight, and Contribution):**
    {feature_analysis}
    
    ---
    
    **TASK:** Write the explanation using bold markdown for emphasis (e.g., **high**). Start directly with the analysis.
    """
    
    # --- 2. Call the OpenAI API (Blocking Call) ---
    try:
        response = OPENAI_CLIENT.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.4,
            max_tokens=150
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"GPT Explanation Failed (API Error): {e}"

# --- ASYNC Wrapper for the FastAPI endpoint ---
async def generate_gpt_explanation(raw_features: Dict[str, float], normalized_features: Dict[str, float], score: float, weights: Dict[str, float], model_state: str) -> str:
    """Asynchronously runs the synchronous GPT call using asyncio's executor."""
    
    # Get the currently running event loop
    loop = asyncio.get_event_loop()
    
    # Use run_in_executor to execute the synchronous function in the thread pool (executor)
    # This prevents the blocking GPT API call from freezing the main async loop.
    return await loop.run_in_executor(
        executor, 
        generate_gpt_explanation_sync, 
        raw_features, normalized_features, score, weights, model_state
    )