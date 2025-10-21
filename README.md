# Multi-Modal Content Analysis API

This project implements a lightweight $\text{FastAPI}$ solution that analyzes influencer posts (text + image $\text{URL}$) using pre-trained models ($\text{CLIP}$ and $\text{VADER}$) to predict engagement potential on a scale of $0$ to $100$.

The core prediction logic uses a **Linear Regression model from $\text{scikit-learn}$ with fixed coefficients** (no training required) and provides a confidence interval heuristically.

-----

## 1\. Project Architecture

The solution uses a highly modular structure to separate concerns, making the code clean and maintainable.

| File | Purpose |
| :--- | :--- |
| `main.py` | Defines the $\text{FastAPI}$ endpoint (`POST /analyze-post`). |
| `analysis_core.py` | Orchestrates feature calls, normalization, and prediction. |
| `model_manager.py` | Initializes all $\text{CLIP/VADER}$ models and the $\text{sklearn}$ predictor. |
| `feature_extractor.py` | Contains methods to extract **raw features** (Sentiment, Readability, CLIP score). |
| `normalizer.py` | Contains the **`FeatureNormalizer`** class to scale features to $[0, 1]$. |
| `config.py` | Holds all constants, weights, and mock training data. |
| `models.py` | $\text{Pydantic}$ schemas for request and structured response. |
| `gpt_integration.py` | Handles asynchronous calls to the OpenAI API for generating explanations. |


-----

## 2\. Setup and Installation

Follow these steps to set up the environment and download necessary resources.

1.  **Create and Activate Virtual Environment:**

    ```bash
    python3 -m venv fresh_env
    source fresh_env/bin/activate
    ```

2.  **Install Dependencies:** Install all pinned libraries from `requirements.txt`.

    ```bash
    pip install -r requirements.txt
    ```

3.  **Download NLTK Data:** Download the $\text{VADER}$ lexicon, which is mandatory for sentiment analysis.

    ```bash
    python3
    >>> import nltk
    >>> nltk.download('vader_lexicon')
    >>> nltk.download('stopwords')
    >>> exit()
    ```

-----

## 3\. Running the API

Start the $\text{Uvicorn}$ server. This command loads and initializes all models (including the large $\text{CLIP}$ model).

```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
uvicorn main:app --reload
```

The API will be available at: `http://127.0.0.1:8000`

-----

## 4\. Testing the Endpoint

The API exposes a single $\text{POST}$ endpoint that accepts a JSON body.

### Endpoint Details

| Method | Path | Input Type |
| :--- | :--- | :--- |
| **POST** | `/analyze-post` | JSON (`PostInput` Pydantic Model) |

### Example Test

Once the server is running, you can test the endpoint by running the provided client script in a separate terminal:

```python
python3 send_request.py
```