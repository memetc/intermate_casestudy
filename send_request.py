import requests
import json

API_URL = "http://127.0.0.1:8000/analyze-post"

payload = {
  "text": "Starting the day with a focused, minimal mindset. Simple tools are often the most effective for deep work.",
  "image_url": "https://picsum.photos/id/1050/600/400.jpg"
}

# payload = {
#   "text": "Starting the day with a focused, minimal mindset. Simple tools are often the most effective for deep work.",
#   "image_url": "this-is-definitely-not-a-valid-url"
# }



try:
    # Send the POST request with the JSON payload
    response = requests.post(API_URL, json=payload)
    response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)

    result = response.json()
    # print(result)
    print("\n✅ API Request Successful:")
    print("-" * 30)
    print(f"Engagement Score: {result['engagement_prediction_score']:.2f}")
    print(f"Confidence Interval: {result['confidence_interval']}")
    print(f"Raw Features: {result['raw_features']}")
    print(f"Explanation: {result['explanation']}")

except requests.exceptions.RequestException as e:
    print(f"\n❌ API Request Failed.")
    print(f"Error: {e}")

    if e.response is not None:
        print(f"Server Response: {e.response.text}")