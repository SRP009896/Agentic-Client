import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY", "sk-7CSWe-Fy2uQkk4M0jilFdQ")
API_BASE_URL = os.getenv("API_BASE", "http://deepseek.llm.ctripcorp.com")
MODEL_NAME = os.getenv("MODEL_NAME", "ali_deepseek-v3")
STREAM = eval(os.getenv("STREAM", 'False'))

# Path Configuration
# Default to values compatible with running from Project Root
RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", "postloandialogueseriesmodeling/dataset/src_data.csv")
POST_TRAINING_DIR = os.getenv("POST_TRAINING_DIR", "post_training")

def get_raw_data_path():
    """Return absolute path to source data csv."""
    # If running from scripts/, we might need to adjust, but assuming Project Root execution:
    # return os.path.abspath(RAW_DATA_PATH)
    return RAW_DATA_PATH

def get_output_path(filename):
    """Return absolute path for a file in the post_training directory."""
    return os.path.abspath(os.path.join(POST_TRAINING_DIR, filename))


def generate_response(prompt: str, model: str = MODEL_NAME, temperature: float = 0.7, stream = STREAM) -> str:
    """
    Call DeepSeek API to generate response.
    """
    # Unset proxy to avoid connection issues
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)
    os.environ.pop("HTTP_PROXY", None)
    os.environ.pop("HTTPS_PROXY", None)

    if not API_KEY:
        return "Error: API_KEY environment variable not set."
        return "Error: API_KEY environment variable not set."

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
        # "Authorization": f"{API_KEY}"
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": stream
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/completions", 
            headers=headers, 
            json=payload,
            proxies={"http": None, "https": None}
        )
        response.raise_for_status()
        if stream:
            full_content = ""
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        data = line[6:]
                        if data != '[DONE]':  # 忽略结束标记
                            try:
                                chunk = json.loads(data)
                                delta = chunk['choices'][0]['delta']
                                if 'content' in delta:
                                    full_content += delta['content']
                            except json.JSONDecodeError:
                                continue
            return full_content
        else:
            data = response.json()
            return data['choices'][0]['message']['content']
    except Exception as e:
        print(f"API Call Error: {e}")
        return ""
