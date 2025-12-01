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
# Determine Project Root based on utils.py location (assumed to be in <Root>/post_training/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

def get_data_path(path):
    """
    Return absolute path. 
    If path is relative, resolves it against Project Root.
    """
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)

def get_output_path(filename):
    """Return absolute path for a file in the post_training directory."""
    return os.path.join(CURRENT_DIR, filename)

def generate_response(
    prompt: str, 
    model: str = DEFAULT_MODEL, 
    temperature: float = 0.7, 
    stream: bool = DEFAULT_STREAM,
    api_key: str = DEFAULT_API_KEY,
    base_url: str = DEFAULT_API_BASE
) -> str:
    """
    Generic LLM API call.
    """
    # Unset proxy to avoid connection issues
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)
    os.environ.pop("HTTP_PROXY", None)
    os.environ.pop("HTTPS_PROXY", None)

    if not api_key:
        return "Error: API_KEY not provided and not found in environment."

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": stream
    }

    try:
        response = requests.post(
            f"{base_url}/chat/completions", 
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
                        if data != '[DONE]':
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
