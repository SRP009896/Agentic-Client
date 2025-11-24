import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-7CSWe-Fy2uQkk4M0jilFdQ")
API_BASE_URL = os.getenv("DEEPSEEK_API_BASE", "http://deepseek.llm.ctripcorp.com")

def generate_response(prompt: str, model: str = "ali_deepseek-v3", temperature: float = 0.7) -> str:
    """
    Call DeepSeek API to generate response.
    """
    # Unset proxy to avoid connection issues
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)
    os.environ.pop("HTTP_PROXY", None)
    os.environ.pop("HTTPS_PROXY", None)

    if not API_KEY:
        return "Error: DEEPSEEK_API_KEY environment variable not set."

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/completions", 
            headers=headers, 
            json=payload,
            proxies={"http": None, "https": None}
        )
        response.raise_for_status()
        data = response.json()
        return data['choices'][0]['message']['content']
    except Exception as e:
        print(f"API Call Error: {e}")
        return ""
