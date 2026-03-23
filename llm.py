import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:1.5b"   # SAFE FOR LOW RAM

def query_llm(prompt):
    print("📡 Querying Ollama...")
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        print("📥 Raw response status:", response.status_code)
        data = response.json()
        print("📥 Raw JSON:", data)

        if "response" in data:
            return data["response"]

        if "error" in data:
            return f"Ollama error: {data['error']}"

        return "Unknown LLM response format"

    except Exception as e:
        return f"LLM Exception: {str(e)}"
