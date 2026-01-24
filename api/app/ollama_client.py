"""Simple Ollama Cloud client wrapper for FaceDia.

Uses the Ollama HTTP API to call cloud models (gemma3:4b-cloud, gpt-oss:20b-cloud).
Configuration via environment variables:
- OLLAMA_API_KEY: API key for Ollama Cloud (Bearer)
- OLLAMA_API_BASE: Base URL for Ollama API (default: https://api.ollama.com)
- OLLAMA_MODEL: Model to use (default: gemma3:4b-cloud)
- OLLAMA_TIMEOUT: Request timeout seconds (default: 30)

This client returns the raw generated text. The caller is responsible for extracting
JSON from the model output and applying application-level fallbacks.
"""

import json
import os
import logging
from typing import Optional

import requests

logger = logging.getLogger("ollama")


class OllamaRateLimitError(Exception):
    """Raised when Ollama returns a rate-limit / plan limit / unavailable status."""


class OllamaServiceBusyError(Exception):
    """Raised when Ollama reports the model is loading or temporarily unavailable."""


class OllamaClient:
    def __init__(self,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 timeout: int = 30):
        
        # Simple configuration
        self.base_url = (base_url or os.getenv("OLLAMA_BASE") or "http://localhost:11434").rstrip('/')
        self.model = model or os.getenv("OLLAMA_MODEL", "gemma3:270m-it-qat")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY")
        self.timeout = int(os.getenv("OLLAMA_TIMEOUT", str(timeout)))
        
        # Requests session
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        self.session.headers.update({"Content-Type": "application/json"})

        self.max_retries = int(os.getenv("OLLAMA_MAX_RETRIES", "3"))
        self.backoff = float(os.getenv("OLLAMA_RETRY_BACKOFF", "1.0"))

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """
        Send a request to Ollama.
        """
        # User requested direct prompt usage without chat history compexity
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "num_predict": max_tokens
            }
        }
        
        url = f"{self.base_url}/api/chat"
        
        import time
        last_error = None
        
        for attempt in range(max(1, self.max_retries)):
            try:
                resp = self.session.post(url, json=payload, timeout=self.timeout)
                
                # Handle rate limits / service busy
                if resp.status_code in (429, 503):
                    if attempt < self.max_retries - 1:
                        time.sleep(self.backoff * (2 ** attempt))
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                
                data = resp.json()
                
                # /api/chat response format
                if "message" in data and "content" in data["message"]:
                    return data["message"]["content"]
                    
                # Fallback
                return json.dumps(data)
                
            except Exception as e:
                last_error = e
                logger.warning(f"Ollama attempt {attempt+1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (2 ** attempt))

        raise OllamaServiceBusyError(f"Failed after retries. Last error: {last_error}")