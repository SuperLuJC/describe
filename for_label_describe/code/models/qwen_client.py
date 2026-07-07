import base64
import time
from pathlib import Path
from typing import Optional

import requests

from .base import BaseLVLMClient


class QwenClient(BaseLVLMClient):
    def __init__(self, api_key: str, endpoint: str, model_name: str,
                 max_tokens: int = 500, temperature: float = 0.1,
                 timeout: int = 60, max_retries: int = 3,
                 retry_delay: float = 2.0):
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _get_image_mime(self, image_path: str) -> str:
        ext = Path(image_path).suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp",
                    ".bmp": "image/bmp"}
        return mime_map.get(ext, "image/jpeg")

    def describe(self, image_path: str, prompt: str,
                 system_prompt: Optional[str] = None) -> str:
        b64 = self._encode_image(image_path)
        mime = self._get_image_mime(image_path)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        })

        body = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.endpoint}/chat/completions",
                    json=body, headers=headers,
                    timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2 ** attempt))

        raise RuntimeError(
            f"Qwen API failed after {self.max_retries + 1} attempts: {last_error}")

    def validate_connection(self) -> bool:
        try:
            resp = requests.get(
                f"{self.endpoint}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10)
            return resp.status_code == 200
        except requests.exceptions.RequestException:
            return False
