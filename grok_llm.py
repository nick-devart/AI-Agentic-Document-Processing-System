import os
import base64
import requests
from dotenv import load_dotenv
from typing import Optional, List

try:
    from langchain_core.language_models.llms import LLM
except ImportError:
    from langchain.llms.base import LLM

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
TEXT_MODEL = "llama-3.3-70b-versatile"


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_groq_vision(image_path: str, prompt: str) -> str:
    """Call Groq vision model with an image + prompt."""
    b64 = encode_image_to_base64(image_path)
    ext = image_path.lower().split(".")[-1]
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                ]
            }
        ],
        "temperature": 0.2,
        "max_tokens": 1024
    }
    resp = requests.post(GROQ_API_URL, headers=headers, json=payload)
    if not resp.ok:
        raise RuntimeError(f"Groq vision API error {resp.status_code}: {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]


def call_groq_text(prompt: str) -> str:
    """Call Groq text model."""
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": TEXT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 2048
    }
    resp = requests.post(GROQ_API_URL, headers=headers, json=payload)
    if not resp.ok:
        raise RuntimeError(f"Groq text API error {resp.status_code}: {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]


class GrokLLM(LLM):
    """Wrapper for CrewAI compatibility (text-only tasks)."""

    @property
    def _llm_type(self):
        return "groq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        return call_groq_text(prompt)
