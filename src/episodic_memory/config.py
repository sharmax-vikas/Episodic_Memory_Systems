import os
from typing import Optional
from dotenv import load_dotenv
import google.generativeai as genai

# Load .env if present
load_dotenv()

GEMINI_MODEL_DEFAULT = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL_DEFAULT = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")


def _get_api_key() -> Optional[str]:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return key


def configure_genai(api_key: Optional[str] = None):
    api_key = api_key or _get_api_key()
    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env."
        )
    genai.configure(api_key=api_key)


def get_generation_model(model_name: Optional[str] = None):
    configure_genai()
    return genai.GenerativeModel(model_name or GEMINI_MODEL_DEFAULT)


def get_embedding_model_name() -> str:
    return EMBEDDING_MODEL_DEFAULT
