from __future__ import annotations

from typing import Iterable, List

import google.generativeai as genai

from .config import configure_genai, get_embedding_model_name


def embed_texts(texts: Iterable[str]) -> List[List[float]]:
    """Return one embedding vector per input string using Google embeddings.

    Uses the model configured by GEMINI_EMBEDDING_MODEL or defaults to 'text-embedding-004'.
    """
    configure_genai()
    model = get_embedding_model_name()
    # google-generativeai batch API: genai.embed_content for single; genai.embed_contents for batch
    # We'll use embed_content in a loop for simplicity and reliability.
    out: List[List[float]] = []
    for t in texts:
        resp = genai.embed_content(model=model, content=t)
        out.append(resp["embedding"])  # type: ignore[index]
    return out
