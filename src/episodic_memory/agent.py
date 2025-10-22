from __future__ import annotations

from typing import List, Optional

from .config import get_generation_model
from .retrieval import Retriever
from .storage import EpisodeStore


SYSTEM_PROMPT = (
    "You are a helpful assistant that uses prior episodes and lessons to improve answers. "
    "Prefer strategies that previously led to SUCCESS and avoid patterns tied to FAILURE. "
    "Cite relevant prior episodes concisely if helpful."
)


class EpisodicAgent:
    def __init__(self, store: EpisodeStore, retriever: Retriever) -> None:
        self.store = store
        self.retriever = retriever
        self.model = get_generation_model()

    def respond(self, query: str, top_k: int = 5) -> str:
        retrieved = self.retriever.search(query, top_k=top_k)
        lessons = self.store.latest_lessons()
        context_lines: List[str] = []
        if retrieved:
            context_lines.append("Relevant prior episodes:")
            for r in retrieved:
                status = (
                    "SUCCESS" if r.episode.success is True else "FAILURE" if r.episode.success is False else "UNKNOWN"
                )
                context_lines.append(f"- [{status}] {r.episode.input_text.strip()[:160]} (score={r.score:.2f})")
        if lessons:
            context_lines.append("\nLessons learned:")
            context_lines.append(lessons)
        context = "\n".join(context_lines) if context_lines else "(No prior context)"

        prompt = (
            f"System:\n{SYSTEM_PROMPT}\n\n" 
            f"Context:\n{context}\n\n" 
            f"User query:\n{query}\n\n"
            f"Respond clearly and concisely, applying lessons and relevant episodes."
        )
        resp = self.model.generate_content(prompt)
        return resp.text or "(no response)"

    def save_episode(self, input_text: str, output_text: str, success: Optional[bool]) -> int:
        # For embedding, we consider combined text
        content = input_text + ("\n\n" + output_text if output_text else "")
        # Save without embedding first; retriever ensures embeddings as needed
        return self.store.add_episode(input_text=input_text, output_text=output_text, success=success)
