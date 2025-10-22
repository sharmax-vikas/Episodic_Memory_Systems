from __future__ import annotations

from typing import List, Optional

from .config import get_generation_model
from .storage import EpisodeStore, Episode


class Learner:
    def __init__(self, store: EpisodeStore) -> None:
        self.store = store

    def summarize_lessons(self, last_n: int = 50) -> str:
        recent = self.store.get_recent(limit=last_n)
        # Build a compact prompt describing successes/failures
        bullets: List[str] = []
        for ep in reversed(recent):  # oldest to newest for narrative flow
            status = (
                "SUCCESS" if ep.success is True else "FAILURE" if ep.success is False else "UNKNOWN"
            )
            bullets.append(f"- [{status}] {ep.input_text.strip()[:180]}")
        prompt = (
            "You are an analytical assistant.") + (
            "\nSummarize lessons from the following episodes, focusing on what worked (successes) and what to avoid (failures)." \
            " Provide 5-10 concise, actionable bullet points. Avoid referencing specific users, timestamps, or IDs." \
            "\n\nEpisodes:\n" + "\n".join(bullets)
        )
        model = get_generation_model()
        resp = model.generate_content(prompt)
        text = resp.text or "(no lessons generated)"
        self.store.add_lessons(text)
        return text

    def latest_lessons(self) -> Optional[str]:
        return self.store.latest_lessons()
