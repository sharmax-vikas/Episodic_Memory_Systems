from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .embeddings import embed_texts
from .storage import Episode, EpisodeStore


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class RetrievedEpisode:
    episode: Episode
    score: float


class Retriever:
    def __init__(self, store: EpisodeStore) -> None:
        self.store = store

    def ensure_embeddings(self, episodes: Sequence[Episode]) -> None:
        """Ensure each episode has an embedding; uses input+output text as the content."""
        to_embed: List[Tuple[int, str]] = []
        with_emb = {eid for (eid, _) in self.store.get_embeddings()}
        for ep in episodes:
            if ep.id not in with_emb:
                content = ep.input_text + ("\n\n" + ep.output_text if ep.output_text else "")
                to_embed.append((ep.id, content))
        if to_embed:
            vectors = embed_texts([c for (_, c) in to_embed])
            for (eid, _), vec in zip(to_embed, vectors):
                self.store.update_embedding(eid, vec)

    def search(self, query: str, top_k: int = 5, min_similarity: float = 0.3) -> List[RetrievedEpisode]:
        """Return top_k most similar episodes to the query."""
        episodes_with_emb = self.store.all_with_embeddings()
        episodes = [ep for (ep, _) in episodes_with_emb]
        self.ensure_embeddings(episodes)

        # get embeddings again after ensuring
        id_to_vec = {eid: vec for (eid, vec) in self.store.get_embeddings()}
        q_vec = np.array(embed_texts([query])[0], dtype=float)

        scored: List[RetrievedEpisode] = []
        for ep, _ in episodes_with_emb:
            vec = id_to_vec.get(ep.id)
            if not vec:
                continue
            score = _cosine_similarity(np.array(vec, dtype=float), q_vec)
            if score >= min_similarity:
                scored.append(RetrievedEpisode(episode=ep, score=score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
