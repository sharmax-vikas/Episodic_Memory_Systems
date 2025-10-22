from __future__ import annotations

import random
from typing import List, Literal, Tuple

from .storage import Episode, EpisodeStore


def prioritized_replay(
    store: EpisodeStore,
    batch_size: int = 8,
    mode: Literal["failures", "mixed"] = "mixed",
) -> List[Episode]:
    """Return a small batch of episodes for replay.

    - failures: prioritize failed episodes (if not enough, fill with recent others)
    - mixed: a mix favoring failures but including successes and unknowns
    """
    recent = store.get_recent(limit=200)
    failures = [e for e in recent if e.success is False]
    successes = [e for e in recent if e.success is True]
    unknowns = [e for e in recent if e.success is None]

    out: List[Episode] = []
    if mode == "failures":
        pick = min(batch_size, len(failures))
        out.extend(random.sample(failures, pick) if failures else [])
        if len(out) < batch_size:
            pool = [e for e in recent if e not in out]
            need = batch_size - len(out)
            out.extend(random.sample(pool, min(need, len(pool))) if pool else [])
    else:  # mixed
        weights: List[Tuple[List[Episode], float]] = [
            (failures, 0.6), (successes, 0.3), (unknowns, 0.1)
        ]
        while len(out) < batch_size and any(pool for pool, _ in weights):
            for pool, w in weights:
                if len(out) >= batch_size:
                    break
                if pool and random.random() < w:
                    out.append(pool.pop(random.randrange(len(pool))))
        if len(out) < batch_size:
            pool = [e for e in recent if e not in out]
            need = batch_size - len(out)
            out.extend(random.sample(pool, min(need, len(pool))) if pool else [])

    return out
