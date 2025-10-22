# Episodic Memory Systems

A lightweight system to:

1. Store interaction episodes with timestamps
2. Learn from past successes and failures
3. Recognize patterns across episodes (via embeddings + similarity)
4. Use experience replay to improve learning over time

It integrates with Google's Gemini (using model `gemini-2.5-flash`) and supports embeddings (`text-embedding-004`). API key is read from `.env` (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).

## Quick start

- Ensure you have a `.env` in the project root with your Gemini API key, e.g.:

```env
GEMINI_API_KEY=your_api_key_here
```

- Create the environment and install deps with uv:

```powershell
uv venv .venv
uv sync
```

- Try the CLI:

```powershell
uv run python scripts/main.py --help
```

## Streamlit UI

Run the Streamlit app to test the system interactively:

```powershell
uv run streamlit run app/streamlit_app.py
```

- Ask tab: enter a question, see retrieved episodes and latest lessons, generate an answer, and save the episode. Use buttons to mark success/failure.
- Learn tab: summarize lessons from the last N episodes and store them.
- Replay tab: sample a batch for experience replay (failures or mixed).

## Notes

- Episodes and embeddings are stored in `data/episodes.db` (SQLite).
- Embeddings use `text-embedding-004`; generation uses `gemini-2.5-flash`.
- You can change model names in `src/episodic_memory/config.py`.
