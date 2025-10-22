from __future__ import annotations

import traceback
from typing import Optional

import streamlit as st

from episodic_memory.agent import EpisodicAgent
from episodic_memory.learning import Learner
from episodic_memory.replay import prioritized_replay
from episodic_memory.retrieval import Retriever
from episodic_memory.storage import EpisodeStore


st.set_page_config(page_title="Episodic Memory Systems", page_icon="🧠", layout="wide")
st.title("Episodic Memory Systems 🧠")
st.caption("Store episodes, learn from outcomes, recognize patterns, and replay experiences.")

# Lazy singletons per session
@st.cache_resource
def get_store() -> EpisodeStore:
    return EpisodeStore()

@st.cache_resource
def get_retriever(_store: EpisodeStore) -> Retriever:
    return Retriever(_store)

@st.cache_resource
def get_agent(_store: EpisodeStore, _retriever: Retriever) -> EpisodicAgent:
    return EpisodicAgent(_store, _retriever)

@st.cache_resource
def get_learner(_store: EpisodeStore) -> Learner:
    return Learner(_store)

store = get_store()
retriever = get_retriever(store)
agent = get_agent(store, retriever)
learner = get_learner(store)

# Session state for last answer and episode id
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "last_episode_id" not in st.session_state:
    st.session_state.last_episode_id = None
if "last_query" not in st.session_state:
    st.session_state.last_query = None


def render_ask_tab():
    st.subheader("Ask with episodic memory")
    query = st.text_area("Your question", value=st.session_state.last_query or "", height=120, placeholder="Ask anything...")
    top_k = st.slider("Top-k similar episodes", min_value=1, max_value=10, value=5)

    col_run, col_feedback = st.columns([2, 1])
    with col_run:
        run = st.button("Generate answer", type="primary")
    with col_feedback:
        mark_success = st.button("Mark last as Success ✅", disabled=st.session_state.last_episode_id is None)
        mark_failure = st.button("Mark last as Failure ❌", disabled=st.session_state.last_episode_id is None)

    if mark_success and st.session_state.last_episode_id:
        store.update_episode_outcome(st.session_state.last_episode_id, True)
        st.success(f"Episode #{st.session_state.last_episode_id} marked SUCCESS")

    if mark_failure and st.session_state.last_episode_id:
        store.update_episode_outcome(st.session_state.last_episode_id, False)
        st.warning(f"Episode #{st.session_state.last_episode_id} marked FAILURE")

    if run:
        if not query.strip():
            st.error("Please enter a question.")
            return
        st.session_state.last_query = query
        try:
            with st.spinner("Retrieving context and generating..."):
                retrieved = retriever.search(query, top_k=top_k)
                lessons = store.latest_lessons()
                # Generate answer via agent (also uses retrieval internally, but we show retrieved here explicitly too)
                answer = agent.respond(query=query, top_k=top_k)
                st.session_state.last_answer = answer
        except Exception as e:
            st.error("Error during generation. Check your API key in .env (GEMINI_API_KEY or GOOGLE_API_KEY).")
            st.exception(e)
            return

        # Show retrieved episodes
        with st.expander("Retrieved episodes", expanded=True):
            if not retrieved:
                st.info("No matching episodes yet.")
            for r in retrieved:
                status = "SUCCESS" if r.episode.success is True else "FAILURE" if r.episode.success is False else "UNKNOWN"
                st.markdown(f"- [{status}] score={r.score:.2f}\n\n> {r.episode.input_text.strip()[:300]}")
                if r.episode.output_text:
                    st.markdown(f"<div style='margin-left:1rem;color:#666'>→ {r.episode.output_text.strip()[:300]}</div>", unsafe_allow_html=True)

        # Show lessons
        with st.expander("Latest lessons", expanded=bool(store.latest_lessons())):
            if lessons:
                st.markdown(lessons)
            else:
                st.info("No lessons yet. Use the Learn tab to generate.")

        # Show answer and save episode
        st.markdown("### Answer")
        st.write(st.session_state.last_answer)
        eid = store.add_episode(input_text=query, output_text=st.session_state.last_answer, success=None)
        st.session_state.last_episode_id = eid
        st.caption(f"Saved episode #{eid}")


def render_learn_tab():
    st.subheader("Learn from recent episodes")
    last_n = st.slider("How many recent episodes to summarize?", 10, 200, 50)
    if st.button("Generate lessons", type="primary"):
        try:
            with st.spinner("Summarizing lessons with Gemini..."):
                text = learner.summarize_lessons(last_n=last_n)
            st.success("Lessons updated.")
            st.markdown(text)
        except Exception as e:
            st.error("Error generating lessons. Check your API key.")
            st.exception(e)
    else:
        cur = store.latest_lessons()
        if cur:
            st.markdown(cur)
        else:
            st.info("No lessons stored yet.")


def render_replay_tab():
    st.subheader("Experience replay")
    batch_size = st.slider("Batch size", 2, 20, 8)
    mode = st.selectbox("Mode", options=["mixed", "failures"], index=0)
    if st.button("Sample batch"):
        batch = prioritized_replay(store, batch_size=batch_size, mode=mode)  # type: ignore[arg-type]
        if not batch:
            st.info("No episodes to replay yet.")
            return
        for i, ep in enumerate(batch, 1):
            status = "SUCCESS" if ep.success is True else "FAILURE" if ep.success is False else "UNKNOWN"
            with st.expander(f"{i}. [{status}] {ep.timestamp}"):
                st.markdown(f"**Input**\n\n{ep.input_text}")
                if ep.output_text:
                    st.markdown(f"**Output**\n\n{ep.output_text}")


with st.sidebar:
    st.markdown("### About")
    st.markdown("This UI uses `gemini-2.5-flash` for responses and `text-embedding-004` for retrieval.")
    st.markdown("Make sure your `.env` has `GEMINI_API_KEY` or `GOOGLE_API_KEY`.")


tab1, tab2, tab3 = st.tabs(["Ask", "Learn", "Replay"])
with tab1:
    render_ask_tab()
with tab2:
    render_learn_tab()
with tab3:
    render_replay_tab()
