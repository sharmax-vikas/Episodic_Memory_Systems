from __future__ import annotations

import argparse
import sys

from episodic_memory.agent import EpisodicAgent
from episodic_memory.learning import Learner
from episodic_memory.replay import prioritized_replay
from episodic_memory.retrieval import Retriever
from episodic_memory.storage import EpisodeStore


def cmd_ask(args: argparse.Namespace) -> int:
    store = EpisodeStore()
    retriever = Retriever(store)
    agent = EpisodicAgent(store, retriever)

    query = args.query
    print("\nThinking with episodic memory...\n")
    answer = agent.respond(query=query, top_k=args.top_k)
    print("Answer:\n" + "-" * 60)
    print(answer)
    print("-" * 60)

    success = None
    if not args.no_feedback:
        try:
            yn = input("Was this helpful? [y/N]: ").strip().lower()
            if yn in ("y", "yes"):
                success = True
            elif yn in ("n", "no"):
                success = False
        except KeyboardInterrupt:
            pass

    episode_id = agent.save_episode(input_text=query, output_text=answer, success=success)
    print(f"Saved episode #{episode_id} (success={success})")
    return 0


def cmd_learn(args: argparse.Namespace) -> int:
    store = EpisodeStore()
    learner = Learner(store)
    print(f"Generating lessons from last {args.last} episodes...")
    lessons = learner.summarize_lessons(last_n=args.last)
    print("\nLessons saved:\n" + "-" * 60)
    print(lessons)
    print("-" * 60)
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    store = EpisodeStore()
    batch = prioritized_replay(store, batch_size=args.batch_size, mode=args.mode)
    print(f"Replay batch ({len(batch)} episodes)\n" + "-" * 60)
    for i, ep in enumerate(batch, 1):
        status = "SUCCESS" if ep.success is True else "FAILURE" if ep.success is False else "UNKNOWN"
        print(f"{i:2d}. [{status}] {ep.timestamp}\n    {ep.input_text.strip()[:180]}")
        if ep.output_text:
            print(f"    → {ep.output_text.strip()[:180]}")
    print("-" * 60)
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    store = EpisodeStore()
    success = None if args.success is None else bool(args.success)
    if args.input_file:
        content = open(args.input_file, "r", encoding="utf-8").read()
    else:
        print("Enter input text, then Ctrl+Z (Windows) or Ctrl+D (Unix) to finish:\n")
        content = sys.stdin.read()
    output = args.output or None
    eid = store.add_episode(input_text=content, output_text=output, success=success)
    print(f"Added episode #{eid}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Episodic Memory Systems CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="Ask a question using episodic memory")
    ask.add_argument("query", type=str, help="Your question")
    ask.add_argument("--top-k", type=int, default=5, help="Top-k episodes to retrieve")
    ask.add_argument("--no-feedback", action="store_true", help="Do not ask to record success/failure")
    ask.set_defaults(func=cmd_ask)

    learn = sub.add_parser("learn", help="Summarize lessons from past episodes")
    learn.add_argument("--last", type=int, default=50, help="How many recent episodes to learn from")
    learn.set_defaults(func=cmd_learn)

    replay = sub.add_parser("replay", help="Sample a replay batch")
    replay.add_argument("--batch-size", type=int, default=8, help="Batch size")
    replay.add_argument("--mode", choices=["failures", "mixed"], default="mixed")
    replay.set_defaults(func=cmd_replay)

    add = sub.add_parser("add", help="Manually add an episode")
    add.add_argument("--input-file", type=str, help="Path to a text file with input")
    add.add_argument("--output", type=str, help="Associated output text")
    add.add_argument("--success", type=int, choices=[0, 1], help="Mark as success (1) or failure (0)")
    add.set_defaults(func=cmd_add)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
