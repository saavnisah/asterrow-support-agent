"""Simple terminal chat loop against the agent.

Usage:
    python scripts/chat_cli.py
    python scripts/chat_cli.py --debug   # print retrieved sources + tool calls each turn
"""
import argparse
import logging
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from app.agent.session import Agent

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Print sources/tool calls/trace per turn")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    agent = Agent()
    session_id = str(uuid.uuid4())
    print("Aster & Row support agent (type 'exit' to quit)\n")

    while True:
        try:
            user_msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_msg.lower() in {"exit", "quit"}:
            break
        if not user_msg:
            continue

        result = agent.chat(session_id, user_msg)
        print(f"\nagent> {result.answer}\n")

        if result.handoff:
            print(f"  [human handoff recommended: {result.handoff_reason}]")

        if args.debug:
            print("  --- sources ---")
            for s in result.sources:
                print(f"    {s['filename']} | {s['heading']} | score={s['score']} | authoritative={s['is_authoritative']}")
            print("  --- tool calls ---")
            for t in result.tool_calls:
                print(f"    {t['name']}({t['input']}) -> {t['result']}")
            print()


if __name__ == "__main__":
    main()
