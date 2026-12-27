"""Entry point for CML Studio desktop application."""

from __future__ import annotations

import argparse
import sys

from cml.gui import main as gui_main
from cml.web import serve_web


def main() -> None:
    parser = argparse.ArgumentParser(description="CML Studio — Car Mistake Learner")
    parser.add_argument("--check", action="store_true", help="Verify imports and exit.")
    parser.add_argument("--web", action="store_true", help="Start browser-based web UI.")
    parser.add_argument("--port", type=int, default=8765, help="Web UI port (default 8765).")
    args = parser.parse_args()
    if args.check:
        print("CML Studio OK")
        sys.exit(0)
    if args.web:
        serve_web(port=args.port)
        return
    gui_main()


if __name__ == "__main__":
    main()

