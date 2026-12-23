"""quantgate gen|run|score|gate|report: each command lives in its own module."""

import sys
from importlib import import_module

COMMANDS = {
    "gen": "quantgate.gen",
    "run": "quantgate.runner",
    "score": "quantgate.score",
    "gate": "quantgate.gate",
    "report": "quantgate.report",
}


def main(argv: list[str] | None = None) -> int | None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: quantgate {'|'.join(COMMANDS)} [options]", file=sys.stderr)
        return 2
    return import_module(COMMANDS[argv[0]]).main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
