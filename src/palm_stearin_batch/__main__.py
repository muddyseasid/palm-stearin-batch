"""Module entrypoint for `python3 -m palm_stearin_batch`."""

from __future__ import annotations

import sys
from typing import Sequence

from palm_stearin_batch.cli import main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the package CLI and normalize exit status codes."""
    try:
        code = main(argv)
    except KeyboardInterrupt:
        return 130
    return int(code)


__all__ = ["run_entrypoint"]


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
