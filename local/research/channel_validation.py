"""Backward-compat shim — implementation lives in ``shared.channel_validation``.

Usage (unchanged):
    python -m research.channel_validation
    python -m research.channel_validation --write-bq
    python -m research.channel_validation --metric revenue
"""
from shared.channel_validation import *  # noqa: F403
from shared.channel_validation import main, run

if __name__ == "__main__":
    main()
