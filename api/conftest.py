"""Pytest configuration: make the `app` package importable from api/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
