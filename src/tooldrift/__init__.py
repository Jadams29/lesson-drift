# src/tooldrift/__init__.py
"""ToolDrift: a synthetic, seeded tool environment for the lesson-drift study (PLAN.md §2)."""

from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
MATERIALS_DIR: Path = REPO_ROOT / "materials"
