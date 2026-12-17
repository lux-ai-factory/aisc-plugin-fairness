"""Shared fixtures + auto-regeneration of generated test fixtures.

``tests/generate_files.py`` deterministically derives each case's inputs into
``tests/files/<case>/``. If the fixtures are missing (fresh clone), regenerate
them at import time so no test is skipped.
"""

from __future__ import annotations

from typing import Any

import generate_files  # sibling module; tests/ dir is on sys.path
import pytest


def _ensure_fixtures() -> None:
    """Regenerate tests/files/<case>/ fixtures when they are missing."""
    if not generate_files.FILES.exists() or not any(generate_files.FILES.iterdir()):
        generate_files.main()


_ensure_fixtures()


@pytest.fixture
def plugin() -> Any:
    from fairness_awareness import ClassificationFairnessPlugin

    return ClassificationFairnessPlugin()
