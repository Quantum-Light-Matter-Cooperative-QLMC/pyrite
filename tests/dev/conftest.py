"""Shared publication-format-independent tutorial reader for documentation tests."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def tutorial_page():
    path = Path(__file__).parents[2] / "docs/_notebooks.py"
    spec = importlib.util.spec_from_file_location("docs_notebooks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_published_page
