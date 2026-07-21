"""Tests for shared.paths — single monkeypatch seam."""
from pathlib import Path

from shared import paths


def test_cache_dir_under_workspace():
    assert paths.CACHE_DIR.name == "temp_data"
    assert paths.CACHE_DIR.parent.name == "data"
    assert paths.WORKSPACE_ROOT == paths.REPO_ROOT.parent


def test_monkeypatch_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CACHE_DIR", tmp_path / "cache")
    assert paths.CACHE_DIR == tmp_path / "cache"
