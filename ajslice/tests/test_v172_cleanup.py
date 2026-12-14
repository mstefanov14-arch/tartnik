"""v1.7.2 cleanup regression tests: docstrings, log strings, followup reconciliation, and no silent except-pass."""
from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AJSLICE = REPO / "ajslice"


def test_gui_app_branding_and_settings_name():
    path = AJSLICE / "gui" / "app.py"
    src = path.read_text(encoding="utf-8")
    doc = ast.get_docstring(ast.parse(src)) or ""
    assert "Tartnik.exe" in doc
    assert "ajslice.exe" not in doc
    assert 'QCoreApplication.setApplicationName("ajslice")' in src
    assert 'log.info("Tartnik desktop starting (log: %s)", path)' in src


def test_multimat_docstring_matches_a8():
    path = AJSLICE / "multimat.py"
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    assert "own piece of the model" not in doc
    assert "segment_of" in doc
    assert "WHOLE model" in doc


def test_followups_v17a_reconciled_rows_and_markers():
    doc = (REPO / "docs" / "v1.7" / "FOLLOWUPS_v1.7a.md").read_text(encoding="utf-8")
    for row in ("- **U.", "- **Y.", "- **Z.", "- **AB.", "- **AF."):
        assert row in doc
    assert "Verified resolved in 1.7.1" in doc
    assert "GridRetryFailed" in doc
    assert "ThinWallGeometryError" in doc
    assert "BuildPlan.predicted_features" in doc
    assert "apart_support" in doc
    assert "5,118,083" in doc
    assert "Resolved in 1.7.2" in doc
    assert "[VERIFY]" in doc
    assert "[ASSUMED]" in doc


def test_no_silent_except_pass_in_pipeline_and_slicer():
    targets = [AJSLICE / "pipeline.py", *sorted((AJSLICE / "slicer").glob("*.py"))]
    silent: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for handler in node.handlers:
                    if len(handler.body) == 1 and isinstance(handler.body[0], ast.Pass):
                        silent.append(f"{path.relative_to(REPO)}:{handler.lineno}")
    assert not silent, f"Silent except ...: pass handlers found: {silent}"


def test_windows_bundle_keeps_pyi_stubs_for_skimage():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ajslice_bwb_cleanup", REPO / "packaging" / "windows" / "build_windows_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert ".pyi" not in mod.SLIM_SUFFIXES
