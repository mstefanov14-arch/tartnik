"""Sphinx configuration for the public Tartnik documentation site."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

project = "Tartnik"
author = "Michael Stefanov"
TARTNIK_CODE_LICENSE = "Apache-2.0"
copyright = "2026, Michael Stefanov (Apache-2.0)"
release = "1.9.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "tasklist",
]
myst_heading_anchors = 3
source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# Exclude Sphinx build outputs and non-page asset registries
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "CHANGELOG.md",
    "USER_GUIDE.md",
    "user_guide",
    "qa",
    "assets/SOURCES.md",
]

html_theme = "furo"
html_title = "Tartnik 1.9.0"
html_favicon = "_static/brand/tartnik-favicon.svg"
html_theme_options = {
    "light_logo": "brand/tartnik-wordmark-light.svg",
    "dark_logo": "brand/tartnik-wordmark-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#C41230",
        "color-brand-content": "#C41230",
    },
    "dark_css_variables": {
        "color-brand-primary": "#C41230",
        "color-brand-content": "#E63950",
        "color-background-primary": "#0F1115",
        "color-background-secondary": "#151922",
    },
}

autodoc_mock_imports = ["PySide6", "pyqtgraph", "OpenGL", "pybamm", "casadi"]
suppress_warnings = ["myst.xref_missing"]
linkcheck_ignore = [
    r"^https://github\.com/mstefanov14-arch/tartnik.*",
    r"^https://mstefanov14-arch\.github\.io/tartnik.*",
    r"^https://www\.printables\.com/.*",
]
