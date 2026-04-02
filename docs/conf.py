import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "FHT-Deans"
copyright = "2026, Xun Tang and Lexing Ying"
author = "Xun Tang, Lexing Ying"
version = "1.0.0"
release = "1.0.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
]
myst_heading_anchors = 3

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
    ".txt": "markdown",
}
master_doc = "index"

html_theme = "furo"
html_title = "FHT-Deans"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/Xun-Tang123/FHT_for_deans_equation",
    "source_branch": "main",
    "source_directory": "docs/",
}

autodoc_mock_imports = [
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "opt_einsum",
    "pytest",
]
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]
