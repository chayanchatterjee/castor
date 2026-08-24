"""Sphinx configuration for the CASTOR documentation."""

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 documentation builds
    import tomli as tomllib


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def project_version() -> str:
    """Read the project version without installing CASTOR and PyTorch."""
    with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as pyproject:
        metadata = tomllib.load(pyproject)
    return metadata["project"]["version"]

project = "CASTOR"
author = "Chayan Chatterjee"
copyright = "2026, Chayan Chatterjee"
release = project_version()
version = ".".join(release.split(".")[:2])

needs_sphinx = "7.0"
extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "autoapi.extension",
    "sphinx_design",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The training package exposes trainer classes lazily through ``__getattr__``
# to avoid runtime import cycles. AutoAPI cannot resolve those dynamic exports.
suppress_warnings = ["autoapi.python_import_resolution"]

autoapi_type = "python"
autoapi_dirs = ["../../src"]
autoapi_root = "api"
autoapi_add_toctree_entry = False
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_ignore = ["*/__pycache__/*"]

napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
    "style_external_links": True,
}
html_context = {
    "display_github": True,
    "github_user": "chayanchatterjee",
    "github_repo": "castor",
    "github_version": "main",
    "conf_py_path": "/docs/source/",
}
