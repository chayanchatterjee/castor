# Documentation

CASTOR uses Sphinx and the Read the Docs theme. Install only the lightweight
documentation dependencies from the repository root:

```bash
python -m pip install -r docs/requirements.txt
```

This does not install CASTOR's runtime dependencies, such as PyTorch. Install
CASTOR separately when running or testing examples that import the package.

Build the HTML documentation with warnings treated as errors:

```bash
make -C docs html
```

Open `docs/_build/html/index.html` in a browser to inspect the result.
Generated files under `docs/_build/` are ignored by Git.
