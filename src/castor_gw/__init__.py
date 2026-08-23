"""CASTOR: transformer-based gravitational-wave detection."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("castor-gw")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__"]
