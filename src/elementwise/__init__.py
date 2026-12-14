import os

from . import _elementwise
from ._core import apply

_elementwise.init(os.path.join(os.path.dirname(__file__), "elementwise.fatbin"))

__all__ = ["apply"]
