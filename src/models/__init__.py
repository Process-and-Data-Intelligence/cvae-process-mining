"""
Importing this package registers every model architecture it knows about (see
`src.models.registry`). Adding a new architecture is adding its subpackage here.
"""
import src.models.trace_cvae  # noqa: F401  (registers 'trace_cvae' as a side effect)
from src.models.registry import get_model_entry

__all__ = ['get_model_entry']
