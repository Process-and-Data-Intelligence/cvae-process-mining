"""
Importing this package registers every model architecture it knows about (see
`src.models.registry`). Adding a new architecture is adding its subpackage here.
"""
import src.models.trace_cvae  # noqa: F401  (registers 'trace_cvae' as a side effect)
from src.models.checkpoint import (
    best_model_path_for_epoch,
    build_model_from_checkpoint,
    load_checkpoint,
    record_best_model,
    resolve_model_path,
    save_checkpoint,
)
from src.models.registry import get_model_entry

__all__ = [
    'best_model_path_for_epoch',
    'build_model_from_checkpoint',
    'get_model_entry',
    'load_checkpoint',
    'record_best_model',
    'resolve_model_path',
    'save_checkpoint',
]
