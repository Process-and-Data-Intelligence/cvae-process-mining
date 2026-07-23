"""
Building blocks shared by every configuration section, including a model
architecture's own config class under `src/models/<architecture>/config.py`.
"""
from typing import List, TypeVar, Union

from pydantic import BaseModel, ConfigDict

T = TypeVar('T')

# A hyperparameter: a single value, or a list of values to grid search over.
Tunable = Union[T, List[T]]


class Section(BaseModel):
    """Base class of every configuration section."""
    model_config = ConfigDict(extra='forbid', validate_assignment=True)
