"""
Where every model architecture registers itself, so `train.py` and `evaluate.py` can
build a model from its `model.architecture` config value without hardcoding a class.

A registered architecture is expected to provide:
    - a spec class with a `.build(dataset_info, model_config, params)` classmethod that
      resolves the fully specified, immutable architecture of one run;
    - an `nn.Module` class, constructed from an instance of that spec, exposing
      `.is_conditional`, `.z_dim`, and `.decode(z, c=None)` returning
      `(attributes, activities, ts, resources)`, on top of the usual `nn.Module`
      interface.
"""
from dataclasses import dataclass
from typing import Dict, Type

from pydantic import BaseModel
from torch import nn


@dataclass(frozen=True)
class ModelEntry:
    spec_class: Type[BaseModel]
    model_class: Type[nn.Module]


MODEL_REGISTRY: Dict[str, ModelEntry] = {}


def register_model(architecture: str, *, spec_class: Type[BaseModel], model_class: Type[nn.Module]) -> None:
    MODEL_REGISTRY[architecture] = ModelEntry(spec_class=spec_class, model_class=model_class)


def get_model_entry(architecture: str) -> ModelEntry:
    if architecture not in MODEL_REGISTRY:
        raise ValueError(
            f'unknown model architecture {architecture!r}, registered: {sorted(MODEL_REGISTRY)}'
        )

    return MODEL_REGISTRY[architecture]
