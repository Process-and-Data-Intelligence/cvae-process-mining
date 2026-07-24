"""
Saving and loading a trained model checkpoint, shared by every pipeline that needs one
(`src/training/train.py` and `pipelines/run_training.py` on the save side;
`pipelines/generate.py` on the load side; `pipelines/evaluate.py` used to load one too,
before evaluation stopped needing a live model).
"""
import pickle
from pathlib import Path
from typing import Union

import torch
from torch import nn

from src.configs.model_spec import ModelSpec
from src.models.TraceCVAE import TraceCVAE

#: Subdirectory (relative to a trial's directory) that per-epoch checkpoints are saved
#: under, one per trial's own improving best.
BEST_MODELS_DIRNAME = 'best-models'
#: Filename `run_training.py` copies the overall best model to, under `paths.output`,
#: once the hyperparameter search is done. What `pipelines/generate.py` expects `--model`
#: to point at.
BEST_MODEL_FILENAME = 'best-model.pt'


def best_model_path_for_epoch(trial_dir: Union[str, Path], epoch: int) -> Path:
    """The path `save_checkpoint` writes to, and `get_best_model` later reads from,
    for a given trial and epoch."""
    return Path(trial_dir) / BEST_MODELS_DIRNAME / f'best-model-epoch-{epoch}.pt'


def save_checkpoint(model: nn.Module, *, model_spec: dict, path: Union[str, Path]) -> Path:
    """
    Save a model checkpoint, in the exact schema `build_model_from_checkpoint` expects:
    the spec is saved alongside the weights, so the very same model can be rebuilt
    later without being told any hyperparameter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_data = {
        'model_spec': model_spec,
        'model_state_dict': model.state_dict(),
    }
    torch.save(checkpoint_data, path)

    return path


def load_checkpoint(model_path: Path) -> dict:
    if model_path.suffix == '.pkl':
        with open(model_path, mode='rb') as f:
            return pickle.load(f)

    if model_path.suffix in ('.pt', '.pth'):
        return torch.load(model_path, map_location='cpu')

    raise ValueError('Model checkpoint must be either a pickle file or a torch file')


def build_model_from_checkpoint(checkpoint: dict) -> nn.Module:
    if 'model_spec' not in checkpoint:
        raise ValueError('checkpoint does not record its model spec. Train the model again.')

    model = TraceCVAE(ModelSpec(**checkpoint['model_spec'])).to('cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    return model
