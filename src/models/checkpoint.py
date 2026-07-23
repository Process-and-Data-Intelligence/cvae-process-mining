"""
Saving and loading a trained model checkpoint, shared by every pipeline that needs one
(`src/training/train.py` and `pipelines/run_training.py` on the save side;
`pipelines/generate.py` on the load side; `pipelines/evaluate.py` used to load one too,
before evaluation stopped needing a live model).
"""
import pickle
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn

from src.datasets.utils import load_dict_from_json, save_dict_to_json
from src.models.registry import get_model_entry

#: Subdirectory (relative to a trial's directory) that per-epoch checkpoints are saved
#: under, and the filename `run_training.py` records the overall best model in.
BEST_MODELS_DIRNAME = 'best-models'
BEST_MODEL_RECORD_NAME = 'best_model.json'


def best_model_path_for_epoch(trial_dir: Union[str, Path], epoch: int) -> Path:
    """The path `save_checkpoint` writes to, and `get_best_model` later reads from,
    for a given trial and epoch."""
    return Path(trial_dir) / BEST_MODELS_DIRNAME / f'best-model-epoch-{epoch}.pt'


def save_checkpoint(model: nn.Module, *, architecture: str, model_spec: dict, path: Union[str, Path]) -> Path:
    """
    Save a model checkpoint, in the exact schema `build_model_from_checkpoint` expects:
    the architecture and its spec are saved alongside the weights, so the very same
    model can be rebuilt later without being told any hyperparameter.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_data = {
        'architecture': architecture,
        'model_spec': model_spec,
        'model_state_dict': model.state_dict(),
    }
    torch.save(checkpoint_data, path)

    return path


def load_best_model_record(output_dir: Path) -> dict:
    """Read the record `record_best_model` wrote, or `{}` if there isn't one yet."""
    record_path = output_dir / BEST_MODEL_RECORD_NAME
    return load_dict_from_json(record_path) if record_path.exists() else {}


def record_best_model(output_dir: Path, *, model_path: Union[str, Path], dataset: str, val_loss: float, params: dict) -> None:
    """
    Record the best model of a training run, so `resolve_model_path` can find it later
    without the model having to be copied by hand.
    """
    save_dict_to_json(
        {
            'dataset': dataset,
            'best_model_path': str(model_path),
            'val_loss': val_loss,
            # The hyperparameters this model was trained with, so it can be rebuilt
            # with the very same architecture even after a grid search.
            'params': params,
        },
        filepath=output_dir / BEST_MODEL_RECORD_NAME,
    )


def resolve_model_path(model_path: Optional[Path], output_dir: Path) -> Path:
    """
    Locate the checkpoint to use.

    `model_path` wins when given; otherwise the best model of the last training run is
    used, as recorded by run_training.py.
    """
    if model_path is not None:
        return model_path

    record = load_best_model_record(output_dir)

    if not record:
        raise FileNotFoundError(
            f'no checkpoint given and none recorded at {output_dir / BEST_MODEL_RECORD_NAME}. '
            'Train a model first, or pass --model.'
        )

    return Path(record['best_model_path'])


def load_checkpoint(model_path: Path) -> dict:
    if model_path.suffix == '.pkl':
        with open(model_path, mode='rb') as f:
            return pickle.load(f)

    if model_path.suffix in ('.pt', '.pth'):
        return torch.load(model_path, map_location='cpu')

    raise ValueError('Model checkpoint must be either a pickle file or a torch file')


def build_model_from_checkpoint(checkpoint: dict) -> nn.Module:
    if 'architecture' not in checkpoint or 'model_spec' not in checkpoint:
        raise ValueError(
            'checkpoint does not record the architecture it was trained with, so it '
            'predates the model registry. Train the model again.'
        )

    # the checkpoint is authoritative: the architecture never has to be guessed, not
    # even after a grid search
    entry = get_model_entry(checkpoint['architecture'])
    model = entry.model_class(entry.spec_class(**checkpoint['model_spec'])).to('cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    return model
