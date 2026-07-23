import pickle
from pathlib import Path

import torch

from src.configs import EvalConfig, build_dataset_info, build_evaluate_parser, load_evaluation_config
from src.evaluation.evaluate_utils import evaluate_generation
from src.datasets.utils import load_dict_from_json
from src.models import get_model_entry


def resolve_model(config: EvalConfig) -> Path:
    """
    Locate the checkpoint to evaluate.

    `evaluation.model_path` wins when set (through the config or --model); otherwise
    the best model of the last training run is used, as recorded by run_training.py.
    """
    if config.evaluation.model_path is not None:
        return config.evaluation.model_path

    record_path = config.paths.output / 'best_model.json'
    record = load_dict_from_json(record_path) if record_path.exists() else {}

    if not record:
        raise FileNotFoundError(
            f'no checkpoint given and none recorded at {record_path}. '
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


def main():
    args = build_evaluate_parser().parse_args()
    config = load_evaluation_config(args)

    model_path = resolve_model(config)
    print(f'Evaluating {model_path}')

    checkpoint = load_checkpoint(model_path)
    dataset_info = build_dataset_info(config.dataset, config.paths)

    if 'architecture' not in checkpoint or 'model_spec' not in checkpoint:
        raise ValueError(
            f'{model_path} does not record the architecture it was trained with, so it '
            'predates the model registry. Train the model again.'
        )

    # the checkpoint is authoritative: the architecture never has to be guessed, not
    # even after a grid search
    entry = get_model_entry(checkpoint['architecture'])
    model = entry.model_class(entry.spec_class(**checkpoint['model_spec'])).to('cpu')

    model.load_state_dict(checkpoint['model_state_dict'])

    evaluate_generation(model, config, dataset_info)


if __name__ == '__main__':
    main()
