import math
import os
from functools import partial
import torch
import yaml
import ray
from ray import tune
from ray.air.config import CheckpointConfig, RunConfig
from ray.tune.schedulers import ASHAScheduler

from arg_parser import build_train_parser
from src.configs import build_dataset_info, load_config
from src.datasets.utils import save_dict_to_json
from src.training.early_stopping import EarlyStopper
from src.training.train import train


def write_report(
    lines: list[str], 
    report_path: str
) -> None:
    """
    Write a report to a text file and print it to the console.
    Args:
        lines: The lines to write to the report.
        report_path: The path to the text file to save the report to.
    """
    text = '\n'.join(lines)
    
    print(text)

    with open(report_path, mode='w') as f:
        f.write(text + '\n')


def get_best_checkpoint(
    results: tune.ResultGrid,
    full_kl_weight: float,
    metric: str = 'val_loss',
) -> tuple:
    """
    Return the best checkpoint from the Ray Tune results, based on the specified metric.
    Only checkpoints taken while evaluating the full loss function are comparable, so all others are ignored.

    Args:
        results: The Ray Tune results.
        full_kl_weight: The KL weight a checkpoint has to have been taken at to be
            considered, that is `training.kl_annealing_full_weight`.
        metric: The metric to use for comparison. Defaults to 'val_loss'.
    Returns:
        The (checkpoint, metrics) tuple with the lowest `metric` among
        checkpoints whose `w_kl` reached `full_kl_weight`.
    Raises:
        RuntimeError: If no checkpoint was taken while evaluating the full
            loss function.
    """
    best_trial = results.get_best_result(metric, 'min')

    # Keep only checkpoints that were taken while evaluating the full loss function
    candidates = [
        checkpoint for checkpoint in best_trial.best_checkpoints
        if math.isclose(checkpoint[1]['w_kl'], full_kl_weight)
    ]

    if not candidates:
        raise RuntimeError(
            'no checkpoint was taken while evaluating the full loss function. '
            'Train for longer, or lower training.checkpoint_every.'
        )

    # Return the checkpoint with the lowest value of the specified metric
    return min(candidates, key=lambda checkpoint: checkpoint[1][metric])


def resolve_device(device: str) -> torch.device:
    """Turn the configured device ('auto', 'cpu' or 'gpu') into a torch device."""
    if device == 'auto':
        device = 'gpu' if torch.cuda.is_available() else 'cpu'

    return torch.device('cuda' if device == 'gpu' else 'cpu')


def main():
    args = build_train_parser().parse_args()
    config = load_config(args)

    device = resolve_device(config.runtime.device)
    print(f'Using device: {device}')

    output_dir = config.paths.output
    output_dir.mkdir(parents=True, exist_ok=True)
    config.paths.raytune.mkdir(parents=True, exist_ok=True)

    # Keep a snapshot of the configuration this run actually used
    with open(output_dir / 'config.yaml', mode='w') as f:
        yaml.safe_dump(config.model_dump(mode='json'), f, sort_keys=False)

    # Dataset
    dataset_info = build_dataset_info(config)

    write_report([
        f'Dataset: {dataset_info.name}',
        f'Max trace length: {dataset_info.max_trace_length}',
        f'Activities ({len(dataset_info.activities)}): {dataset_info.activities}',
        f'Resources ({len(dataset_info.resources)}): {dataset_info.resources}',
        f'Labels ({dataset_info.num_labels}): {dataset_info.labels}',
        f'Trace attributes: {dataset_info.trace_attributes}',
    ], output_dir / 'info.txt')

    # Ray has to be initialised before the tuner. Local mode runs everything in a
    # single process, and the GPU count has to be declared or Ray will not find it.
    init_kwargs = {}

    if config.runtime.local:
        init_kwargs['local_mode'] = True

    if device.type == 'cuda':
        init_kwargs['num_gpus'] = 1

    ray.init(**init_kwargs)

    trainable = partial(
        train,
        dataset_info=dataset_info,
        training=config.training,
        output_dir=str(output_dir),
        device=device,
        seed=config.seed,
    )
    trainable_with_resources = tune.with_resources(
        trainable,
        {'gpu': 1} if device.type == 'cuda' else {'cpu': 1},
    )

    early_stopping = config.training.early_stopping
    stopper = None if early_stopping is None else EarlyStopper(
        early_stopping,
        full_kl_weight=config.training.kl_annealing_full_weight,
        output_dir=output_dir,
        debug=config.runtime.debug,
    )

    tuner = tune.Tuner(
        trainable_with_resources,
        param_space=config.to_tune_param_space(),
        tune_config=tune.TuneConfig(
            metric='loss',
            mode='min',
            scheduler=ASHAScheduler(
                max_t=config.training.max_num_epochs,
                grace_period=config.training.checkpoint_every,
                reduction_factor=2,
            ),
            num_samples=config.training.num_samples,
        ),
        run_config=RunConfig(
            storage_path=str(config.paths.raytune),
            stop=stopper,
            checkpoint_config=CheckpointConfig(
                num_to_keep=config.training.checkpoints_to_keep,
            ),
        ),
    )

    results = tuner.fit()

    best_checkpoint, best_checkpoint_metrics = get_best_checkpoint(
        results, config.training.kl_annealing_full_weight,
    )
    best_checkpoint_path = best_checkpoint.path

    # Convert the Ray Tune checkpoint number into the epoch number we saved under
    checkpoint_number = int(best_checkpoint_path[-5:])
    epoch_number = config.training.checkpoint_every * (checkpoint_number + 1)

    best_model_path = os.path.abspath(os.path.join(
        best_checkpoint_path, '..', 'checkpoints', f'checkpoint-{epoch_number}.pt'
    ))

    # evaluate.py picks this up, so the checkpoint never has to be copied by hand
    save_dict_to_json(
        {
            'dataset': dataset_info.name,
            'best_model_path': best_model_path,
            'best_checkpoint_path': best_checkpoint_path,
            'val_loss': best_checkpoint_metrics['val_loss'],
            # The hyperparameters this model was trained with, so evaluate.py can
            # rebuild the very same architecture even after a grid search.
            'params': best_checkpoint_metrics['config'],
        },
        filepath=output_dir / 'best_model.json',
    )

    write_report([
        f'Best trial config: {best_checkpoint_metrics["config"]}',
        f'Best checkpoint: {best_checkpoint_path}',
        f'Best checkpointed model: {best_model_path}',
        f'Best trial val_loss: {best_checkpoint_metrics["val_loss"]}',
    ], output_dir / 'stats.txt')


if __name__ == '__main__':
    main()
    