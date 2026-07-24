"""
Build a validated `TrainConfig` or `EvalConfig` out of a YAML file and the command line.

Precedence, from weakest to strongest:

    configs/train.yaml or configs/evaluate.yaml (or the file given to --config)
    < configs/datasets/<name>.yaml
    < the flags explicitly passed on the command line

`--config` replaces the base file wholesale: it is a complete config, like
`train.yaml`/`evaluate.yaml`, not an extra layer stacked on top of it.

A dataset file is shared by both pipelines and may set sections for either one (e.g.
`dataset` for training, `evaluation` for evaluation); only the section names the target
pipeline's schema actually declares are merged in, so training silently ignores a
dataset file's `evaluation` block and vice versa.

The last point is why every argparse default is `None`: a flag that was not passed
must not overwrite what the YAML says.

Every pipeline's `paths.output` is namespaced with a `<dataset.name>` subfolder once
validation is done, so runs on different datasets never collide, and generation's and
evaluation's outputs agree on where to find each other's files.
"""
import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Type, TypeVar

import yaml

from src.configs.paths import (
    DATASET_CONFIGS_DIR,
    EVAL_DEFAULT_CONFIG_FILE,
    GENERATE_DEFAULT_CONFIG_FILE,
    TRAIN_DEFAULT_CONFIG_FILE,
    resolve_path,
)
from src.configs.schema import EvalConfig, GenerateConfig, TrainConfig

ConfigT = TypeVar('ConfigT', TrainConfig, EvalConfig, GenerateConfig)

#: CLI destinations shared by both pipelines: dataset selection and shared paths.
COMMON_CLI_OVERRIDES = {
    'dataset': ('dataset', 'name'),
    'datasets_dir': ('paths', 'datasets'),
    'output_path': ('paths', 'output'),
    'seed': ('seed',),
}

TRAIN_CLI_OVERRIDES = {
    **COMMON_CLI_OVERRIDES,
    'device': ('runtime', 'device'),
    'local': ('runtime', 'local'),
    'debug': ('runtime', 'debug'),
    'raytune_path': ('paths', 'raytune'),
    'epochs': ('training', 'max_num_epochs'),
    'num_samples': ('training', 'num_samples'),
}

EVAL_CLI_OVERRIDES = {
    **COMMON_CLI_OVERRIDES,
    'input_path': ('paths', 'input'),
}

GENERATE_CLI_OVERRIDES = {
    **COMMON_CLI_OVERRIDES,
    'model_path': ('model_path',),
}


def read_yaml(path: Path) -> Dict[str, Any]:
    """Read a YAML file into a dict. An empty file reads as an empty dict."""
    with open(path, mode='r') as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge `override` into `base`, recursing into nested dicts.

    A value of `None` in `override` is meaningful (it disables a section), so it
    replaces whatever `base` holds instead of being skipped.
    """
    merged = dict(base)

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value

    return merged


def _set_in(target: Dict[str, Any], path: tuple, value: Any) -> None:
    for key in path[:-1]:
        target = target.setdefault(key, {})

    target[path[-1]] = value


def cli_overrides(args: Optional[argparse.Namespace], table: Dict[str, tuple]) -> Dict[str, Any]:
    """Turn the flags that were actually passed into a nested override dict."""
    overrides: Dict[str, Any] = {}

    if args is None:
        return overrides

    for dest, path in table.items():
        value = getattr(args, dest, None)

        if value is not None:
            _set_in(overrides, path, value)

    return overrides


def dataset_config_file(name: str) -> Path:
    path = DATASET_CONFIGS_DIR / f'{name}.yaml'

    if not path.exists():
        available = sorted(p.stem for p in DATASET_CONFIGS_DIR.glob('*.yaml'))
        raise FileNotFoundError(
            f'no configuration for dataset {name!r} at {path}. Available: {available}'
        )

    return path


def _load_config(
    args: Optional[argparse.Namespace],
    *,
    default_file: Path,
    schema: Type[ConfigT],
    cli_overrides_table: Dict[str, tuple],
) -> ConfigT:
    """Assemble and validate the configuration for this run."""
    base_file = getattr(args, 'config_path', None)
    base_file = resolve_path(base_file) if base_file is not None else default_file
    base = read_yaml(base_file)

    overrides = cli_overrides(args, cli_overrides_table)

    # The dataset config to read is itself configurable, so resolve its name first
    # using the same precedence as everything else.
    name = overrides.get('dataset', {}).get('name') or base.get('dataset', {}).get('name')

    if not name:
        raise ValueError("no dataset selected: set 'dataset.name' or pass --dataset")

    # A dataset file is shared by both pipelines; keep only the sections this schema
    # declares.
    dataset_fragment = {
        key: value for key, value in read_yaml(dataset_config_file(name)).items()
        if key in schema.model_fields
    }
    dataset = deep_merge(dataset_fragment, {'dataset': {'name': name}})

    merged = deep_merge(deep_merge(base, dataset), overrides)

    config = schema.model_validate(merged)

    # Every schema this loader builds has both sections, and namespacing here, once,
    # covers every place downstream that reads `paths.output` without having to touch
    # each of them individually.
    config.paths.output = config.paths.output / config.dataset.name

    return config


def load_training_config(args: Optional[argparse.Namespace] = None) -> TrainConfig:
    return _load_config(
        args,
        default_file=TRAIN_DEFAULT_CONFIG_FILE,
        schema=TrainConfig,
        cli_overrides_table=TRAIN_CLI_OVERRIDES,
    )


def load_evaluation_config(args: Optional[argparse.Namespace] = None) -> EvalConfig:
    return _load_config(
        args,
        default_file=EVAL_DEFAULT_CONFIG_FILE,
        schema=EvalConfig,
        cli_overrides_table=EVAL_CLI_OVERRIDES,
    )


def load_generation_config(args: Optional[argparse.Namespace] = None) -> GenerateConfig:
    return _load_config(
        args,
        default_file=GENERATE_DEFAULT_CONFIG_FILE,
        schema=GenerateConfig,
        cli_overrides_table=GENERATE_CLI_OVERRIDES,
    )
