"""
Build a validated `Config` out of the YAML files and the command line.

Precedence, from weakest to strongest:

    schema defaults
    < configs/default.yaml
    < configs/datasets/<name>.yaml
    < the file given to --config (or configs/config.yaml when it exists)
    < the flags explicitly passed on the command line

The last point is why every argparse default is `None`: a flag that was not passed
must not overwrite what the YAML says.
"""
import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from src.configs.schema import Config
from src.paths import (
    DATASET_CONFIGS_DIR,
    DEFAULT_CONFIG_FILE,
    USER_CONFIG_FILE,
    resolve_path,
)

#: Maps a command line destination to the path of the config field it overrides.
CLI_OVERRIDES = {
    'dataset': ('dataset', 'name'),
    'device': ('runtime', 'device'),
    'local': ('runtime', 'local'),
    'debug': ('runtime', 'debug'),
    'seed': ('seed',),
    'datasets_dir': ('paths', 'datasets'),
    'output_path': ('paths', 'output'),
    'raytune_path': ('paths', 'raytune'),
    'input_path': ('paths', 'input'),
    'model_path': ('evaluation', 'model_path'),
    'epochs': ('training', 'max_num_epochs'),
    'num_samples': ('training', 'num_samples'),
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


def cli_overrides(args: Optional[argparse.Namespace]) -> Dict[str, Any]:
    """Turn the flags that were actually passed into a nested override dict."""
    overrides: Dict[str, Any] = {}

    if args is None:
        return overrides

    for dest, path in CLI_OVERRIDES.items():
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


def load_config(args: Optional[argparse.Namespace] = None) -> Config:
    """Assemble and validate the configuration for this run."""
    defaults = read_yaml(DEFAULT_CONFIG_FILE)

    user_config_file = getattr(args, 'config_path', None)
    user_config_file = (
        resolve_path(user_config_file) if user_config_file is not None
        else USER_CONFIG_FILE
    )
    user = read_yaml(user_config_file) if user_config_file.exists() else {}

    overrides = cli_overrides(args)

    # The dataset config to read is itself configurable, so resolve its name first
    # using the same precedence as everything else.
    name = (
        overrides.get('dataset', {}).get('name')
        or user.get('dataset', {}).get('name')
        or defaults.get('dataset', {}).get('name')
    )

    if not name:
        raise ValueError("no dataset selected: set 'dataset.name' or pass --dataset")

    dataset = {'dataset': {'name': name, **read_yaml(dataset_config_file(name))}}

    merged = deep_merge(deep_merge(deep_merge(defaults, dataset), user), overrides)

    return Config.model_validate(merged)
