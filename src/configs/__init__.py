"""
The single place to reach everything configuration related: the validated
`TrainConfig`, `EvalConfig` and `GenerateConfig` and how to build them, and the
repository's static paths.

Domain vocabulary (log column names, the `Method` enum, measure catalogs) is not
configuration and lives with the domain it describes: see `src.logs.keys`,
`src.evaluation.methods` and `src.evaluation.measures`.
"""
from src.configs.arg_parser import build_evaluate_parser, build_generate_parser, build_train_parser
from src.configs.dataset_info import DatasetInfo, build_dataset_info
from src.configs.loader import load_evaluation_config, load_generation_config, load_training_config
from src.configs.paths import CONFIGS_DIR, DATASET_CONFIGS_DIR, EVAL_DEFAULT_CONFIG_FILE, GENERATE_DEFAULT_CONFIG_FILE, PROJECT_ROOT, TRAIN_DEFAULT_CONFIG_FILE, resolve_path
from src.configs.schema import EvalConfig, GenerateConfig, TrainConfig

__all__ = [
    # Runtime configuration
    'EvalConfig',
    'GenerateConfig',
    'TrainConfig',
    'DatasetInfo',
    'build_dataset_info',
    'load_evaluation_config',
    'load_generation_config',
    'load_training_config',
    # Command line parsers
    'build_evaluate_parser',
    'build_generate_parser',
    'build_train_parser',
    # Repository and config-file paths
    'CONFIGS_DIR',
    'DATASET_CONFIGS_DIR',
    'EVAL_DEFAULT_CONFIG_FILE',
    'GENERATE_DEFAULT_CONFIG_FILE',
    'PROJECT_ROOT',
    'TRAIN_DEFAULT_CONFIG_FILE',
    'resolve_path',
]
