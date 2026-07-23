"""
The single place to reach everything configuration related: the validated `TrainConfig`
and `EvalConfig` and how to build them, the repository's static paths, and the domain
constants (column names, the `Method` enum, measure catalogs) that flesh them out.
"""
from src.configs.arg_parser import build_evaluate_parser, build_train_parser
from src.configs.constants import (
    CONTROL_FLOW_MEASURES,
    EOT_ACTIVITY,
    EOT_RESOURCE,
    EXPECTED_LOG_COUNTS,
    GEN_ACTIVITY_KEY,
    GEN_LABEL_KEY,
    GEN_RESOURCE_KEY,
    GEN_TIMESTAMP_KEY,
    GEN_TRACE_KEY,
    GENERATED_METHOD,
    LOG_DISTANCE_MEASURES,
    METHODS_FOR_CWD_RESOURCES,
    METHODS_FOR_RESOURCE_PLOTS,
    METHODS_FOR_TSNE,
    METHODS_WITH_LABELS,
    METHODS_WITH_RESOURCES,
    PADDING_ACTIVITY,
    PADDING_RESOURCE,
    REAL_LOG_METHODS,
    RECOMPUTED_LABEL_KEY,
    RELATIVE_TIMESTAMP_FROM_START_KEY,
    RESOURCE_MEASURES,
    TIME_MEASURES,
    Method,
)
from src.configs.dataset_info import DatasetInfo, build_dataset_info
from src.configs.loader import load_evaluation_config, load_training_config
from src.configs.paths import CONFIGS_DIR, DATASET_CONFIGS_DIR, EVAL_DEFAULT_CONFIG_FILE, PROJECT_ROOT, TRAIN_DEFAULT_CONFIG_FILE, resolve_path
from src.configs.schema import EvalConfig, TrainConfig

__all__ = [
    # Runtime configuration
    'EvalConfig',
    'TrainConfig',
    'DatasetInfo',
    'build_dataset_info',
    'load_evaluation_config',
    'load_training_config',
    # Command line parsers
    'build_evaluate_parser',
    'build_train_parser',
    # Repository and config-file paths
    'CONFIGS_DIR',
    'DATASET_CONFIGS_DIR',
    'EVAL_DEFAULT_CONFIG_FILE',
    'PROJECT_ROOT',
    'TRAIN_DEFAULT_CONFIG_FILE',
    'resolve_path',
    # Column names of the logs we generate and the baselines we compare against
    'GEN_ACTIVITY_KEY',
    'GEN_LABEL_KEY',
    'GEN_RESOURCE_KEY',
    'GEN_TIMESTAMP_KEY',
    'GEN_TRACE_KEY',
    'RECOMPUTED_LABEL_KEY',
    'RELATIVE_TIMESTAMP_FROM_START_KEY',
    # Encoding special tokens
    'EOT_ACTIVITY',
    'EOT_RESOURCE',
    'PADDING_ACTIVITY',
    'PADDING_RESOURCE',
    # Generation methods and their groupings
    'EXPECTED_LOG_COUNTS',
    'GENERATED_METHOD',
    'METHODS_FOR_CWD_RESOURCES',
    'METHODS_FOR_RESOURCE_PLOTS',
    'METHODS_FOR_TSNE',
    'METHODS_WITH_LABELS',
    'METHODS_WITH_RESOURCES',
    'Method',
    'REAL_LOG_METHODS',
    # Log distance measures
    'CONTROL_FLOW_MEASURES',
    'LOG_DISTANCE_MEASURES',
    'RESOURCE_MEASURES',
    'TIME_MEASURES',
]
