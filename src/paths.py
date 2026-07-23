from pathlib import Path

# Repository root, i.e. the directory containing `src/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIGS_DIR = PROJECT_ROOT / 'configs'
DEFAULT_CONFIG_FILE = CONFIGS_DIR / 'default.yaml'
USER_CONFIG_FILE = CONFIGS_DIR / 'config.yaml'
DATASET_CONFIGS_DIR = CONFIGS_DIR / 'datasets'


def resolve_path(path) -> Path:
    """
    Resolve a path coming from the configuration.

    Absolute paths are kept as they are, relative ones are interpreted against the
    repository root so that configuration files stay portable across machines.
    """
    path = Path(path).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()
