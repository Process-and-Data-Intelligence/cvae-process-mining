import pm4py
import pandas as pd
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from os import devnull
from pathlib import Path
from typing import Optional, Union

from src.logs.keys import GEN_TIMESTAMP_KEY


@contextmanager
def suppress_stdout_stderr():
    """A context manager that redirects stdout and stderr to devnull"""
    with open(devnull, 'w') as fnull:
        with redirect_stderr(fnull) as err, redirect_stdout(fnull) as out:
            yield (err, out)


def read_log(
    dataset_path: Union[str, Path],
    *,
    separator: str,
    timestamp_key: str = GEN_TIMESTAMP_KEY,
    verbose: bool = True
):
    """Read xes or csv logs"""
    dataset_path = Path(dataset_path)

    with suppress_stdout_stderr() if verbose is False else nullcontext():
        if dataset_path.suffix == '.xes':
            log = pm4py.read_xes(str(dataset_path))
        elif dataset_path.suffix == '.csv':
            log = pd.read_csv(dataset_path, sep=separator)
            log[timestamp_key] = pd.to_datetime(log[timestamp_key], format='mixed')
        else:
            raise ValueError(f'Unsupported file extension: {dataset_path.suffix}')

    return log


def write_log(
    log: pd.DataFrame,
    path: Union[str, Path],
    *,
    separator: Optional[str] = None,
    index: bool = True,
    case_id_key: Optional[str] = None,
):
    """Write a log to xes or csv, mirroring the format detection of read_log."""
    path = Path(path)

    if path.suffix == '.xes':
        kwargs = {} if case_id_key is None else {'case_id_key': case_id_key}
        pm4py.write_xes(log, str(path), **kwargs)
    elif path.suffix == '.csv':
        if separator is None:
            raise ValueError('separator is required to write a csv log')
        log.to_csv(path, sep=separator, index=index)
    else:
        raise ValueError(f'Unsupported file extension: {path.suffix}')

    return path
