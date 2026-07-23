"""
Everything the pipeline needs to know about a dataset, fully resolved.

Part of it comes from configuration (`configs/datasets/<name>.yaml`), the rest is
derived from the event log itself, so that dataset-dependent values never have to be
maintained by hand.
"""
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict

from src.configs.schema import Config
from src.constants import RELATIVE_TIMESTAMP_FROM_START_KEY
from src.datasets.utils import get_dataset_attributes_info


class DatasetInfo(BaseModel):
    """Immutable, fully resolved description of the dataset being used."""
    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str
    csv_separator: str

    # Column names of the event log
    activity_key: str
    resource_key: str
    trace_key: str
    label_key: str
    timestamp_key: str

    # Log files
    full: Path
    train: Path
    val: Path
    test: Path

    # Derived from the log
    # Longest trace, plus one slot for the end-of-trace activity
    max_trace_length: int
    activities: List[str]
    # Number of activities, plus one for the end-of-trace activity
    num_activities: int
    resources: List[str]
    # Number of resources, plus one for the end-of-trace resource
    num_resources: int
    labels: List[str]
    num_labels: int
    # Name, type and value range of each trace attribute fed to the model
    trace_attributes: List[Dict[str, Any]]
    # Size of the condition vector: the number of labels, or 0 for a plain VAE
    c_dim: int


def build_dataset_info(config: Config) -> DatasetInfo:
    """Read the full log once and derive everything that depends on the dataset."""
    dataset = config.dataset
    folder = config.paths.datasets / dataset.name

    full = folder / f'{dataset.name}.csv'
    trace_attributes = [RELATIVE_TIMESTAMP_FROM_START_KEY] + dataset.trace_attributes

    attributes_info = get_dataset_attributes_info(
        full,
        activity_key=dataset.keys.activity,
        label_key=dataset.keys.label,
        trace_key=dataset.keys.trace,
        resource_key=dataset.keys.resource,
        trace_attributes=trace_attributes,
        separator=dataset.csv_separator,
    )

    max_trace_length = dataset.max_trace_length or attributes_info['max_trace_length']
    num_labels = len(attributes_info['labels'])

    return DatasetInfo(
        name=dataset.name,
        csv_separator=dataset.csv_separator,

        activity_key=dataset.keys.activity,
        resource_key=dataset.keys.resource,
        trace_key=dataset.keys.trace,
        label_key=dataset.keys.label,
        timestamp_key=dataset.keys.timestamp,

        full=full,
        train=folder / f'{dataset.name}_TRAIN.csv',
        val=folder / f'{dataset.name}_VAL.csv',
        test=folder / f'{dataset.name}_TEST.csv',

        max_trace_length=max_trace_length + 1,
        activities=attributes_info['activities'],
        num_activities=len(attributes_info['activities']) + 1,
        resources=attributes_info['resources'],
        num_resources=len(attributes_info['resources']) + 1,
        labels=attributes_info['labels'],
        num_labels=num_labels,
        trace_attributes=attributes_info['trace_attributes'],
        c_dim=num_labels if config.model.is_conditional else 0,
    )
