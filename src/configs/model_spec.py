from typing import TYPE_CHECKING, Any, Dict, List
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from src.configs.dataset_info import DatasetInfo

#: Hyperparameters that define the architecture: the model half of the Ray Tune space.
ARCHITECTURE_HYPERPARAMETERS = (
    'num_lstm_layers',
    'attribute_embedding_dim',
    'activity_embedding_dim',
    'resource_embedding_dim',
    'control_flow_dim',
    'z_dim',
    'dropout_p',
)


class ModelSpec(BaseModel):
    """Immutable, fully resolved description of the model to build."""
    model_config = ConfigDict(frozen=True, extra='forbid')

    # Derived from the dataset.
    #: Name, type and value range of each trace attribute fed to the model.
    trace_attributes: List[Dict[str, Any]]
    #: Number of activities, plus one for the end-of-trace activity.
    num_activities: int
    #: Number of resources, plus one for the end-of-trace resource.
    num_resources: int
    #: Longest trace, plus one slot for the end-of-trace activity.
    max_trace_length: int
    #: Size of the condition vector: the number of labels, or 0 for a plain VAE.
    c_dim: int

    # Architecture.
    num_lstm_layers: int
    attribute_embedding_dim: int
    activity_embedding_dim: int
    resource_embedding_dim: int
    control_flow_dim: int
    z_dim: int
    dropout_p: float

    @property
    def is_conditional(self) -> bool:
        return self.c_dim > 0

    @property
    def total_attribute_embedding_dim(self) -> int:
        """Width of the concatenated trace attribute embeddings."""
        total = 0

        for trace_attribute in self.trace_attributes:
            if trace_attribute['type'] == 'categorical':
                total += self.attribute_embedding_dim
            elif trace_attribute['type'] == 'numerical':
                total += 1
            else:
                raise Exception(f'Unknown trace attribute type: {trace_attribute["type"]}')

        return total

    @property
    def has_trace_attributes(self) -> bool:
        return self.total_attribute_embedding_dim > 0

    @property
    def compressed_attribute_dim(self) -> int:
        """Width of the trace attribute representation, once compressed."""
        return self.total_attribute_embedding_dim // 2

    @property
    def trace_repr_dim(self) -> int:
        """Width of the trace representation: its attributes and its control flow."""
        return self.compressed_attribute_dim + self.control_flow_dim

    @property
    def event_dim(self) -> int:
        """Width of one event as fed to the encoder LSTM: activity, resource, timestamp."""
        return self.activity_embedding_dim + self.resource_embedding_dim + 1

    @classmethod
    def build(cls, dataset_info: 'DatasetInfo', params: dict) -> 'ModelSpec':
        """
        Resolve the architecture of one run.

        `params` is the configuration of a Ray Tune trial, so it also carries
        hyperparameters that do not shape the model, such as the learning rate.
        """
        return cls(
            trace_attributes=dataset_info.trace_attributes,
            num_activities=dataset_info.num_activities,
            num_resources=dataset_info.num_resources,
            max_trace_length=dataset_info.max_trace_length,
            c_dim=dataset_info.c_dim,
            **{name: params[name] for name in ARCHITECTURE_HYPERPARAMETERS},
        )
