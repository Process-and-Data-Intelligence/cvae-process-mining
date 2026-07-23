from typing import ClassVar, Literal, Tuple

from src.configs.config_base import Section, Tunable


class TraceCVAEConfig(Section):
    #: Selects this architecture; the discriminator when more than one is registered.
    architecture: Literal['trace_cvae']
    #: 'cvae' conditions generation on the trace label, 'vae' does not.
    type: Literal['cvae', 'vae']
    num_lstm_layers: Tunable[int]
    attribute_embedding_dim: Tunable[int]
    activity_embedding_dim: Tunable[int]
    resource_embedding_dim: Tunable[int]
    control_flow_dim: Tunable[int]
    z_dim: Tunable[int]
    dropout_p: Tunable[float]

    #: Fields Ray Tune may grid search over; everything else is fixed per run.
    TUNABLE_FIELDS: ClassVar[Tuple[str, ...]] = (
        'num_lstm_layers',
        'attribute_embedding_dim',
        'activity_embedding_dim',
        'resource_embedding_dim',
        'control_flow_dim',
        'z_dim',
        'dropout_p',
    )

    @property
    def is_conditional(self) -> bool:
        return self.type == 'cvae'
