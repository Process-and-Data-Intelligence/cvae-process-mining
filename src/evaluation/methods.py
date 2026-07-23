from enum import Enum


class Method(str, Enum):
    """
    A log generation method we evaluate.

    The value is the name used in configuration files and is also the name of the
    sub-directory of `paths.input` the logs of that method are read from.
    """
    CVAE = 'cvae'
    OLD_CVAE = 'old_cvae'
    LOG_3 = 'log_3'
    LSTM_1 = 'lstm_1'
    LSTM_2 = 'lstm_2'
    TRANSFORMER_1 = 'transformer_1'
    TRANSFORMER_2 = 'transformer_2'
    PROCESSGAN_1 = 'processgan_1'
    PROCESSGAN_2 = 'processgan_2'

    @property
    def key(self) -> str:
        """Short name used in output files and plot legends."""
        return _METHOD_KEYS[self]

    def __str__(self) -> str:
        return self.value


_METHOD_KEYS = {
    Method.CVAE: 'CVAE',
    Method.OLD_CVAE: 'OLD_CVAE',
    Method.LOG_3: 'LOG_3',
    Method.LSTM_1: 'LSTM_1',
    Method.LSTM_2: 'LSTM_2',
    Method.TRANSFORMER_1: 'PT_1',
    Method.TRANSFORMER_2: 'PT_2',
    Method.PROCESSGAN_1: 'PG_1',
    Method.PROCESSGAN_2: 'PG_2',
}

# The only method whose logs we produce ourselves; every other method is read from disk.
GENERATED_METHOD = Method.CVAE

# Real event logs, which use the dataset column names rather than the pm4py ones.
REAL_LOG_METHODS = frozenset({Method.LOG_3})

# Methods that emit a label per trace. Metrics filtered by label cannot be computed
# for the others.
METHODS_WITH_LABELS = frozenset(
    set(Method) - {Method.LSTM_1, Method.TRANSFORMER_1, Method.PROCESSGAN_1}
)

# Methods that emit a resource (or a role) per event, required by the CWD measure.
METHODS_WITH_RESOURCES = frozenset({
    Method.LOG_3, Method.CVAE, Method.LSTM_1, Method.LSTM_2,
})

# CWD comparing raw resources rather than roles is only meaningful between logs that
# share the same resource vocabulary.
METHODS_FOR_CWD_RESOURCES = frozenset({Method.LOG_3, Method.CVAE})

# Methods whose latent space we inspect with t-SNE.
METHODS_FOR_TSNE = frozenset({Method.CVAE, Method.OLD_CVAE})

# Methods for which resource-related plots are produced.
METHODS_FOR_RESOURCE_PLOTS = frozenset({Method.CVAE})

# Number of logs each method is expected to provide, when it is fixed by construction.
EXPECTED_LOG_COUNTS = {
    Method.LOG_3: frozenset({3, 12}),
    Method.PROCESSGAN_1: frozenset({3, 4}),
    Method.PROCESSGAN_2: frozenset({3, 4}),
}
