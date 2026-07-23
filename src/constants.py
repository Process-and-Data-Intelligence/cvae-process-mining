"""
Structural constants of the pipeline.

These are not configuration: they describe the fixed vocabulary the code speaks
(the standard pm4py column names, the set of generation methods we compare against)
and must stay identical across every run.
"""
from enum import Enum

# Column names used by the logs we generate and by every log produced by the
# baseline methods, which all follow the pm4py naming convention.
GEN_TRACE_KEY = 'case:concept:name'
GEN_ACTIVITY_KEY = 'concept:name'
GEN_RESOURCE_KEY = 'org:resource'
GEN_TIMESTAMP_KEY = 'time:timestamp'
GEN_LABEL_KEY = 'case:label'

# Special tokens appended to the activity and resource vocabularies. They are part of
# the encoding, not of the data, and are identical for every dataset and every split.
EOT_ACTIVITY = 'EOT'
PADDING_ACTIVITY = 'PAD'
EOT_RESOURCE = 'EOT-RES'
PADDING_RESOURCE = 'PAD-RES'

# Trace attribute added by scripts/preprocess_log.py and always fed to the model.
RELATIVE_TIMESTAMP_FROM_START_KEY = 'relative_timestamp_from_start'

# Column holding the label recomputed on generated data.
RECOMPUTED_LABEL_KEY = 'recomputed_label'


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

# Log distance measures supported by evaluation/compute_log_distance_measure.py.
LOG_DISTANCE_MEASURES = (
    'cfld', 'ngram_2', 'ngram_3', 'ngram_4', 'ngram_5',
    'aed', 'cad', 'ced', 'red', 'ctd', 'cwd',
)

# Grouping used when splitting the boxplots into control-flow / time / resource views.
CONTROL_FLOW_MEASURES = frozenset({'conformance', 'cfld', 'ngram_2', 'ngram_3', 'ngram_4', 'ngram_5'})
TIME_MEASURES = frozenset({'aed', 'cad', 'ced', 'red', 'ctd'})
RESOURCE_MEASURES = frozenset({'cwd', 'cwd_resources'})
