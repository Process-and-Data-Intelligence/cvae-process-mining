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
