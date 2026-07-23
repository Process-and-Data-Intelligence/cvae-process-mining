# Log distance measures supported by evaluation/compute_log_distance_measure.py.
LOG_DISTANCE_MEASURES = (
    'cfld', 'ngram_2', 'ngram_3', 'ngram_4', 'ngram_5',
    'aed', 'cad', 'ced', 'red', 'ctd', 'cwd',
)

# Grouping used when splitting the boxplots into control-flow / time / resource views.
CONTROL_FLOW_MEASURES = frozenset({'conformance', 'cfld', 'ngram_2', 'ngram_3', 'ngram_4', 'ngram_5'})
TIME_MEASURES = frozenset({'aed', 'cad', 'ced', 'red', 'ctd'})
RESOURCE_MEASURES = frozenset({'cwd', 'cwd_resources'})
