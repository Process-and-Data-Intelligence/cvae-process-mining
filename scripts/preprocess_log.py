import sys
import os
import time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets.utils import read_log

def add_trace_attribute_relative_timestamp_to_first_activity(
    log, *, trace_key, timestamp_key, custom_timestamp_key):
    
    traces = list(log.groupby(trace_key).groups.values())
    log[custom_timestamp_key] = 0.0
    
    # get ts of first activity in the log
    lowest_timestamp = log[timestamp_key].min()

    for t in traces:
        # get ts of first activity in trace
        lowest_timestamp_trace = log.iloc[t][timestamp_key].min()
        # compute diff between first activity in trace and first activity in log
        custom_timestamp = (lowest_timestamp_trace - lowest_timestamp).total_seconds() / 60.0

        log.loc[t, custom_timestamp_key] = custom_timestamp

    return log


def add_relative_timestamp_between_activities(
    log, *, trace_key, timestamp_key, custom_timestamp_key):
    
    traces = list(log.groupby(trace_key).groups.values())
    log[custom_timestamp_key] = 0.0

    for t in traces:
        for n, a in enumerate(t):
            if n == 0:
                log.loc[a, custom_timestamp_key] = 0.0
                continue

            log.loc[a, custom_timestamp_key] = (log.iloc[t[n]][timestamp_key] - log.iloc[t[n-1]][timestamp_key]).total_seconds() / 60.0

    return log



if __name__ == '__main__':
    import argparse

    from src.configs import load_config
    from src.constants import GEN_TIMESTAMP_KEY, RELATIVE_TIMESTAMP_FROM_START_KEY

    parser = argparse.ArgumentParser(
        description='Turn the absolute timestamps of a raw log into the relative ones the model consumes.'
    )
    parser.add_argument('-d', '--dataset', dest='dataset', required=True,
                        help='Name of the dataset, i.e. a file in configs/datasets.')
    parser.add_argument('--datasets-dir', dest='datasets_dir', default=None,
                        help='Folder holding one sub-folder per dataset.')
    parser.add_argument('--input', default=None,
                        help='Log to preprocess. Defaults to <datasets>/<name>/<name>_original.csv.')
    parser.add_argument('--plot', action='store_true',
                        help='Show a histogram of the two computed timestamps.')
    args = parser.parse_args()

    config = load_config(args)
    dataset = config.dataset
    folder = config.paths.datasets / dataset.name
    input_path = args.input or folder / f'{dataset.name}_original.csv'
    output_path = folder / f'{dataset.name}_pp.csv'

    start_time = time.time()

    log = read_log(input_path, separator=dataset.csv_separator, verbose=False)

    log = add_trace_attribute_relative_timestamp_to_first_activity(
        log,
        trace_key=dataset.keys.trace,
        timestamp_key=GEN_TIMESTAMP_KEY,
        custom_timestamp_key=RELATIVE_TIMESTAMP_FROM_START_KEY,
    )
    log = add_relative_timestamp_between_activities(
        log,
        trace_key=dataset.keys.trace,
        timestamp_key=GEN_TIMESTAMP_KEY,
        custom_timestamp_key=dataset.keys.timestamp,
    )

    log.to_csv(output_path, sep=dataset.csv_separator, index=False)

    print(f'Preprocessed log saved at {output_path}')
    print(f'Execution time: {time.time() - start_time} seconds')

    if args.plot:
        import matplotlib.pyplot as plt

        for key in [RELATIVE_TIMESTAMP_FROM_START_KEY, dataset.keys.timestamp]:
            plt.hist(log[key], bins=50)
            plt.xlabel(key)
            plt.ylabel('Frequency')
            plt.title(f'Histogram of {key}')
            plt.show()
