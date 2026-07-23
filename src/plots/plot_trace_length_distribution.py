import os
import torch
import matplotlib
from matplotlib import pyplot as plt

from src.logs.io import read_log

def plot_trace_length_distribution(
    original_dataset_path,
    generated_log_path,
    *,
    dataset_info,
    generated_log_trace_key,
    output_path,
    output_filename,
):
    """
    Plot a histogram of trace lengths for original and generated datasets
    """
    os.makedirs(output_path, exist_ok=True)

    # choose csv version of log
    generated_log_path = str(generated_log_path).replace('.xes', '.csv', 1)

    original_log = read_log(original_dataset_path, separator=dataset_info.csv_separator, verbose=False)
    original_log_grouped_counts = original_log.groupby(dataset_info.trace_key).size().reset_index(name='counts')
    original_log_lens = original_log_grouped_counts['counts'].tolist()
    original_log_lens = [v if v <= dataset_info.max_trace_length else dataset_info.max_trace_length for v in original_log_lens] # trim longer traces in original log

    generated_log = read_log(generated_log_path, separator=dataset_info.csv_separator, verbose=False)
    generated_log_grouped_counts = generated_log.groupby(generated_log_trace_key).size().reset_index(name='counts')
    generated_log_lens = generated_log_grouped_counts['counts'].tolist()

    matplotlib.use('agg')
    plt.clf()

    bins = [i for i in range(dataset_info.max_trace_length)]
    plt.hist(original_log_lens, bins=bins, label=f'Original', color='blue', alpha=0.5, density=False)
    plt.hist(generated_log_lens, bins=bins, label='Generated', color='red', alpha=0.5, density=False)

    plt.title('Trace length distribution')
    plt.xlabel('Trace length')
    plt.ylabel('Num of traces')
    plt.legend(loc='upper right')

    plt.savefig(os.path.join(output_path, output_filename))