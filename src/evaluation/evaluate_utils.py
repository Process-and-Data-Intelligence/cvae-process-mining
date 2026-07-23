import glob
import os
import time
from typing import Dict, List

from matplotlib import pyplot as plt

from src.evaluation.utils.generate_log import generate_log
from src.evaluation.utils.recompute_labels_on_generated_data import recompute_labels_on_generated_data
from src.evaluation.utils.compute_conformance import compute_conformance
from src.evaluation.utils.compute_log_distance_measure import compute_log_distance_measure
from src.plots.plot_boxplots import plot_boxplots
from src.plots.plot_tsne import plot_tsne
from src.plots.plot_trace_length_distribution import plot_trace_length_distribution
from src.evaluation.utils.compute_variant_stats import compute_variant_stats
from src.plots.plot_activity_duration_distributions import plot_activity_duration_distributions
from src.plots.plot_resource_distribution import plot_resource_distribution
from src.plots.plot_activity_distribution_by_resource import plot_activity_distribution_by_resource
from src.plots.plot_trace_attribute_distributions import plot_trace_attribute_distributions

from evaluation.utils.conformance import discover_declare_model
from src.configs import (
    CONTROL_FLOW_MEASURES,
    DatasetInfo,
    EvalConfig,
    EXPECTED_LOG_COUNTS,
    GEN_ACTIVITY_KEY,
    GEN_RESOURCE_KEY,
    GEN_TRACE_KEY,
    GENERATED_METHOD,
    METHODS_FOR_CWD_RESOURCES,
    METHODS_FOR_RESOURCE_PLOTS,
    METHODS_FOR_TSNE,
    METHODS_WITH_LABELS,
    METHODS_WITH_RESOURCES,
    REAL_LOG_METHODS,
    RESOURCE_MEASURES,
    TIME_MEASURES,
    Method,
)
from src.datasets.utils import save_dict_to_json

plt.set_loglevel('warning')

#: Name given to the unfiltered log in output files.
FULL = 'full'


def by_key(results: Dict[Method, object]) -> dict:
    """Turn a dict keyed by method into the short names used in output files."""
    return {method.key: value for method, value in results.items()}


def generated_log_keys(method: Method, dataset_info: DatasetInfo):
    """
    Column names of the logs of a method.

    Real logs keep the column names of the dataset, everything we or the baselines
    generate follows the pm4py naming convention.
    """
    if method in REAL_LOG_METHODS:
        return dataset_info.trace_key, dataset_info.activity_key, dataset_info.resource_key

    return GEN_TRACE_KEY, GEN_ACTIVITY_KEY, GEN_RESOURCE_KEY


def collect_log_paths(model, config: EvalConfig, dataset_info: DatasetInfo) -> Dict[Method, List[str]]:
    """
    Gather the logs to evaluate, one list per method.

    The logs of our own model are generated now unless `evaluation.generation` is
    disabled, in which case the ones already on disk are reused. Every other method is
    read from its sub-folder of `paths.input`.
    """
    evaluation = config.evaluation
    output_path = config.paths.output
    generated_dir = output_path / 'gen'

    log_paths = {method: [] for method in evaluation.methods}

    if GENERATED_METHOD in log_paths:
        if evaluation.generation is None:
            log_paths[GENERATED_METHOD] = glob.glob(os.path.join(generated_dir, '*.csv'))
        else:
            start_time = time.time()

            for i in range(evaluation.generation.num_generations):
                print(f'Generating log {i + 1}/{evaluation.generation.num_generations}')
                log_paths[GENERATED_METHOD].append(generate_log(
                    model,
                    labels=evaluation.generation.labels,
                    dataset_info=dataset_info,
                    output_path=generated_dir,
                    output_name=f'gen{i + 1}',
                ))

            with open(output_path / 'generation_time.txt', mode='w') as f:
                f.write(str(time.time() - start_time))

    for method in log_paths:
        if method is GENERATED_METHOD:
            continue

        log_paths[method] = glob.glob(os.path.join(config.paths.input, method.value, '*.csv'))

    check_log_counts(log_paths)

    return log_paths


def check_log_counts(log_paths: Dict[Method, List[str]]) -> None:
    """Fail early when a method provides an unusable number of logs."""
    for method, paths in log_paths.items():
        if not paths:
            raise ValueError(f'no log found for method {method.value!r}')

        expected = EXPECTED_LOG_COUNTS.get(method)

        if expected is not None and len(paths) not in expected:
            raise ValueError(
                f'method {method.value!r} provides {len(paths)} logs, '
                f'expected one of {sorted(expected)}'
            )

    # Metrics are compared across methods, so they must all provide the same number of
    # logs, except for the methods whose count is fixed by construction.
    comparable = {
        method: len(paths) for method, paths in log_paths.items()
        if method not in EXPECTED_LOG_COUNTS
    }

    if len(set(comparable.values())) > 1:
        raise ValueError(
            f'methods provide a different number of logs, so their metrics are not '
            f'comparable: {({m.value: n for m, n in comparable.items()})}'
        )


def recompute_labels(config: EvalConfig, dataset_info: DatasetInfo, log_paths) -> None:
    """Relabel the generated traces to measure how faithful the conditioning is."""
    output_path = config.paths.output / 'recomputed-labels'
    output_path.mkdir(parents=True, exist_ok=True)

    for method, paths in log_paths.items():
        if method in REAL_LOG_METHODS:
            continue

        print(f'Recomputing labels on generated data with {method.key}...')

        results = recompute_labels_on_generated_data(
            dataset_info.labels,
            paths,
            log_name=dataset_info.name,
            csv_separator=dataset_info.csv_separator,
            generated_label_is_present=method in METHODS_WITH_LABELS,
        )
        save_dict_to_json(results, filepath=output_path / f'recomputed-labels-{method.key}.json')


def compute_conformances(config: EvalConfig, dataset_info: DatasetInfo, log_paths, filter_log_by):
    """Discover a Declare model on the full log and check every generated log against it."""
    conformance = config.evaluation.metrics.conformance
    output_path = config.paths.output / 'conformance'

    declare_model_path = discover_declare_model(
        dataset_info.full,
        log_csv_separator=dataset_info.csv_separator,
        case_key=dataset_info.trace_key,
        activity_key=dataset_info.activity_key,
        output_path=output_path,
        consider_vacuity=conformance.consider_vacuity,
        min_support=conformance.min_support,
        itemsets_support=conformance.itemsets_support,
        max_declare_cardinality=conformance.max_declare_cardinality,
        filter_log_by=filter_log_by,
    )

    filter_name = filter_log_by or FULL
    results = {}

    for method, paths in log_paths.items():
        if filter_log_by is not None and method not in METHODS_WITH_LABELS:
            continue

        results[method] = []

        for i, log_path in enumerate(paths):
            output_name = f'gen_{method.key}_{filter_name}_{i + 1}'

            try:
                value = compute_conformance(
                    log_path,
                    declare_model_path,
                    output_path=output_path,
                    output_name=output_name,
                    dataset_info=dataset_info,
                    filter_log_by=filter_log_by,
                    consider_vacuity=conformance.consider_vacuity,
                )
            except Exception as e:
                print(f'Error computing conformance for {method.key} {i + 1}: {e}\nTrying with .xes log...')
                value = compute_conformance(
                    log_path.replace('.csv', '.xes'),
                    declare_model_path,
                    output_path=output_path,
                    output_name=output_name,
                    dataset_info=dataset_info,
                    filter_log_by=filter_log_by,
                    consider_vacuity=conformance.consider_vacuity,
                )

            results[method].append(value)

    return results


def compute_measure(config: EvalConfig, dataset_info: DatasetInfo, log_paths, measure,
                    filter_log_by, convert_resources_to_roles=True):
    """Compute one log distance measure for every method that supports it."""
    log_distances = config.evaluation.metrics.log_distances
    eligible = METHODS_FOR_CWD_RESOURCES if not convert_resources_to_roles else None
    results = {}

    for method, paths in log_paths.items():
        if filter_log_by is not None and method not in METHODS_WITH_LABELS:
            continue

        if measure == 'cwd' and method not in METHODS_WITH_RESOURCES:
            continue

        if eligible is not None and method not in eligible:
            continue

        trace_key, activity_key, resource_key = generated_log_keys(method, dataset_info)
        results[method] = [
            compute_log_distance_measure(
                dataset_info.test,
                log_path,
                dataset_info,
                measure=measure,
                method=method,
                filter_log_by=filter_log_by,
                cwd_resource_to_role_mapping_file=log_distances.cwd_resource_to_role_mapping_file,
                cwd_convert_resources_to_roles=convert_resources_to_roles,
                gen_log_trace_key=trace_key,
                gen_log_activity_key=activity_key,
                gen_resource_key=resource_key,
            )
            for log_path in paths
        ]

    return results


def compute_metrics(config: EvalConfig, dataset_info: DatasetInfo, log_paths) -> dict:
    """
    Compute every enabled metric, once on the full logs and once per label to filter by.

    Returns a mapping from filter name to a mapping from metric name to per-method values.
    """
    metrics = config.evaluation.metrics
    output_path = config.paths.output
    log_distances = metrics.log_distances

    filters = [None] + (log_distances.also_filtered_by if log_distances else [])
    all_results = {}

    for filter_log_by in filters:
        filter_name = filter_log_by or FULL
        results = {}

        if metrics.conformance is not None:
            print(f'Computing conformance for log filtered by {filter_log_by}...')
            results['conformance'] = compute_conformances(
                config, dataset_info, log_paths, filter_log_by
            )
            save_dict_to_json(
                by_key(results['conformance']),
                filepath=output_path / f'conformance-{filter_name}.json',
            )

        for measure in (log_distances.measures if log_distances else []):
            print(f'Computing {measure} for log filtered by {filter_log_by}...')
            results[measure] = compute_measure(
                config, dataset_info, log_paths, measure, filter_log_by
            )
            save_dict_to_json(
                by_key(results[measure]),
                filepath=output_path / f'{measure}-{filter_name}.json',
            )

        # CWD normally compares roles. Recomputing it on raw resources tells us how
        # well the resources themselves are reproduced.
        if log_distances and 'cwd' in log_distances.measures:
            print(f'Computing cwd_resources for log filtered by {filter_log_by}...')
            results['cwd_resources'] = compute_measure(
                config, dataset_info, log_paths, 'cwd', filter_log_by,
                convert_resources_to_roles=False,
            )
            save_dict_to_json(
                by_key(results['cwd_resources']),
                filepath=output_path / f'cwd_resources-{filter_name}.json',
            )

        save_dict_to_json(
            {name: by_key(values) for name, values in results.items()},
            filepath=output_path / f'log_distance_measures-{filter_name}.json',
        )

        all_results[filter_name] = results

    return all_results


def plot_metric_boxplots(config: EvalConfig, metrics: dict) -> None:
    """Plot the metrics as boxplots, both all together and grouped by what they measure."""
    output_path = config.paths.output

    for filter_name, results in metrics.items():
        print(f'Plotting boxplots for log filtered by {filter_name}...')

        results = {name: by_key(values) for name, values in results.items()}
        groups = {
            'cf': CONTROL_FLOW_MEASURES,
            'ts': TIME_MEASURES,
            'resource': RESOURCE_MEASURES,
        }

        if results:
            plot_boxplots(
                results,
                output_path=output_path,
                output_filename=f'log_distance_measures-{filter_name}.png',
            )

        for prefix, measures in groups.items():
            group = {name: values for name, values in results.items() if name in measures}

            if group:
                plot_boxplots(
                    group,
                    output_path=output_path,
                    output_filename=f'{prefix}_log_distance_measures-{filter_name}.png',
                )


def make_plots(config: EvalConfig, dataset_info: DatasetInfo, log_paths) -> None:
    """Produce every enabled plot."""
    plots = config.evaluation.plots
    output_path = config.paths.output

    if plots.tsne is not None:
        print('Plotting t-SNE...')

        for method, paths in log_paths.items():
            if method not in METHODS_FOR_TSNE:
                continue

            for i, log_path in enumerate(paths):
                for consider_timestamps in [True, False]:
                    suffix = 'ts' if consider_timestamps else 'no-ts'

                    plot_tsne(
                        dataset_info.test,
                        log_path,
                        dataset_info=dataset_info,
                        consider_timestamps=consider_timestamps,
                        perplexity=plots.tsne.perplexity,
                        max_original=plots.tsne.max_original,
                        max_generated=plots.tsne.max_generated,
                        output_path=output_path / 'tsne',
                        plot_filename=f'tsne-plot-gen-{method.key}-{suffix}-{i + 1}.png',
                        plot_title=f'T-SNE Gen {method.key} {i + 1}',
                        seed=config.seed,
                    )

    if plots.trace_length_distribution:
        print('Plotting trace length distributions...')

        for method, paths in log_paths.items():
            if method in REAL_LOG_METHODS:
                continue

            trace_key, _, _ = generated_log_keys(method, dataset_info)

            for i, log_path in enumerate(paths):
                plot_trace_length_distribution(
                    dataset_info.test,
                    log_path,
                    dataset_info=dataset_info,
                    generated_log_trace_key=trace_key,
                    output_path=output_path / 'trace-length-distributions',
                    output_filename=f'trace-length-distribution-gen-{method.key}-{i + 1}.png',
                )

    if plots.activity_durations is not None:
        print('Plotting activity duration distributions...')

        for method, paths in log_paths.items():
            if method in REAL_LOG_METHODS:
                continue

            trace_key, activity_key, _ = generated_log_keys(method, dataset_info)

            for i, log_path in enumerate(paths):
                plot_activity_duration_distributions(
                    [dataset_info.test, log_path],
                    dataset_info,
                    output_path=output_path / 'activity-duration-distributions',
                    output_filename=f'activity-duration-distributions-gen-{method.key}-{i + 1}.png',
                    filter_by_label=plots.activity_durations.filter_by_label,
                    case_col_name=[dataset_info.trace_key, trace_key],
                    activity_col_name=[dataset_info.activity_key, activity_key],
                )

    if plots.resource_distribution is not None:
        print('Plotting resource distributions...')

        mapping_file = (
            config.evaluation.metrics.log_distances.cwd_resource_to_role_mapping_file
            if plots.resource_distribution.as_roles else None
        )

        for method, paths in log_paths.items():
            if method not in METHODS_FOR_RESOURCE_PLOTS:
                continue

            for i, log_path in enumerate(paths):
                plot_resource_distribution(
                    dataset_info.train,
                    log_path,
                    dataset_info=dataset_info,
                    cwd_resource_to_role_mapping_file=mapping_file,
                    output_path=output_path / 'resource-distributions',
                    output_filename=f'resource-distribution-gen-{method.key}-{i + 1}.png',
                )

    if plots.activity_by_resource_distribution:
        print('Plotting activity by resource distributions...')

        for method, paths in log_paths.items():
            if method not in METHODS_FOR_RESOURCE_PLOTS:
                continue

            for i, log_path in enumerate(paths):
                plot_activity_distribution_by_resource(
                    dataset_info.test,
                    log_path,
                    dataset_info=dataset_info,
                    output_path=output_path / 'activity-by-resource-distributions',
                    output_filename=f'activity-by-resource-distribution-gen-{method.key}-{i + 1}.png',
                )

    if plots.trace_attribute_bins:
        print('Plotting trace attribute distributions...')

        bins = {name: attribute_bins.edges for name, attribute_bins in plots.trace_attribute_bins.items()}

        for i, log_path in enumerate(log_paths.get(GENERATED_METHOD, [])):
            plot_trace_attribute_distributions(
                dataset_info.test,
                log_path,
                trace_attributes=bins,
                csv_separator=dataset_info.csv_separator,
                output_path=output_path / 'trace-attribute-distributions',
                output_filename=f'trace-attribute-distributions-gen-{GENERATED_METHOD.key}-{i + 1}.png',
                original_log_trace_key=dataset_info.trace_key,
                generated_log_trace_key=GEN_TRACE_KEY,
            )


def evaluate_generation(model, config: EvalConfig, dataset_info: DatasetInfo) -> None:
    """Generate logs with the given model and evaluate them against the test log."""
    model.eval()

    config.paths.output.mkdir(parents=True, exist_ok=True)

    log_paths = collect_log_paths(model, config, dataset_info)

    if config.evaluation.recompute_labels:
        recompute_labels(config, dataset_info, log_paths)

    if config.evaluation.metrics is not None:
        metrics = compute_metrics(config, dataset_info, log_paths)

        if config.evaluation.plots.boxplots:
            plot_metric_boxplots(config, metrics)

    make_plots(config, dataset_info, log_paths)
