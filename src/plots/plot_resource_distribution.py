import os
import sys
from matplotlib import pyplot as plt
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets.utils import read_log
from src.datasets.utils import get_dataset_attributes_info


def plot_resource_distribution(
    original_log_path,
    generated_log_path,
    *,
    dataset_info,
    cwd_resource_to_role_mapping_file,
    output_path,
    output_filename,
):
    os.makedirs(output_path, exist_ok=True)

    # If provided, load the resource -> role mapping csv file
    if cwd_resource_to_role_mapping_file:
        print('[WARN] Plotting resource distribution considering ROLES instead of RESOURCES!')

        resource_role_mapping = pd.read_csv(cwd_resource_to_role_mapping_file, sep=',')

    # Load logs
    original_log = read_log(
        original_log_path,
        separator=dataset_info.csv_separator,
        verbose=False
    )

    generated_log = read_log(
        generated_log_path,
        separator=dataset_info.csv_separator,
        verbose=False
    )

    original_log[dataset_info.resource_key] = original_log[dataset_info.resource_key].astype(str)
    generated_log[dataset_info.resource_key] = generated_log[dataset_info.resource_key].astype(str)

    # If needed, map resources to roles
    if cwd_resource_to_role_mapping_file:
        # ... in the original log ...
        original_log = original_log.merge(
            resource_role_mapping,
            how='left',
            left_on=dataset_info.resource_key,
            right_on='user'
        )
        original_log = original_log.drop(columns=[dataset_info.resource_key, 'user'])
        original_log = original_log.rename(columns={'role': dataset_info.resource_key})

        # ... and in the generated log
        generated_log = generated_log.merge(
            resource_role_mapping,
            how='left',
            left_on=dataset_info.resource_key,
            right_on='user'
        )
        generated_log = generated_log.drop(columns=[dataset_info.resource_key, 'user'])
        generated_log = generated_log.rename(columns={'role': dataset_info.resource_key})

    if cwd_resource_to_role_mapping_file is None:
        resources = dataset_info.resources
        resources = sorted(resources)
    else:
        resources = list(set(resource_role_mapping['role'].tolist()))
        resources = sorted(resources, key=lambda x: int(x.split()[1])) # roles are written in this form 'Role 1', so we sort numerically by role number

    # From now on, 'resources' will be either actual resources, or roles if 'cwd_resource_to_role_mapping_file' was provided

    original_resource_distribution = original_log[dataset_info.resource_key].value_counts(normalize=True)
    generated_resource_distribution = generated_log[dataset_info.resource_key].value_counts(normalize=True)

    # add missing resources
    for resource in resources:
        if resource not in original_resource_distribution.keys().tolist():
            original_resource_distribution[resource] = 0

        if resource not in generated_resource_distribution.keys().tolist():
            generated_resource_distribution[resource] = 0

    original_resource_distribution = original_resource_distribution.sort_index()
    generated_resource_distribution = generated_resource_distribution.sort_index()


    original_resource_distribution_list = original_resource_distribution.tolist()
    generated_resource_distribution_list = generated_resource_distribution.tolist()

    assert len(resources) == len(original_resource_distribution_list) == len(generated_resource_distribution_list)

    # plot a single histogram with the two distributions
    fig, ax = plt.subplots()
    ax.bar(resources, original_resource_distribution_list, alpha=0.5, label='Original (train_log)', color='darkgreen')
    ax.bar(resources, generated_resource_distribution_list, alpha=0.5, label='Generated', color='red')
    ax.set_xlabel('Resource')
    ax.set_ylabel('Frequency')
    ax.legend()
    # plt.title('Resource distribution')
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(os.path.join(output_path, output_filename))

    plt.clf()
    plt.figure(figsize=plt.rcParams.get('figure.figsize'))
    plt.close(fig)



if __name__ == '__main__':
    import argparse

    from src.configs import build_dataset_info, load_config

    parser = argparse.ArgumentParser(
        description='Plot the resource distribution of a generated log against the training log.'
    )
    parser.add_argument('generated_log', help='Path to the generated log.')
    parser.add_argument('-d', '--dataset', dest='dataset', required=True,
                        help='Name of the dataset, i.e. a file in configs/datasets.')
    parser.add_argument('-o', '--output', dest='output_path', default=None,
                        help='Folder to save the plot into.')
    parser.add_argument('--roles', dest='mapping_file', default=None,
                        help='resource -> role mapping csv. Plots roles instead of resources.')
    args = parser.parse_args()

    config = load_config(args)
    dataset_info = build_dataset_info(config)

    plot_resource_distribution(
        dataset_info.train,
        args.generated_log,
        dataset_info=dataset_info,
        cwd_resource_to_role_mapping_file=args.mapping_file,
        output_path=config.paths.output,
        output_filename='resource-distribution.png',
    )