import torch
import datetime
import sys
import os
import pm4py
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.preprocess_log import add_relative_timestamp_between_activities, add_trace_attribute_relative_timestamp_to_first_activity
from src.constants import (
    EOT_ACTIVITY,
    GEN_ACTIVITY_KEY,
    GEN_LABEL_KEY,
    GEN_RESOURCE_KEY,
    GEN_TIMESTAMP_KEY,
    GEN_TRACE_KEY,
    RELATIVE_TIMESTAMP_FROM_START_KEY,
)
from src.datasets.dataset import GenericDataset
from src.datasets.encoding import Encoding

# Generate data from given mean and std
def generate(model, mean, std, c=None):
    z = mean + std*torch.randn_like(std)
    z = z.view(1, -1)
    attributes, activities, ts, resources = model.decode(z, c)

    return attributes, activities, ts, resources


def generate_log(
    model,
    *,
    labels,
    dataset_info,
    output_path,
    output_name,
):
    """
    Generate one log and save it as both csv and xes.

    Params:
        labels: how many traces to generate per label, e.g. {'deviant': 23}
        dataset_info: resolved description of the dataset being reproduced
    """
    model.eval()

    os.makedirs(output_path, exist_ok=True)

    encoding = Encoding(dataset_info)
    dataset = GenericDataset(dataset_info.full, dataset_info, encoding)
    test_dataset = GenericDataset(dataset_info.test, dataset_info, encoding)

    generated = []
    ts_not_conformant_count = 0

    for condition, num_to_generate in labels.items():
        print(f'Generating {num_to_generate} traces with label "{condition}"...')

        condition_one_hot = None

        if model.is_conditional:
            condition_one_hot = encoding.label2onehot[condition].view(1, -1)

        for _ in range(num_to_generate):
            mean, std = torch.zeros((model.z_dim)), torch.ones((model.z_dim))
            attributes, activities, ts, resources = generate(model, mean, std, condition_one_hot)

            # count number of ts < 0, and set them to 0
            ts_not_conformant_count += torch.sum(ts < 0).item()
            ts[ts < 0] = 0

            # attributes
            trace_attributes = {}
            for attribute in dataset_info.trace_attributes:
                if attribute['type'] == 'categorical':
                    attributes[attribute['name']] = torch.argmax(attributes[attribute['name']], dim=1)
                elif attribute['type'] == 'numerical':
                    attributes[attribute['name']] = attribute['min_value'] + (attributes[attribute['name']] * (attribute['max_value'] - attribute['min_value'])) # min-max denormalization
                else:
                    raise Exception(f'Unknown trace attribute type: {attribute["type"]}')

                trace_attributes[attribute['name']] = attributes[attribute['name']]

            # activities
            activities = torch.argmax(activities, dim=2)

            # resources
            resources = torch.argmax(resources[:,:,:-1], dim=2) # exclude eot resource

            generated.append({
                'trace_attributes': trace_attributes,
                'activities': activities[0],
                'timestamps': ts[0],
                'resources': resources[0],
                'label': condition,
            })

    # print percentage of timestamps not conformant (i.e. < 0)
    tot_num_to_generate = sum(labels.values())
    ts_not_conformant_perc = (ts_not_conformant_count / (tot_num_to_generate*dataset_info.max_trace_length)) * 100
    message = f'Number of timestamps non-conformant: {ts_not_conformant_count} ({ts_not_conformant_perc:.2f}%) (set to 0)'
    print(message)

    with open(os.path.join(output_path, f'{output_name}-stats.txt'), mode='a') as f:
        print(message, file=f)

    # Save generated data
    new_data = []

    for i, generated_case in enumerate(generated):
        trace_attributes, activities, timestamps, resources, label = generated_case['trace_attributes'], generated_case['activities'], generated_case['timestamps'], generated_case['resources'], generated_case['label']

        start_datetime = test_dataset.log[GEN_TIMESTAMP_KEY].min() + datetime.timedelta(minutes=trace_attributes[RELATIVE_TIMESTAMP_FROM_START_KEY].item())
        current_datetime = start_datetime

        for j, (activity, resource) in enumerate(zip(activities, resources)):
            activity_name = encoding.n2activity[activity.item()]
            resource_name = encoding.n2resource[resource.item()]

            if activity_name == EOT_ACTIVITY:
                break

            cat_attributes = { attribute_name: encoding.i2s[attribute_name][attribute_val.item()] for attribute_name, attribute_val in trace_attributes.items() if attribute_name in encoding.i2s }
            num_attributes = { attribute_name: attribute_val.item() for attribute_name, attribute_val in trace_attributes.items() if attribute_name not in encoding.i2s }

            relative_ts_minutes = (timestamps[j] * dataset.highest_ts).item()
            current_datetime = current_datetime + datetime.timedelta(minutes=relative_ts_minutes)
            formatted_datetime = current_datetime.strftime("%Y-%m-%d %H:%M:%S")

            row = {
                **cat_attributes,
                **num_attributes,
                dataset_info.activity_key: activity_name,
                dataset_info.resource_key: resource_name,
                dataset_info.trace_key: f'GEN{i}',
                dataset_info.label_key: label,
                # also add the standard pm4py columns
                GEN_TIMESTAMP_KEY: formatted_datetime,
                GEN_ACTIVITY_KEY: activity_name,
                GEN_RESOURCE_KEY: resource_name,
                GEN_TRACE_KEY: f'GEN{i}',
                GEN_LABEL_KEY: label,
            }

            new_data.append(row)

    new_columns = dataset.log.columns.tolist()
    new_columns.extend([GEN_ACTIVITY_KEY, GEN_TRACE_KEY, GEN_LABEL_KEY, GEN_RESOURCE_KEY]) # add standard pm4py columns
    new_log = pd.DataFrame(new_data, columns=new_columns)
    new_log[GEN_TIMESTAMP_KEY] = pd.to_datetime(new_log[GEN_TIMESTAMP_KEY])

    # ensure the case id columns are of type str
    new_log[dataset_info.trace_key] = new_log[dataset_info.trace_key].astype(str)
    new_log[GEN_TRACE_KEY] = new_log[GEN_TRACE_KEY].astype(str)

    # add custom timestamp
    new_log = add_trace_attribute_relative_timestamp_to_first_activity(
        new_log,
        trace_key=GEN_TRACE_KEY,
        timestamp_key=GEN_TIMESTAMP_KEY,
        custom_timestamp_key=RELATIVE_TIMESTAMP_FROM_START_KEY,
    )
    new_log = add_relative_timestamp_between_activities(
        new_log,
        trace_key=GEN_TRACE_KEY,
        timestamp_key=GEN_TIMESTAMP_KEY,
        custom_timestamp_key=dataset_info.timestamp_key,
    )

    # save log as both xes and csv
    xes_path = os.path.join(output_path, f'{output_name}.xes')
    csv_path = os.path.join(output_path, f'{output_name}.csv')

    pm4py.write_xes(new_log, xes_path, case_id_key=dataset_info.trace_key)
    new_log.to_csv(csv_path, sep=dataset_info.csv_separator)

    print(f'Generated log saved at {xes_path}')

    # The csv is what every metric and plot reads, and it is also what is found when
    # the logs of a previous run are reused, so return that one.
    return csv_path
