import torch
import datetime
import pandas as pd

from src.datasets.dataset import GenericDataset
from src.logs.timestamps import add_relative_timestamp_between_activities, add_trace_attribute_relative_timestamp_to_first_activity
from src.logs.keys import (
    EOT_ACTIVITY,
    GEN_ACTIVITY_KEY,
    GEN_LABEL_KEY,
    GEN_RESOURCE_KEY,
    GEN_TIMESTAMP_KEY,
    GEN_TRACE_KEY,
    RELATIVE_TIMESTAMP_FROM_START_KEY,
)
from src.datasets.encoding import Encoding


def generate_batch(
    model: torch.nn.Module,
    batch_size: int,
    c: torch.Tensor = None,
) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a batch of traces from the model in a single decode pass, sampling each
    trace's latent vector from the standard normal prior.
    Args:
        model: The model to use for generation.
        batch_size: The number of traces to generate.
        c: The condition for conditional generation, if applicable. Shape (1, c_dim);
           broadcast to every trace in the batch.
    Returns:
        A tuple containing the generated attributes, activities, timestamps, and resources,
        each with a leading batch_size dimension.
    """
    # Sample one latent vector per trace from the standard normal prior
    z = torch.randn(batch_size, model.z_dim)

    if c is not None:
        c = c.expand(batch_size, -1)

    # Decode the latent vectors z to obtain the generated attributes, activities, timestamps, and resources
    return model.decode(z, c)


def postprocess_generated_batch(
    attributes: dict,
    activities: torch.Tensor,
    ts: torch.Tensor,
    resources: torch.Tensor,
    dataset_info: dict,
) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert raw model outputs for a batch of traces into concrete values: denormalized/
    decoded trace attributes, activity/resource indices (argmax over their logits), and
    clamped (non-negative) timestamps.
    Args:
        attributes: Raw trace attribute tensors keyed by attribute name, shape (batch_size, ...).
        activities: Raw activity logits, shape (batch_size, seq_len, num_activities).
        ts: Raw relative timestamps, shape (batch_size, seq_len).
        resources: Raw resource logits, shape (batch_size, seq_len, num_resources + 1) (includes eot resource).
        dataset_info: Information about the dataset, including trace attribute definitions.
    Returns:
        A tuple containing the processed trace attributes, activity indices, timestamps,
        and resource indices.
    """
    # Ensure that timestamps are non-negative
    ts[ts < 0] = 0

    # Process trace attributes based on their types (categorical or numerical)
    trace_attributes = {}
    for attribute in dataset_info.trace_attributes:
        # If the attribute is categorical, take the argmax to get the predicted category
        if attribute['type'] == 'categorical':
            attributes[attribute['name']] = torch.argmax(attributes[attribute['name']], dim=1)
        # If the attribute is numerical, perform min-max denormalization to get the original value
        elif attribute['type'] == 'numerical':
            attributes[attribute['name']] = attribute['min_value'] + (attributes[attribute['name']] * (attribute['max_value'] - attribute['min_value']))
        else:
            raise Exception(f'Unknown trace attribute type: {attribute["type"]}')

        trace_attributes[attribute['name']] = attributes[attribute['name']]

    # Apply argmax to activities and resources to get the predicted indices for each time step
    activities = torch.argmax(activities, dim=2)
    resources = torch.argmax(resources[:,:,:-1], dim=2) # exclude eot resource

    return trace_attributes, activities, ts, resources


def build_generated_log_rows(
    generated: list[dict],
    *,
    encoding: Encoding,
    dataset: GenericDataset,
    test_dataset: GenericDataset,
    dataset_info: dict,
) -> list[dict]:
    """
    Flatten the generated traces into per-event rows, ready to build a log DataFrame from.
    Each trace's start time is anchored to the earliest timestamp in the test log, and
    subsequent event timestamps are computed by walking the trace's relative timestamps
    forward from there. Activity/resource indices are decoded to names, and a trace stops
    at the EOT activity.
    Args:
        generated: One entry per generated trace, as produced by generate_log's main loop.
        encoding: Encoding used to decode activity/resource indices and categorical attributes.
        dataset: Dataset providing the timestamp normalization factor (highest_ts).
        test_dataset: Dataset providing the reference start timestamp for generated traces.
        dataset_info: Information about the dataset, including column keys.
    Returns:
        A list of row dicts, one per event, ready to be passed to pandas.DataFrame.
    """
    new_data = []

    # Walk through each generated trace and build rows for the new log
    for i, generated_trace in enumerate(generated):
        trace_attributes, activities, timestamps, resources, label = generated_trace['trace_attributes'], generated_trace['activities'], generated_trace['timestamps'], generated_trace['resources'], generated_trace['label']

        # Anchor the start time of the generated trace to the earliest timestamp in the test log, plus the relative timestamp of the first event
        start_datetime = test_dataset.log[GEN_TIMESTAMP_KEY].min() + datetime.timedelta(minutes=trace_attributes[RELATIVE_TIMESTAMP_FROM_START_KEY].item())
        current_datetime = start_datetime

        # Walk through each event in the generated trace, stopping at the EOT activity
        for j, (activity, resource) in enumerate(zip(activities, resources)):
            # Decode the activity and resource indices to their corresponding names using the encoding
            activity_name = encoding.n2activity[activity.item()]
            resource_name = encoding.n2resource[resource.item()]

            # Stop processing the trace if the EOT activity is reached
            if activity_name == EOT_ACTIVITY:
                break

            categorical_attributes = { attribute_name: encoding.i2s[attribute_name][attribute_val.item()] for attribute_name, attribute_val in trace_attributes.items() if attribute_name in encoding.i2s }
            numeric_attributes = { attribute_name: attribute_val.item() for attribute_name, attribute_val in trace_attributes.items() if attribute_name not in encoding.i2s }

            relative_ts_minutes = (timestamps[j] * dataset.highest_ts).item()
            current_datetime = current_datetime + datetime.timedelta(minutes=relative_ts_minutes)
            formatted_datetime = current_datetime.strftime("%Y-%m-%d %H:%M:%S")

            row = {
                **categorical_attributes,
                **numeric_attributes,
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

    return new_data


def build_generation_context(dataset_info: dict) -> tuple[Encoding, GenericDataset, GenericDataset]:
    """
    Build the encoding and datasets generate_log needs to turn raw model output into a
    log. None of this depends on the traces actually sampled, so it should be built
    once per model/dataset and reused across every log generated in the same run,
    rather than rebuilt (and the full/test logs re-read from disk) on every call.
    Args:
        dataset_info: Information about the dataset, including trace attributes and file paths.
    Returns:
        A tuple containing the encoding, the full dataset, and the test dataset.
    """
    encoding = Encoding(dataset_info)
    dataset = GenericDataset(dataset_info.full, dataset_info, encoding)
    test_dataset = GenericDataset(dataset_info.test, dataset_info, encoding)

    return encoding, dataset, test_dataset


def generate_log(
    model: torch.nn.Module,
    *,
    labels: dict,
    dataset_info: dict,
    encoding: Encoding,
    dataset: GenericDataset,
    test_dataset: GenericDataset,
) -> pd.DataFrame:
    """
    Generate a log using the given model.
    Args:
        model: The model to use for generation.
        labels: A dictionary mapping conditions to the number of traces to generate for each condition.
        dataset_info: Information about the dataset, including trace attributes and encoding.
        encoding: Encoding built by build_generation_context, shared across every generated log.
        dataset: Full dataset built by build_generation_context, shared across every generated log.
        test_dataset: Test dataset built by build_generation_context, shared across every generated log.
    Returns:
        The generated log as a DataFrame.
    """
    generated = []

    # Generate traces for each condition specified in the labels dictionary
    for condition, num_to_generate in labels.items():
        
        # If the model is conditional, prepare the one-hot encoded condition vector for generation
        condition_one_hot = None
        if model.is_conditional:
            condition_one_hot = encoding.label2onehot[condition].view(1, -1)

        # Generate the specified number of traces for the current condition in one batch
        attributes, activities, ts, resources = generate_batch(model, num_to_generate, condition_one_hot)

        trace_attributes, activities, ts, resources = postprocess_generated_batch(attributes, activities, ts, resources, dataset_info)

        for i in range(num_to_generate):
            generated.append({
                'trace_attributes': {name: value[i] for name, value in trace_attributes.items()},
                'activities': activities[i],
                'timestamps': ts[i],
                'resources': resources[i],
                'label': condition,
            })

    # Split the generated traces into a new DataFrame with appropriate columns and formatting
    new_data = build_generated_log_rows(
        generated,
        encoding=encoding,
        dataset=dataset,
        test_dataset=test_dataset,
        dataset_info=dataset_info,
    )
    
    # Build the new log DataFrame with the appropriate columns, including standard pm4py columns
    new_columns = dataset.log.columns.tolist()
    new_columns.extend([GEN_ACTIVITY_KEY, GEN_TRACE_KEY, GEN_LABEL_KEY, GEN_RESOURCE_KEY])
    
    # Create the new log DataFrame and ensure the timestamp column is in datetime format
    new_log = pd.DataFrame(new_data, columns=new_columns)
    new_log[GEN_TIMESTAMP_KEY] = pd.to_datetime(new_log[GEN_TIMESTAMP_KEY])

    # Ensure the case id columns are of type str
    new_log[dataset_info.trace_key] = new_log[dataset_info.trace_key].astype(str)
    new_log[GEN_TRACE_KEY] = new_log[GEN_TRACE_KEY].astype(str)

    # Add custom timestamp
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

    return new_log
