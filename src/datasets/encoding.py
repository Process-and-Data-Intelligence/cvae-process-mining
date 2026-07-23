"""
The mapping between the symbols of a dataset and the integers the model works with.

Derived entirely from `DatasetInfo`, so it is the same object for every split of a
dataset: it is built once and shared, rather than rebuilt by each `GenericDataset`.
"""
import copy
import torch
from typing import TYPE_CHECKING
from torch.nn.functional import one_hot

from src.constants import EOT_ACTIVITY, EOT_RESOURCE, PADDING_ACTIVITY, PADDING_RESOURCE

if TYPE_CHECKING:
    from src.configs import DatasetInfo


class Encoding:
    """
    Vocabularies of a dataset, and the indices the special tokens occupy in them.

    Both vocabularies are sorted and then extended with their end-of-trace token and
    their padding token, in that order. Sorting makes the encoding reproducible across
    runs, and appending last gives the special tokens the two highest indices, which is
    the layout `src.model` expects.

    Parameters:
        dataset_info: resolved description of the dataset, providing the raw
            vocabularies (activities, resources, labels, trace attributes)
    """
    def __init__(self, dataset_info: 'DatasetInfo'):
        # The vocabularies are copied because they belong to `dataset_info` and the
        # lines below sort and extend them in place.
        activities = copy.deepcopy(dataset_info.activities)
        activities.sort()
        activities.append(EOT_ACTIVITY)
        activities.append(PADDING_ACTIVITY)

        self.activity2n = { a: n for n, a in enumerate(activities) }
        self.n2activity = { n: a for n, a in enumerate(activities) }

        resources = copy.deepcopy(dataset_info.resources)
        resources = [str(r) for r in resources] # cast every item of resources to str
        resources.sort()
        resources.append(EOT_RESOURCE)
        resources.append(PADDING_RESOURCE)

        self.resource2n = { r: n for n, r in enumerate(resources) }
        self.n2resource = { n: r for n, r in enumerate(resources) }

        labels = copy.deepcopy(dataset_info.labels)
        labels.sort()

        assert len(labels) == dataset_info.num_labels

        # Mapping from label name to one hot encoding
        self.label2onehot = { label: one_hot(torch.tensor(i), num_classes=dataset_info.num_labels) for i, label in enumerate(labels) }

        # Mappings between the values of the categorical trace attributes and their indices
        self.s2i, self.i2s = {}, {}
        for trace_attribute in dataset_info.trace_attributes:
            if trace_attribute['type'] == 'categorical':
                self.s2i[trace_attribute['name']] = { a: n for n, a in enumerate(trace_attribute['possible_values']) }
                self.i2s[trace_attribute['name']] = { n: a for n, a in enumerate(trace_attribute['possible_values']) }

        # The model emits `num_activities` activity logits and `num_resources` resource
        # logits, so EOT is the last symbol it can emit and PAD sits one past its output
        # width and can never be emitted. `src.training.loss` relies on this and remaps
        # PAD to EOT before one-hot encoding the ground truth.
        assert self.eot_activity_index == dataset_info.num_activities - 1
        assert self.pad_activity_index == dataset_info.num_activities
        assert self.eot_resource_index == dataset_info.num_resources - 1
        assert self.pad_resource_index == dataset_info.num_resources

    @property
    def eot_activity_index(self) -> int:
        return self.activity2n[EOT_ACTIVITY]

    @property
    def pad_activity_index(self) -> int:
        return self.activity2n[PADDING_ACTIVITY]

    @property
    def eot_resource_index(self) -> int:
        return self.resource2n[EOT_RESOURCE]

    @property
    def pad_resource_index(self) -> int:
        return self.resource2n[PADDING_RESOURCE]

    @property
    def num_activity_tokens(self) -> int:
        """Width of the activity vocabulary, padding token included."""
        return len(self.activity2n)

    @property
    def num_resource_tokens(self) -> int:
        """Width of the resource vocabulary, padding token included."""
        return len(self.resource2n)
