import torch
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union
from torch.utils.data import Dataset

from src.constants import EOT_ACTIVITY, EOT_RESOURCE, PADDING_ACTIVITY, PADDING_RESOURCE
from src.datasets.utils import read_log

if TYPE_CHECKING:
    from src.configs import DatasetInfo
    from src.datasets.encoding import Encoding

class GenericDataset(Dataset):
    """
    Represents a generic dataset for process mining tasks.
    It reads an event log from a specified path and processes it to create a dataset suitable for training machine learning models.

    Parameters:
        dataset_path: path to the log to read, which may be any split of the dataset
        dataset_info: resolved description of the dataset, providing the column names
        encoding: vocabularies to impose on the log. The same instance is meant to be
            passed to every split, so that they all share one encoding
        highest_ts: (optional) timestamp used to normalize durations. Defaults to the
            95th percentile of the log being read
    """
    def __init__(
        self,
        dataset_path: Union[str, Path],
        dataset_info: 'DatasetInfo',
        encoding: 'Encoding',
        *,
        highest_ts: Optional[float] = None,
    ):
        self.log = read_log(dataset_path, separator=dataset_info.csv_separator, verbose=False)
        self.encoding = encoding

        # Get highest ts value
        self.highest_ts = self.log[dataset_info.timestamp_key].quantile(q=0.95) if highest_ts is None else highest_ts

        # Build dataset
        traces = list(self.log.groupby(dataset_info.trace_key).groups.values())
        self.x, self.y = [], []

        # trace attributes
        for trace in traces:
            x_attributes = {}
            trace_idx = trace[0]
            for trace_attribute in dataset_info.trace_attributes:
                attribute = self.log.iloc[trace_idx][trace_attribute['name']] # get attribute value

                if trace_attribute['type'] == 'categorical':
                    attribute = encoding.s2i[trace_attribute['name']][attribute] # convert attribute to index
                    attribute = torch.tensor(attribute, dtype=torch.int64)
                elif trace_attribute['type'] == 'numerical':
                    attribute = (attribute - trace_attribute['min_value']) / (trace_attribute['max_value'] - trace_attribute['min_value']) # min-max normalization
                    attribute = torch.tensor(attribute, dtype=torch.float32)
                else:
                    raise Exception(f'Unknown trace attribute type: {trace_attribute["type"]}')

                x_attributes[trace_attribute['name']] = attribute

            # activities
            x_trace = self.log.iloc[trace][dataset_info.activity_key].tolist()[:dataset_info.max_trace_length-1] # get trace activities
            x_trace += [EOT_ACTIVITY] # append End Of Trace token
            x_trace += [PADDING_ACTIVITY] * (dataset_info.max_trace_length - len(trace) - 1) # append padding if needed
            x_trace = torch.tensor([encoding.activity2n[a] for a in x_trace]).to(torch.int) # convert to tensor

            # timestamps
            x_ts = self.log.iloc[trace][dataset_info.timestamp_key].tolist()[:dataset_info.max_trace_length-1] # get trace timestamps
            x_ts += [0] # append timestamp for fictional "End Of Trace" activity
            x_ts += [0] * (dataset_info.max_trace_length - len(trace) - 1) # append padding if needed
            x_ts = [ts / self.highest_ts for ts in x_ts] # normalize
            x_ts = torch.tensor(x_ts).to(torch.float32) # convert to tensor

            # resources
            x_resources = self.log.iloc[trace][dataset_info.resource_key].tolist()[:dataset_info.max_trace_length-1]
            x_resources += [EOT_RESOURCE]
            x_resources += [PADDING_RESOURCE] * (dataset_info.max_trace_length - len(trace) - 1)
            x_resources = [str(x) for x in x_resources]
            x_resources = torch.tensor([encoding.resource2n[r] for r in x_resources]).to(torch.int)

            # label
            y = self.log.iloc[trace][dataset_info.label_key].tolist()[0] # get label from log
            y = encoding.label2onehot[y].to(torch.float32) # convert to one-hot tensor

            self.x.append((x_attributes, x_trace, x_ts, x_resources))
            self.y.append(y)
            
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, i):
        return self.x[i], self.y[i]
