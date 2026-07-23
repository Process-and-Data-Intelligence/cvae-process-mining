import os
import sys
import torch
import numpy as np
from torch.nn.functional import one_hot
from sklearn.manifold import TSNE
import matplotlib
from matplotlib import pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets.dataset import GenericDataset
from src.datasets.encoding import Encoding

def plot_tsne(
    original_dataset_path,
    generated_log_path,
    *,
    dataset_info,
    consider_timestamps,
    perplexity,
    max_original,
    max_generated,
    output_path,
    plot_filename,
    plot_title,
    seed):
    """
    Plot data from original dataset (divided in 'false' and 'true')
    and generated dataset (supposing it has only 1 class).

    Params:
    original_dataset_path: path to original dataset
    generated_log_path: path to generated dataset
    dataset_info: resolved description of the dataset
    consider_timestamps: whether to consider timestamps when building 1d trace for plotting
    max_original: max number of traces to plot from the original dataset, per label
    max_generated: max number of traces to plot from the generated dataset, per label
    seed: for reproducibility
    """
    max_og_0, max_og_1 = max_original
    max_gen_0, max_gen_1 = max_generated

    os.makedirs(output_path, exist_ok=True)

    tsne_X = []
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed)

    # Load logs
    encoding = Encoding(dataset_info)
    original_dataset = GenericDataset(original_dataset_path, dataset_info, encoding)
    generated_dataset = GenericDataset(
        generated_log_path, dataset_info, encoding, highest_ts=original_dataset.highest_ts
    )

    conditions = list(encoding.label2onehot.keys())

    def get_1d_trace(x):
        t = []
        attributes, activities, ts, resources = x

        # add attributes
        for trace_attribute in dataset_info.trace_attributes:
            if trace_attribute['type'] == 'categorical':
                t.extend(one_hot(attributes[trace_attribute['name']].to(torch.int64), num_classes=len(encoding.s2i[trace_attribute['name']])).view(-1).tolist())
            elif trace_attribute['type'] == 'numerical':
                t.append(attributes[trace_attribute['name']].item())
            else:
                raise Exception(f'Unknown trace attribute type: {trace_attribute["type"]}')

        # add activities
        activities = one_hot(activities.to(torch.int64), num_classes=encoding.num_activity_tokens).view(-1).tolist()
        t.extend(activities)

        # add ts
        if consider_timestamps:
            ts = ts.tolist()
            t.extend(ts)

        # TODO: add resources to tsne plot

        return t

    # Get traces to plot
    # original dataset, label = 0
    n = 0
    for x, y in original_dataset:
        if n == max_og_0: break
        if y.argmax(dim=0) != 0: continue
            
        t = get_1d_trace(x)
        tsne_X.append(t)
        n += 1
    
    i1 = len(tsne_X)

    # original dataset, label = 1
    n = 0
    for x, y in original_dataset:
        if n == max_og_1: break
        if y.argmax(dim=0) != 1: continue

        t = get_1d_trace(x)
        tsne_X.append(t)
        n += 1

    i2 = len(tsne_X)

    # generated dataset, label = 0
    n = 0
    for x, y in generated_dataset:
        if n == max_gen_0: break
        if y.argmax(dim=0) != 0: continue

        t = get_1d_trace(x)
        tsne_X.append(t)
        n += 1

    i3 = len(tsne_X)

    # generated dataset, label = 1
    n = 0
    for x, y in generated_dataset:
        if n == max_gen_1: break
        if y.argmax(dim=0) != 1: continue

        t = get_1d_trace(x)
        tsne_X.append(t)
        n += 1

    # Fit t-sne
    tsne_emb = tsne.fit_transform(np.array(tsne_X))

    # Plot t-sne
    matplotlib.use('agg')
    plt.clf()

    plt.scatter(tsne_emb[0:i1,0], tsne_emb[0:i1,1], label=f'Original ({conditions[0]})', color='blue', marker='o', alpha=0.6, s=10)
    plt.scatter(tsne_emb[i1:i2,0], tsne_emb[i1:i2,1], label=f'Original ({conditions[1]})', color='red', marker='o', alpha=0.6, s=10)
    plt.scatter(tsne_emb[i2:i3,0], tsne_emb[i2:i3,1], label=f'Generated ({conditions[0]})', color='blue', marker='x', alpha=0.6, s=10)
    plt.scatter(tsne_emb[i3:,0], tsne_emb[i3:,1], label=f'Generated ({conditions[1]})', color='red', marker='x', alpha=0.6, s=10)

    plt.title(plot_title)
    plt.legend(loc='upper right')

    plt.savefig(os.path.join(output_path, plot_filename))