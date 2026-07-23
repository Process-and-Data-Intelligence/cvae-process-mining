import os
import torch
import math
from dataclasses import dataclass
from typing import Optional
from torch.utils.data import DataLoader
from torch import optim
from ray.train import report, get_context

from src.configs import DatasetInfo
from src.configs.schema import TrainingConfig
from src.datasets.dataset import GenericDataset
from src.datasets.encoding import Encoding
from src.datasets.utils import move_to_device
from src.models import get_model_entry
from src.models.trace_cvae.config import TraceCVAEConfig
from src.training.annealing import cyclical_linear_weights
from src.training.loss import reconstruction_loss_fn, kl_divergence_loss_fn


@dataclass
class EpochMetrics:
    """The metrics of a single pass over a dataset, already averaged over its traces."""
    loss: float
    reconstruction_loss: float
    kl_loss: float
    # The reconstruction loss split per component:
    # [cat_attributes, num_attributes, cf, ts, resource].
    reconstruction_loss_components: torch.Tensor
    # Fraction of reconstructed timestamps that are monotonically increasing.
    ts_perc_conformant: float


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    is_training: bool,
    w_kl: float,
    encoding: Encoding,
    dataset_info: DatasetInfo,
    device: torch.device,
    optimizer: Optional[optim.Optimizer] = None,
) -> EpochMetrics:
    """
    Run one pass over `loader`, either learning from it or just evaluating on it.

    Args:
        model: The model to train or evaluate.
        loader: The dataloader to iterate over.
        is_training: Whether to backpropagate. When False the model is put in evaluation
            mode and the gradients are not tracked.
        w_kl: The weight the KL term is given in this epoch.
        encoding: The vocabularies the batches are encoded with.
        dataset_info: The dataset information.
        device: The device to run the computations on.
        optimizer: The optimizer to step. Required when `is_training`.
    Returns:
        The metrics of the epoch.
    """
    if is_training and optimizer is None:
        raise ValueError('an optimizer is required to train')

    # Set the model to training or evaluation mode
    model.train(is_training)

    # Initialize accumulators for the metrics
    total_loss = 0.0
    total_reconstruction_loss = 0.0
    total_kl_loss = 0.0
    total_reconstruction_loss_components = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
    ts_num_conformant = 0

    # Run the epoch
    with torch.set_grad_enabled(is_training):
        for x, y in loader:
            # Move the batch to the device
            x, y = move_to_device(x, device), y.to(device)

            # Forward pass
            x_rec, mean, std = model(x, y)
            x_rec, mean, std = move_to_device(x_rec, device), move_to_device(mean, device), move_to_device(std, device)

            # Compute the reconstruction loss
            reconstruction_loss, reconstruction_loss_components = reconstruction_loss_fn(
                x=x,
                x_predicted=x_rec,
                encoding=encoding,
                dataset_info=dataset_info,
                device=device,
            )
            # Compute the KL divergence loss
            kl_loss = kl_divergence_loss_fn(mean, std)

            loss = reconstruction_loss + w_kl * kl_loss

            # Accumulate the metrics
            total_loss += loss.item()
            total_reconstruction_loss += reconstruction_loss.item()
            total_kl_loss += kl_loss.item()
            total_reconstruction_loss_components += reconstruction_loss_components
            
            # If training, backpropagate and update the model parameters
            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # compute number of traces with monotonically increasing ts
            _, _, ts_rec, _ = x_rec
            ts_num_conformant += torch.sum(ts_rec >= -0.000001).item()

    # Compute the average metrics over the dataset
    num_traces = len(loader.dataset)
    return EpochMetrics(
        loss=total_loss / num_traces,
        reconstruction_loss=total_reconstruction_loss / num_traces,
        kl_loss=total_kl_loss / num_traces,
        reconstruction_loss_components=total_reconstruction_loss_components / num_traces,
        ts_perc_conformant=ts_num_conformant / (num_traces * dataset_info.max_trace_length),
    )


def train(
    params,
    *,
    dataset_info: DatasetInfo,
    model_config: TraceCVAEConfig,
    training: TrainingConfig,
    device,
    seed
) -> None:
    """
    Train the model selected by `model_config.architecture` on the given dataset.
    """
    # Datasets and dataloaders
    generator = torch.Generator().manual_seed(seed)
    encoding = Encoding(dataset_info)
    train_dataset = GenericDataset(dataset_info.train, dataset_info, encoding)
    train_loader = DataLoader(dataset=train_dataset, batch_size=params['batch_size'], shuffle=True, generator=generator)
    val_dataset = GenericDataset(dataset_info.val, dataset_info, encoding)
    val_loader = DataLoader(dataset=val_dataset, batch_size=params['batch_size'], shuffle=True, generator=generator)

    # Instantiate model and move it to the device
    entry = get_model_entry(model_config.architecture)
    spec = entry.spec_class.build(dataset_info, model_config, params)
    model = entry.model_class(spec).to(device)
    
    # Define the optimizer
    optimizer = optim.Adam(model.parameters(), lr=params['lr'])

    current_best_val_loss = float('inf')

    # Compute the KL annealing weights for each epoch
    w_kl = cyclical_linear_weights(
        training.max_num_epochs,
        n_cycles=training.kl_annealing_cycles,
        ratio=training.kl_annealing_ratio,
        start=training.kl_annealing_start_weight,
        stop=training.kl_annealing_full_weight,
    )

    # Setup directory for best models, scoped to this trial so concurrent trials
    # in a hyperparameter search never collide on the same file
    is_new_best = False
    best_models_path = os.path.join(get_context().get_trial_dir(), 'best-models')
    os.makedirs(best_models_path, exist_ok=True)
    
    # Training loop
    for epoch in range(training.max_num_epochs):
        train_metrics = _run_epoch(
            model,
            train_loader,
            is_training=True,
            w_kl=w_kl[epoch],
            encoding=encoding,
            dataset_info=dataset_info,
            device=device,
            optimizer=optimizer,
        )

        # Validation
        val_metrics = _run_epoch(
            model,
            val_loader,
            is_training=False,
            w_kl=w_kl[epoch],
            encoding=encoding,
            dataset_info=dataset_info,
            device=device,
        )

        # only epochs evaluating the full loss function are comparable with each other
        if math.isclose(w_kl[epoch], training.kl_annealing_full_weight) and val_metrics.loss < current_best_val_loss:
            current_best_val_loss = val_metrics.loss
            is_new_best = True

        if is_new_best:
            checkpoint_data = {
                # the architecture and its spec are saved with the weights, so that
                # evaluate.py can rebuild the very same model without being told any
                # hyperparameter
                'architecture': model_config.architecture,
                'model_spec': spec.model_dump(),
                'model_state_dict': model.state_dict(),
            }
            best_model_path = os.path.join(best_models_path, f'best-model-epoch-{epoch+1}.pt')
            torch.save(checkpoint_data, best_model_path)
            print(f'New best model saved at {best_model_path}')
            is_new_best = False
        
        session_report = {
            'val_loss': val_metrics.loss,
            'loss': train_metrics.loss,
            'reconstruction_loss': train_metrics.reconstruction_loss,
            'kl_loss': train_metrics.kl_loss,

            'w_kl': w_kl[epoch],

            # reconstruction_loss components
            'rec_cat_attributes_loss': train_metrics.reconstruction_loss_components[0].item(),
            'rec_num_attributes_loss': train_metrics.reconstruction_loss_components[1].item(),
            'rec_cf_loss': train_metrics.reconstruction_loss_components[2].item(),
            'rec_ts_loss': train_metrics.reconstruction_loss_components[3].item(),
            'rec_resource_loss': train_metrics.reconstruction_loss_components[4].item(),

            'rec_ts_perc_conformant': train_metrics.ts_perc_conformant,
        }

        report(metrics=session_report)
    
    print(f'Finished training with hyperparameters = {params}')
