import os
import torch
import tempfile
import math
from dataclasses import dataclass
from typing import Optional
from torch.utils.data import DataLoader
from torch import optim
from ray.train import Checkpoint, get_checkpoint, report, get_context

from src.configs import DatasetInfo, ModelSpec
from src.configs.schema import TrainingConfig
from src.datasets.dataset import GenericDataset
from src.datasets.encoding import Encoding
from src.datasets.utils import move_to_device
from src.models.TraceCVAE import TraceCVAE
from src.training.annealing import cyclical_linear_weights
from src.training.loss import reconstruction_loss_fn, kl_divergence_loss_fn


@dataclass
class EpochMetrics:
    """The metrics of a single pass over a dataset, already averaged over its traces."""
    loss: float
    rec_loss: float
    kl_loss: float
    #: The reconstruction loss split per component:
    #: [cat_attributes, num_attributes, cf, ts, resource].
    rec_loss_components: torch.Tensor
    #: Fraction of reconstructed timestamps that are monotonically increasing.
    ts_perc_conformant: float


def _run_epoch(
    model: TraceCVAE,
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

    model.train(is_training)

    total_loss = 0.0
    total_rec_loss = 0.0
    total_kl_loss = 0.0
    total_rec_loss_components = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
    ts_num_conformant = 0

    with torch.set_grad_enabled(is_training):
        for x, y in loader:
            x, y = move_to_device(x, device), y.to(device)

            x_rec, mean, std = model(x, y)
            x_rec, mean, std = move_to_device(x_rec, device), move_to_device(mean, device), move_to_device(std, device)

            rec_loss, rec_loss_components = reconstruction_loss_fn(
                x=x,
                x_predicted=x_rec,
                encoding=encoding,
                dataset_info=dataset_info,
                device=device,
            )
            kl_loss = kl_divergence_loss_fn(mean, std)
            loss = rec_loss + w_kl*kl_loss

            total_loss += loss.item()
            total_rec_loss += rec_loss.item()
            total_kl_loss += kl_loss.item()
            total_rec_loss_components += rec_loss_components

            if is_training:
                optimizer.zero_grad()
                loss.backward()

                optimizer.step()

            # compute number of traces with monotonically increasing ts
            _, _, ts_rec, _ = x_rec
            ts_num_conformant += torch.sum(ts_rec >= -0.000001).item()

    num_traces = len(loader.dataset)

    return EpochMetrics(
        loss=total_loss / num_traces,
        rec_loss=total_rec_loss / num_traces,
        kl_loss=total_kl_loss / num_traces,
        rec_loss_components=total_rec_loss_components / num_traces,
        ts_perc_conformant=ts_num_conformant / (num_traces * dataset_info.max_trace_length),
    )


def train(
    params,
    *, 
    dataset_info: DatasetInfo, 
    training: TrainingConfig, 
    output_dir, 
    device, 
    seed
) -> None:
    """
    Ray Tune trainable.

    `params` holds the hyperparameters sampled from the search space; everything else
    is fixed for the whole experiment and comes from the configuration.
    """
    # Datasets and dataloaders
    generator = torch.Generator().manual_seed(seed)
    encoding = Encoding(dataset_info)
    train_dataset = GenericDataset(dataset_info.train, dataset_info, encoding)
    train_loader = DataLoader(dataset=train_dataset, batch_size=params['batch_size'], shuffle=True, generator=generator)
    val_dataset = GenericDataset(dataset_info.val, dataset_info, encoding)
    val_loader = DataLoader(dataset=val_dataset, batch_size=params['batch_size'], shuffle=True, generator=generator)

    # Instantiate model and move it to the device
    spec = ModelSpec.build(dataset_info, params)
    model = TraceCVAE(spec).to(device)
    
    # Define the optimizer
    optimizer = optim.Adam(model.parameters(), lr=params['lr'])

    # Checkpoint loading 
    checkpoint = get_checkpoint()
    # If a checkpoint is provided, load the model and optimizer state from it
    if checkpoint:
        checkpoint_state = checkpoint.to_dict()
        start_epoch = checkpoint_state['epoch']
        current_best_val_loss = checkpoint_state['current_best_val_loss']
        model.load_state_dict(checkpoint_state['model_state_dict'])
        optimizer.load_state_dict(checkpoint_state['optimizer_state_dict'])
    else:
        start_epoch = 0
        current_best_val_loss = float('inf')

    is_new_best = False
    
    w_kl = cyclical_linear_weights(
        training.max_num_epochs,
        n_cycles=training.kl_annealing_cycles,
        ratio=training.kl_annealing_ratio,
        start=training.kl_annealing_start_weight,
        stop=training.kl_annealing_full_weight,
    )

    # Setup directory for best models
    best_models_path = os.path.join(output_dir, 'best-models')
    os.makedirs(best_models_path, exist_ok=True)
    
    # Training loop
    for epoch in range(start_epoch, training.max_num_epochs):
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

        # Checkpoint save
        checkpoint_data = {
            'epoch': epoch,
            'current_best_val_loss': current_best_val_loss,
            # the architecture is saved with the weights, so that evaluate.py can
            # rebuild the very same model without being told any hyperparameter
            'model_spec': spec.model_dump(),
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }

        if is_new_best:
            best_model_path = os.path.join(best_models_path, f'best-model-epoch-{epoch+1}.pt')
            torch.save(checkpoint_data, best_model_path)
            print(f'New best model saved at {best_model_path}')
            is_new_best = False
        
        session_report = {
            'val_loss': val_metrics.loss,
            'loss': train_metrics.loss,
            'rec_loss': train_metrics.rec_loss,
            'kl_loss': train_metrics.kl_loss,

            'w_kl': w_kl[epoch],

            # rec_loss components
            'rec_cat_attributes_loss': train_metrics.rec_loss_components[0].item(),
            'rec_num_attributes_loss': train_metrics.rec_loss_components[1].item(),
            'rec_cf_loss': train_metrics.rec_loss_components[2].item(),
            'rec_ts_loss': train_metrics.rec_loss_components[3].item(),
            'rec_resource_loss': train_metrics.rec_loss_components[4].item(),

            'rec_ts_perc_conformant': train_metrics.ts_perc_conformant,
        }

        # if it's a checkpoint
        # Save raytune checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            if (epoch+1) % training.checkpoint_every == 0:
                experiment_path = get_context().get_trial_dir()

                # Save pytorch model
                checkpoint_path = os.path.join(experiment_path, 'checkpoints')
                os.makedirs(checkpoint_path, exist_ok=True)
                torch.save(checkpoint_data, os.path.join(checkpoint_path, f'checkpoint-{epoch+1}.pt'))

                # Save raytune checkpoint
                checkpoint = Checkpoint.from_directory(tmpdir)
            else:
                checkpoint = None

            # ray tune report    
            report(metrics=session_report, checkpoint=checkpoint)
    
    print(f'Finished training with hyperparameters = {params}')
