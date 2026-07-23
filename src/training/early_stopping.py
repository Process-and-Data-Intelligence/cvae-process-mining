import os
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union
from ray.tune import Stopper

from src.configs.schema import EarlyStoppingConfig

@dataclass
class _TrialState:
    """The state of a single trial for early stopping purposes"""
    counter: int = 0
    min_validation_loss: float = float('inf')

class EarlyStopper(Stopper):
    """
    Stop a trial once its validation loss has stopped improving.
    Only epochs evaluating the full loss function are considered: while the KL term is
    being annealed the validation loss is not comparable from one epoch to the next.

    A single instance of this class is shared by every trial in a Ray Tune experiment,
    so each trial's plateau is tracked separately, keyed by trial id.

    Parameters:
        config: Early stopping configuration.
        full_kl_weight: The weight of the KL term when it is fully applied.
        output_dir: The directory to write debug information to.
        debug: Whether to write debug information to a file.
    """
    def __init__(
        self,
        config: EarlyStoppingConfig,
        full_kl_weight: float,
        output_dir: Union[str, Path],
        debug: bool,
    ):
        self.patience = config.patience
        self.min_delta_perc = config.min_delta_perc
        self.full_kl_weight = full_kl_weight
        self.output_dir = output_dir
        self.debug = debug
        
        if self.debug:
            self.debug_file_path = os.path.join(self.output_dir, 'early-stop-debug.txt')
        
        # The state of each trial is stored in a dictionary keyed by trial id. 
        self.trial_states: Dict[str, _TrialState] = {}
        

    def __call__(self, trial_id: str, result: dict) -> bool:
        """Implementation of the Stopper interface. Called after each training iteration."""
        # The state of the trial is created if it does not exist yet.
        state = self.trial_states.setdefault(trial_id, _TrialState())

        # If the KL term is not fully applied, reset the counter and do not stop the trial
        if not math.isclose(result['w_kl'], self.full_kl_weight):
            state.counter = 0
            should_stop = False
        else:
            current_validation_loss = result['val_loss']
            # If the validation loss has improved, reset the counter and update the minimum validation loss
            if current_validation_loss < state.min_validation_loss:
                state.min_validation_loss = current_validation_loss
                state.counter = 0
            # Otherwise, if the validation loss has not improved by at least the minimum delta, increment the counter
            elif current_validation_loss > (state.min_validation_loss + self.min_delta_perc*state.min_validation_loss):
                state.counter += 1
            
            should_stop = state.counter >= self.patience
            if should_stop:
                print(f'Early stopping trial {trial_id}: validation loss has not improved for {self.patience} epochs')

        # If debugging is enabled, write the current state of the trial to the debug file
        if self.debug:
            with open(self.debug_file_path, mode='a') as f:
                print(
                    f'[{trial_id}] [{result["training_iteration"]}] EarlyStopper: w_kl={result["w_kl"]:.2f}, '
                    f'val_loss={result["val_loss"]:.2f}; counter={state.counter}, min_delta_perc={self.min_delta_perc}, '
                    f'min_delta={(state.min_validation_loss*self.min_delta_perc):.2f}, should_stop={should_stop}',
                    file=f,
                )

        return should_stop

    def stop_all(self) -> bool:
        # Plateau detection is inherently per-trial: one trial stalling should never
        # terminate the rest of the hyperparameter search.
        return False
