import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import copy

class EarlyStopping:
    def __init__(self, patience=7, verbose=False):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        self.check_point = copy.deepcopy(model.state_dict())
        self.val_loss_min = val_loss




def get_module_config(config: Any, module_type: str) -> Dict[str, Any]:
    if module_type not in config.module_names:
        raise ValueError(f"Unknown module type: {module_type}")

    idx = config.module_names.index(module_type)
    return {
        'max_lr': config.module_max_lr[idx],
        'epochs': config.module_epochs[idx],
        'batch_size': config.module_batch_size[idx],
        'patience': config.module_patience[idx],
        'pct_start': config.module_pct_start[idx],
        'weight_decay': config.module_weight_decay[idx],
        'gradient_clip': config.module_gradient_clip[idx],
        'initial_lr_divider': config.initial_lr_divider,
        'final_div_factor': config.final_div_factor,
        'anneal_strategy': config.anneal_strategy,
        'verbose': config.verbose
    }


def create_optimizer_scheduler(
        module: nn.Module,
        config: Dict[str, Any],
        dataloader: DataLoader
) -> tuple:
    initial_lr = config['max_lr'] / config['initial_lr_divider']

    optimizer = optim.Adam(
        module.parameters(),
        lr=initial_lr,
        weight_decay=config['weight_decay']
    )

    scheduler = lr_scheduler.OneCycleLR(
        optimizer=optimizer,
        max_lr=config['max_lr'],
        epochs=config['epochs'],
        steps_per_epoch=len(dataloader),
        pct_start=config['pct_start'],
        anneal_strategy=config['anneal_strategy'],
        div_factor=config['initial_lr_divider'],
        final_div_factor=config['final_div_factor']
    )

    return optimizer, scheduler


def train_epoch(
        module: nn.Module,
        dataloader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler._LRScheduler,
        loss_fn: callable,
        gradient_clip: float = 1.0
) -> float:
    module.train()
    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad()
        loss = loss_fn(module, batch)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(module.parameters(), gradient_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def create_windows(X: torch.Tensor, window_size: int, stride: int, device: torch.device) -> torch.Tensor:
    X = X.to(device)
    if len(X) < window_size:
        return torch.empty(0, window_size, device=device)
    windows = X.unfold(0, window_size, stride)
    if X.dim() > 1 and windows.dim() > 2:
        windows = windows.reshape(windows.shape[0], -1)
    return windows


def create_multivariate_windows(
        data_tensor: torch.Tensor,
        seq_len: int,
        stride: int,
        n_features: int,
        device: torch.device
) -> torch.Tensor:
    n_samples = data_tensor.shape[0]
    if n_samples < seq_len:
        return torch.empty(0, seq_len, n_features, device=device)
    n_windows = (n_samples - seq_len) // stride + 1
    windows = torch.zeros((n_windows, seq_len, n_features), device=device)
    for i in range(n_windows):
        start_idx = i * stride
        windows[i] = data_tensor[start_idx:start_idx + seq_len]
    return windows


def reverse_windowing(
        scores: torch.Tensor,
        original_length: int,
        window_size: int,
        stride: int,
        device: torch.device
) -> torch.Tensor:
    scores = scores.to(device)
    begins = torch.arange(scores.shape[0], device=device) * stride
    ends = begins + window_size
    padding_length = original_length - (scores.shape[0] * stride + window_size - stride)
    unwindowed_length = stride * (scores.shape[0] - 1) + window_size + padding_length
    mapped = torch.full((unwindowed_length,), fill_value=float('nan'), device=device)
    indices = torch.unique(torch.cat([begins, ends]))

    for i in range(len(indices) - 1):
        start, end = indices[i], indices[i + 1]
        window_indices = torch.where((begins <= start) & (end - 1 < ends))[0]
        if len(window_indices) > 0:
            mapped[start:end] = scores[window_indices].mean()

    mapped = torch.nan_to_num(mapped)
    return mapped


def reverse_windowing_multivariate(
        scores: torch.Tensor,
        original_length: int,
        seq_len: int,
        stride: int,
        device: torch.device
) -> torch.Tensor:
    mapped = torch.zeros(original_length, device=device)
    counts = torch.zeros(original_length, device=device)

    n_windows = scores.shape[0]
    for i in range(n_windows):
        start_idx = i * stride
        end_idx = min(start_idx + seq_len, original_length)
        mapped[start_idx:end_idx] += scores[i]
        counts[start_idx:end_idx] += 1

    mapped = torch.where(counts > 0, mapped / counts, mapped)
    return mapped


def normalize_scores(
        scores: torch.Tensor,
        variance_threshold: float = 1e-5
) -> torch.Tensor:
    for i in range(scores.shape[1]):
        col = scores[:, i]
        if torch.var(col) >= variance_threshold:
            col_std = torch.std(col)
            if col_std > 0:
                scores[:, i] = (col - torch.mean(col)) / col_std
        else:
            scores[:, i] = 0

    return scores