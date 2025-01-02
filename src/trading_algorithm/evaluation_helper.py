import math

import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F

from src.trading_algorithm.loss_function import time_series_loss


def trading_loss(logits: torch.Tensor, target: torch.Tensor):
    mse_outputs = logits[:, :4, :]  # First 4 sequences
    abs_outputs = logits[:, 6:, :]  # Last sequence

    mse_targets = target[:, :4, :]  # First 4 sequences of target
    abs_targets = target[:, 4:, :]  # Last sequence of target

    trading_volume_unit = 100000000
    trading_price_unit = 1
    custom_loss_weight = 10.0

    # # Compute Mean Squared Error for the first 4 sequences
    mse_loss = F.mse_loss(mse_outputs / trading_price_unit , mse_targets / trading_price_unit)

    # Compute Absolute Difference for the last sequence

    # print('abs_outputs', abs_outputs.shape)
    # print('abs_targets', abs_targets.shape)

    abs_loss = F.mse_loss(abs_outputs / trading_volume_unit , abs_targets / trading_volume_unit)

    time_tendency_loss = time_series_loss(logits, target) * custom_loss_weight
    # print('mse_loss', mse_loss)
    # print('abs_loss', abs_loss)
    # print('time_tendency_loss', time_tendency_loss)

    total_loss = mse_loss + abs_loss

    return total_loss

def calc_loss_batch(model: nn.Module, input_batch: torch.Tensor, target_batch: torch.Tensor, device: torch.device):
    input_normalize_batch, input_mean, input_std = z_normalization(input_batch)

    input_normalize_batch, target_normalize_batch = input_normalize_batch.to(device=device), target_batch.to(device=device)
    mean, std = input_mean.to(device=device), input_std.to(device=device)
    # modified_tensor = torch.cat((input_normalize_batch, last_row.unsqueeze(1)), dim=1)

    logits = model(input_normalize_batch)
    revert_logits = revert_z_normalization(logits, mean, std)

    return trading_loss(revert_logits, target_normalize_batch)

def calc_loss_loader(model: nn.Module, data_loader: DataLoader, device: torch.device):
    total_loss = 0.

    num_batches = len(data_loader)

    # for i, (input_batch, target_batch) in enumerate(data_loader):
    for i, batch_data in enumerate(data_loader):
        input_batch = batch_data['data']
        target_batch = batch_data['label']

        loss = calc_loss_batch(model, input_batch, target_batch, device)
        total_loss += loss.item()

    return total_loss / num_batches


def evaluate_model(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()

    # Use the whole data loader as evaluation step
    with torch.no_grad():
        val_loss = calc_loss_loader(model, val_loader, device)

    model.train()
    return val_loss

def z_normalization(x: torch.Tensor):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)

    # Step 2: Apply Layer Normalization manually
    x_normalized = (x - mean) / (std + 1e-5)  # Adding a small epsilon for numerical stability

    return x_normalized, mean, std

def revert_z_normalization(x_normalized: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    return x_normalized * std + mean


def calculate_num_patches(input_length: int, patch_size: int, stride: int, padding: int):
    num_patches = ((input_length + 2 * padding - patch_size) // stride) + 1
    return num_patches


def conv1d_output_shape(
        L_in: int,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
) -> int:
    # Formula for Conv1D output length
    return math.floor( (L_in + 2 * padding - 1 * (kernel_size - 1) - 1) / stride + 1)
