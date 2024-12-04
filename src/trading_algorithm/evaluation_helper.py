import torch
from torch import nn
from torch.utils.data import DataLoader

def calc_loss_batch(model: nn.Module, input_batch: torch.Tensor, target_batch: torch.Tensor, device: torch.device):
    input_normalize_batch, input_mean, input_std = z_normalization(input_batch)
    target_normalize_batch, t_input_mean, t_input_std = z_normalization(target_batch)

    input_normalize_batch, target_normalize_batch = input_normalize_batch.to(device=device), target_normalize_batch.to(device=device)
    logits = model(input_normalize_batch)
    # print('Logits', logits)
    # print('Target Values', target_normalize_batch)

    mse_loss = nn.MSELoss()

    return mse_loss(logits, target_normalize_batch)

def calc_loss_loader(model: nn.Module, data_loader: DataLoader, device: torch.device):
    total_loss = 0.

    num_batches = len(data_loader)

    for i, (input_batch, target_batch) in enumerate(data_loader):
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



