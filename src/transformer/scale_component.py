import math

import torch
import torch.nn as nn

def get_dimension_distribute(d_start: int, d_end: int, n: int, p: float):
    log_start = math.log(d_start)
    log_end = math.log(d_end)

    dims = []
    for i in range(n):
        t = (i / (n - 1)) ** p
        val = math.exp(log_start + t * (log_end - log_start))
        dims.append(round(val))

    return dims

class CFeedForward(nn.Module):
    def __init__(self, input_size: int, output_size: int, dropout_p : float):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.linear = nn.Linear(input_size, output_size)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = self.norm(x)
        x = self.linear(x)
        x = self.gelu(x)
        x = self.dropout(x)
        return x

class ScaleLayer(nn.Module):
    def __init__(self, input_size: int, output_size: int, step: int, p: float):
        super().__init__()

        dimensions = get_dimension_distribute(input_size, output_size, step, p)
        feed_wards: list[CFeedForward] = []

        for i in range(1, len(dimensions)):
            start = dimensions[i - 1]
            end = dimensions[i]
            dropout_p = 0.0 if i == len(dimensions) - 1 else 0.1
            feed_wards.append(CFeedForward(start, end, dropout_p))

        self.layers = nn.ModuleList(feed_wards)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x