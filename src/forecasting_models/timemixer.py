import math

import torch
from torch import nn
from torch.nn import functional as F


class TimeMixer(nn.Module):
    """Compact multi-scale mixture expert.

    The input is decomposed by average pooling into several temporal scales.
    A depthwise temporal convolution refines each scale, and scale-specific
    linear forecasters are mixed with learnable weights.
    """

    def __init__(self, seq_len, pred_len, channels, scales=(1, 2, 4),
                 kernel_size=3, dropout=0.2, revin=True):
        super().__init__()
        self.channels = channels
        self.scales = tuple(int(scale) for scale in scales)
        self.revin = revin

        self.scale_convs = nn.ModuleList([
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=channels,
            )
            for _ in self.scales
        ])
        self.scale_heads = nn.ModuleList([
            nn.Linear(math.ceil(seq_len / scale), pred_len)
            for scale in self.scales
        ])
        self.scale_weights = nn.Parameter(torch.zeros(len(self.scales)))
        self.base_head = nn.Linear(seq_len, pred_len)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        if channels != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {channels}")

        if self.revin:
            mean = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - mean) / stdev

        x_time = x.transpose(1, 2)
        forecast = self.base_head(x_time)
        weights = torch.softmax(self.scale_weights, dim=0)

        for weight, scale, conv, head in zip(
            weights, self.scales, self.scale_convs, self.scale_heads
        ):
            scale_input = F.avg_pool1d(
                x_time,
                kernel_size=scale,
                stride=scale,
                ceil_mode=True,
            )
            scale_features = self.dropout(self.activation(conv(scale_input)))
            scale_forecast = head(
                scale_features.reshape(batch * channels, -1)
            )
            forecast = forecast + weight * scale_forecast.reshape(
                batch, channels, -1
            )

        forecast = forecast.transpose(1, 2)
        if self.revin:
            forecast = forecast * stdev + mean
        return forecast
