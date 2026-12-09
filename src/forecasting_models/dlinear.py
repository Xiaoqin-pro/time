import torch
from torch import nn
from torch.nn import functional as F


class MovingAverage(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        pad = (self.kernel_size - 1) // 2
        x = x.transpose(1, 2)
        front = x[:, :, :1].expand(-1, -1, pad)
        end = x[:, :, -1:].expand(-1, -1, pad)
        x = torch.cat([front, x, end], dim=-1)
        return F.avg_pool1d(x, kernel_size=self.kernel_size, stride=1).transpose(1, 2)


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, moving_avg=25):
        super().__init__()
        self.decomposition = MovingAverage(moving_avg)
        self.seasonal_linear = nn.Linear(seq_len, pred_len)
        self.trend_linear = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        trend = self.decomposition(x)
        seasonal = x - trend
        seasonal = self.seasonal_linear(seasonal.transpose(1, 2)).transpose(1, 2)
        trend = self.trend_linear(trend.transpose(1, 2)).transpose(1, 2)
        return seasonal + trend
