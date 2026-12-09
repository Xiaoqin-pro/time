import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation,
        )

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_pad, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        y = self.dropout(self.activation(self.conv1(x)))
        y = self.dropout(self.activation(self.conv2(y)))
        return self.activation(y + self.residual(x))


class TCN(nn.Module):
    def __init__(self, input_channels, pred_len, channels=(64, 64, 64, 64, 64),
                 kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        in_channels = input_channels
        for i, out_channels in enumerate(channels):
            layers.append(ResidualBlock(in_channels, out_channels, kernel_size, 2 ** i, dropout))
            in_channels = out_channels
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(in_channels, pred_len * input_channels)
        self.pred_len = pred_len
        self.input_channels = input_channels

    def forward(self, x):
        x = self.network(x.transpose(1, 2))
        x = self.head(x[:, :, -1])
        return x.reshape(-1, self.input_channels, self.pred_len).transpose(1, 2)
