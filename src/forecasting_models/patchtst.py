import torch
from torch import nn
from torch.nn import functional as F


class PatchTST(nn.Module):
    def __init__(self, seq_len, pred_len, channels, patch_len=16, stride=8,
                 d_model=128, n_heads=4, e_layers=3, d_ff=256, dropout=0.2,
                 revin=True):
        super().__init__()
        self.pred_len = pred_len
        self.channels = channels
        self.patch_len = patch_len
        self.stride = stride
        self.revin = revin
        self.patch_count = (seq_len + stride - patch_len) // stride + 1

        self.patch_projection = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.empty(1, self.patch_count, d_model))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.patch_count * d_model, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        if self.revin:
            mean = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - mean) / stdev

        x = x.transpose(1, 2).reshape(batch * channels, length)
        x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        z = self.dropout(self.patch_projection(patches) + self.position)
        for layer in self.encoder:
            z = layer(z)
        z = self.norm(z).flatten(start_dim=1)
        forecast = self.head(z).reshape(batch, channels, self.pred_len).transpose(1, 2)

        if self.revin:
            forecast = forecast * stdev + mean
        return forecast
