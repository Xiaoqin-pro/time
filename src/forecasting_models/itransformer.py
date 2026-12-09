import torch
from torch import nn


class iTransformer(nn.Module):
    """Inverted Transformer with variables as tokens.

    Each variable's complete input history is embedded into one token. The
    transformer therefore models cross-variable structure rather than temporal
    patches, complementing the channel-independent PatchTST implementation.
    """

    def __init__(self, seq_len, pred_len, channels, d_model=128, n_heads=4,
                 e_layers=2, d_ff=256, dropout=0.2, revin=True):
        super().__init__()
        self.channels = channels
        self.revin = revin

        self.variate_embedding = nn.Linear(seq_len, d_model)
        self.position = nn.Parameter(torch.empty(1, channels, d_model))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        batch, length, channels = x.shape
        if channels != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {channels}")

        if self.revin:
            mean = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - mean) / stdev

        # [batch, time, channels] -> [batch, channels, time]
        z = self.variate_embedding(x.transpose(1, 2))
        z = self.dropout(z + self.position)
        for layer in self.encoder:
            z = layer(z)
        forecast = self.head(self.norm(z)).transpose(1, 2)

        if self.revin:
            forecast = forecast * stdev + mean
        return forecast
