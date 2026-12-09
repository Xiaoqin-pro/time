import torch
from torch import nn


class SegRNN(nn.Module):
    """Channel-shared segment recurrent forecaster.

    The input history is split into equal-length segments. A GRU encodes the
    segments, and a recurrent segment decoder emits the future segment by
    segment. Weights are shared across variables to keep wide datasets tractable.
    """

    def __init__(self, seq_len, pred_len, channels, seg_len=12,
                 hidden_dim=64, dropout=0.1, revin=True):
        super().__init__()
        if seq_len % seg_len != 0 or pred_len % seg_len != 0:
            raise ValueError("seq_len and pred_len must be divisible by seg_len")
        self.channels = channels
        self.seg_len = seg_len
        self.pred_segments = pred_len // seg_len
        self.revin = revin

        self.encoder = nn.GRU(
            input_size=seg_len,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.decoder = nn.GRUCell(hidden_dim, hidden_dim)
        self.segment_head = nn.Linear(hidden_dim, seg_len)
        self.segment_to_hidden = nn.Linear(seg_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        if channels != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {channels}")

        if self.revin:
            mean = x.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - mean) / stdev

        # [B, L, C] -> [B*C, segments, segment_length]
        segments = x.transpose(1, 2).reshape(
            batch * channels, length // self.seg_len, self.seg_len
        )
        _, hidden = self.encoder(segments)
        hidden = hidden[-1]

        decoder_input = torch.zeros_like(hidden)
        outputs = []
        for _ in range(self.pred_segments):
            hidden = self.decoder(decoder_input, hidden)
            segment = self.segment_head(self.dropout(hidden))
            outputs.append(segment)
            decoder_input = self.segment_to_hidden(segment)

        forecast = torch.stack(outputs, dim=1).reshape(
            batch, channels, self.pred_segments * self.seg_len
        ).transpose(1, 2)
        if self.revin:
            forecast = forecast * stdev + mean
        return forecast
