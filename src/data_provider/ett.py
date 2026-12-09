from torch.utils.data import Dataset
import torch
import numpy as np


class TimeSeriesWindowDataset(Dataset):
    def __init__(self, values, start, end, seq_len, pred_len, target_valid=None):
        self.values = torch.as_tensor(values[start:end].copy(), dtype=torch.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        assert len(self.values) >= seq_len + pred_len
        window_count = len(self.values) - seq_len - pred_len + 1
        if target_valid is None:
            self.window_starts = np.arange(window_count)
        else:
            valid = np.asarray(target_valid[start:end], dtype=bool)[seq_len:]
            complete_targets = np.lib.stride_tricks.sliding_window_view(valid, pred_len).all(axis=1)
            self.window_starts = np.flatnonzero(complete_targets)

    def __len__(self):
        return len(self.window_starts)

    def __getitem__(self, index):
        index = self.window_starts[index]
        x = self.values[index:index + self.seq_len]
        y = self.values[index + self.seq_len:index + self.seq_len + self.pred_len]
        return x, y
