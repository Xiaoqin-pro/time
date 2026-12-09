"""Benchmark safe batch sizes for the remaining large-channel runs."""

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from experiments.forecasting.train_forecast import build_model
from src.forecasting_models.dlinear import DLinear
from src.forecasting_models.patchtst import PatchTST
from src.forecasting_models.tcn import TCN

SEQ = 96
PRED = 96
CASES = [
    ("DLinear", 321, [128, 256, 512]),
    ("DLinear", 862, [128, 256, 512]),
    ("TCN", 321, [64, 128, 256]),
    ("TCN", 862, [64, 128, 256]),
    ("PatchTST", 321, [16, 32, 64, 96]),
    ("PatchTST", 862, [8, 16, 32, 48]),
]


def make_model(name, channels):
    if name == "DLinear":
        return DLinear(SEQ, PRED)
    if name == "TCN":
        return TCN(channels, PRED)
    return PatchTST(SEQ, PRED, channels)


def main():
    device = torch.device("cuda")
    print("gpu", torch.cuda.get_device_name(0))
    for name, channels, batches in CASES:
        for batch in batches:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = optimizer = x = y = None
            try:
                model = make_model(name, channels).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                criterion = nn.MSELoss()
                x = torch.randn(batch, SEQ, channels, device=device)
                y = torch.randn(batch, SEQ, channels, device=device)
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    loss.backward()
                    optimizer.step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    loss.backward()
                    optimizer.step()
                end.record()
                torch.cuda.synchronize()
                sec = start.elapsed_time(end) / 1000.0 / 3.0
                peak = torch.cuda.max_memory_allocated() / 2**30
                reserved = torch.cuda.max_memory_reserved() / 2**30
                print(f"{name:8s} channels={channels:4d} batch={batch:4d} peak={peak:6.2f}GB reserved={reserved:6.2f}GB sec_step={sec:.4f}", flush=True)
            except RuntimeError as error:
                print(f"{name:8s} channels={channels:4d} batch={batch:4d} FAIL {type(error).__name__}: {str(error)[:180]}", flush=True)
            finally:
                del model, optimizer, x, y
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
