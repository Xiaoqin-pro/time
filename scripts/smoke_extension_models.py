"""Smoke-check the two new forecasting experts through the shared model builder."""

import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.forecasting.train_forecast import build_model


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "forecasting" / "extension_smoke"

CASES = [
    ("etth1_itransformer.json", 7, 2, True),
    ("weather_itransformer.json", 21, 2, True),
    ("traffic_itransformer.json", 862, 1, False),
    ("etth1_timemixer.json", 7, 2, True),
    ("weather_timemixer.json", 21, 2, True),
    ("traffic_timemixer.json", 862, 1, False),
    ("etth1_segrnn.json", 7, 2, True),
    ("weather_segrnn.json", 21, 2, True),
    ("traffic_segrnn.json", 862, 1, False),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []

    for config_name, channels, batch_size, backward in CASES:
        config = json.loads(
            (ROOT / "configs" / "baselines" / config_name).read_text(encoding="utf-8")
        )
        model = build_model(config, channels).to(device)
        x = torch.randn(batch_size, config["seq_len"], channels, device=device)
        y = torch.randn(batch_size, config["pred_len"], channels, device=device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = criterion(prediction, y)
        if backward:
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - started

        loss_value = float(loss.detach().cpu())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {config_name}")
        if backward:
            finite_gradient = all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            )
            if not finite_gradient:
                raise RuntimeError(f"Non-finite gradient for {config_name}")

        records.append({
            "config": config_name,
            "model": config["model"],
            "channels": channels,
            "input_shape": list(x.shape),
            "output_shape": list(prediction.shape),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "forward_backward": backward,
            "finite_loss": True,
            "finite_gradient": backward,
            "loss": loss_value,
            "seconds": elapsed,
        })

    artifact = {
        "status": "passed",
        "device": str(device),
        "cases": records,
    }
    (OUT_DIR / "smoke.json").write_text(
        json.dumps(artifact, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
