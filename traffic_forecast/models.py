"""Spatial and temporal models with the same trainable architecture."""

from dataclasses import asdict
from pathlib import Path

import torch
from lightning.pytorch import LightningModule
from torch import nn

from traffic_forecast.features import FEATURE_COUNT, ForecastSpec


class TemporalForecaster(nn.Module):
    def __init__(
        self,
        spec: ForecastSpec,
        adjacency: torch.Tensor,
        hidden_channels: int,
        first_kernel: int,
    ) -> None:
        super().__init__()
        self.spec = spec
        if not 1 <= first_kernel <= spec.history_steps:
            raise ValueError("first_kernel must fit within the input window.")
        self.encoder = nn.Sequential(
            nn.Conv1d(FEATURE_COUNT, hidden_channels, first_kernel),
            nn.ReLU(),
            nn.Conv1d(
                hidden_channels, hidden_channels, spec.history_steps - first_kernel + 1
            ),
            nn.ReLU(),
        )
        self.transform_neighbors = nn.Linear(hidden_channels, hidden_channels)
        self.readout = nn.Linear(hidden_channels, spec.horizon_steps)
        self.register_buffer("adjacency", adjacency)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        per_sensor = features.permute(0, 2, 3, 1).reshape(
            -1, FEATURE_COUNT, self.spec.history_steps
        )
        local = self.encoder(per_sensor).reshape(
            features.shape[0], self.spec.sensor_count, -1
        )
        context = self.transform_neighbors(self.adjacency @ local)
        return self.readout((local + context).relu()).transpose(1, 2)

    def to_mph(self, forecast: torch.Tensor) -> torch.Tensor:
        return (forecast * self.spec.speed_std + self.spec.speed_mean).clamp_min(0.0)


class ForecastModule(LightningModule):
    def __init__(
        self,
        spec: ForecastSpec,
        adjacency: torch.Tensor,
        hidden_channels: int,
        first_kernel: int,
        learning_rate: float,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "spec": asdict(spec),
                "hidden_channels": hidden_channels,
                "first_kernel": first_kernel,
                "learning_rate": learning_rate,
            },
            logger=False,
        )
        self.network = TemporalForecaster(
            spec, adjacency, hidden_channels, first_kernel
        )
        self.learning_rate = learning_rate

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        features, target, observed = batch
        prediction = self(features)
        count = observed.sum().clamp_min(1)
        loss = ((prediction - target).abs() * observed).sum() / count
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=count)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        features, target, observed = batch
        prediction = self(features)
        count = observed.sum().clamp_min(1)
        loss = ((prediction - target).abs() * observed).sum() / count
        actual = target * self.network.spec.speed_std + self.network.spec.speed_mean
        mae = (
            (self.network.to_mph(prediction) - actual).abs() * observed
        ).sum() / count
        self.log("val_loss", loss, batch_size=count)
        self.log("val_mae", mae, prog_bar=True, batch_size=count)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


def load_forecaster(checkpoint: Path) -> TemporalForecaster:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    params = saved["hyper_parameters"]
    spec = ForecastSpec(**params["spec"])
    model = ForecastModule(
        spec,
        torch.eye(spec.sensor_count),
        params["hidden_channels"],
        params["first_kernel"],
        params["learning_rate"],
    )
    model.load_state_dict(saved["state_dict"])
    return model.network.eval()
