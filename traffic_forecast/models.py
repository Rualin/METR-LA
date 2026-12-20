"""Spatial and temporal models with the same trainable architecture."""

from dataclasses import asdict
from pathlib import Path

import torch
from lightning.pytorch import LightningModule
from torch import nn

from traffic_forecast.features import ForecastSpec


class TemporalForecaster(nn.Module):
    def __init__(
        self,
        spec: ForecastSpec,
        adjacency: torch.Tensor,
        hidden_channels: int,
        first_kernel: int,
        reverse_adjacency: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        if not 1 <= first_kernel <= spec.history_steps:
            raise ValueError("first_kernel must fit within the input window.")
        self.encoder = nn.Sequential(
            nn.Conv1d(spec.feature_count, hidden_channels, first_kernel),
            nn.ReLU(),
            nn.Conv1d(
                hidden_channels, hidden_channels, spec.history_steps - first_kernel + 1
            ),
            nn.ReLU(),
        )
        self.transform_neighbors = nn.Linear(hidden_channels, hidden_channels)
        self.readout = nn.Linear(hidden_channels, spec.horizon_steps)
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("reverse_adjacency", reverse_adjacency)
        self.transform_reverse = (
            nn.Linear(hidden_channels, hidden_channels)
            if reverse_adjacency is not None
            else None
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        per_sensor = features.permute(0, 2, 3, 1).reshape(
            -1, self.spec.feature_count, self.spec.history_steps
        )
        local = self.encoder(per_sensor).reshape(
            features.shape[0], self.spec.sensor_count, -1
        )
        context = self.transform_neighbors(self.adjacency @ local)
        if self.transform_reverse is not None:
            reverse_context = self.transform_reverse(self.reverse_adjacency @ local)
            context = (context + reverse_context) / 2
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
        reverse_adjacency: torch.Tensor | None = None,
        lr_plateau_patience: int | None = None,
        lr_plateau_factor: float = 0.5,
        min_learning_rate: float = 0.00005,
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
            spec, adjacency, hidden_channels, first_kernel, reverse_adjacency
        )
        self.learning_rate = learning_rate
        self.lr_plateau_patience = lr_plateau_patience
        self.lr_plateau_factor = lr_plateau_factor
        self.min_learning_rate = min_learning_rate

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
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        if self.lr_plateau_patience is None:
            return optimizer
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=self.lr_plateau_patience,
            factor=self.lr_plateau_factor,
            min_lr=self.min_learning_rate,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_mae"},
        }


def load_forecaster(checkpoint: Path) -> TemporalForecaster:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    params = saved["hyper_parameters"]
    spec = ForecastSpec(**params["spec"])
    weights = saved["state_dict"]
    model = ForecastModule(
        spec,
        weights["network.adjacency"],
        params["hidden_channels"],
        params["first_kernel"],
        params["learning_rate"],
        weights.get("network.reverse_adjacency"),
    )
    model.load_state_dict(weights)
    return model.network.eval()
