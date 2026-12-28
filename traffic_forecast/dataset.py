"""Decode METR-LA and create windows contained within chronological splits."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from traffic_forecast.features import (
    ForecastSpec,
    encode_features,
    observed_speeds,
    write_speeds,
)

SPEED_CHANNEL = 0
SAMPLE_END = datetime(2012, 6, 1, 8, 0)
PARTITIONS = ("train", "validation", "test")


@dataclass(frozen=True)
class Windows:
    speeds: np.ndarray
    inputs: np.ndarray
    spec: ForecastSpec

    def __len__(self) -> int:
        return len(self.speeds) - self.spec.history_steps - self.spec.horizon_steps + 1

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boundary = index + self.spec.history_steps
        end = boundary + self.spec.horizon_steps
        features = self.inputs[index:boundary]
        targets = self.speeds[boundary:end]
        observed = observed_speeds(targets)
        standardized = np.zeros_like(targets)
        standardized[observed] = (
            targets[observed] - self.spec.speed_mean
        ) / self.spec.speed_std
        return features, standardized, observed


@dataclass(frozen=True)
class Dataset:
    spec: ForecastSpec
    adjacency: np.ndarray
    splits: dict[str, Windows]
    medians: np.ndarray


def read_dataset(path: Path, config) -> Dataset:
    with ZipFile(path) as archive:
        speeds = np.load(BytesIO(archive.read("node_values.npy")), allow_pickle=False)[
            :, :, SPEED_CHANNEL
        ].astype(np.float32)
        adjacency = np.load(
            BytesIO(archive.read("adj_mat.npy")), allow_pickle=False
        ).astype(np.float32)

    if speeds.shape[1] != config.sensor_count or adjacency.shape != (
        config.sensor_count,
        config.sensor_count,
    ):
        raise ValueError("Data and adjacency must have the configured sensor count.")
    train_end = int(len(speeds) * config.train_fraction)
    validation_end = int(
        len(speeds) * (config.train_fraction + config.validation_fraction)
    )
    parts = np.split(speeds, [train_end, validation_end])
    minimum_steps = config.history_steps + config.horizon_steps
    if any(len(part) < minimum_steps for part in parts):
        raise ValueError("Every partition must contain at least one full window.")
    train = parts[0]
    valid_train = observed_speeds(train)
    observed = train[valid_train]
    if observed.size == 0:
        raise ValueError("The training split contains no observed speeds.")
    std = float(observed.std(dtype=np.float64))
    if std <= 0:
        raise ValueError("Training speeds must have nonzero variance.")
    overall_median = float(np.median(observed))
    medians = np.asarray(
        [
            np.median(sensor[valid]) if valid.any() else overall_median
            for sensor, valid in zip(train.T, valid_train.T, strict=True)
        ],
        dtype=np.float32,
    )
    spec = ForecastSpec(
        config.sensor_count,
        config.history_steps,
        config.horizon_steps,
        config.interval_minutes,
        float(observed.mean(dtype=np.float64)),
        std,
    )

    np.fill_diagonal(adjacency, 1.0)
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    splits = {
        name: Windows(part, encode_features(part, spec), spec)
        for name, part in zip(PARTITIONS, parts, strict=True)
    }
    return Dataset(spec, adjacency, splits, medians)


def write_example(data: Dataset, path: Path) -> None:
    spec = data.spec
    speed = data.splits["test"].speeds[: spec.history_steps]
    step = timedelta(minutes=spec.interval_minutes)
    timestamps = [
        SAMPLE_END - offset * step for offset in range(spec.history_steps - 1, -1, -1)
    ]
    write_speeds(
        path, spec, timestamps, np.where(observed_speeds(speed), speed, np.nan)
    )
