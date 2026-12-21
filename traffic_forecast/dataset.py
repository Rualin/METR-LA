"""Decode METR-LA and create windows contained within chronological splits."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from traffic_forecast.features import (
    SECONDS_PER_DAY,
    ForecastSpec,
    encode_features,
    observed_speeds,
    write_speeds,
)

SPEED_CHANNEL = 0
TIME_CHANNEL = 1
SAMPLE_END = datetime(2012, 6, 1, 8, 0)
PARTITIONS = ("train", "validation", "test")


@dataclass(frozen=True)
class Windows:
    speeds: np.ndarray
    inputs: np.ndarray
    spec: ForecastSpec
    time_fraction: np.ndarray

    def __len__(self) -> int:
        return len(self.speeds) - self.spec.history_steps - self.spec.horizon_steps + 1

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boundary = index + self.spec.history_steps
        end = boundary + self.spec.horizon_steps
        features = self.inputs[index:boundary]
        standardized = self.inputs[boundary:end, :, 0]
        observed = self.inputs[boundary:end, :, 1].astype(bool)
        return features, standardized, observed


@dataclass(frozen=True)
class Dataset:
    spec: ForecastSpec
    adjacency: np.ndarray
    reverse_adjacency: np.ndarray
    splits: dict[str, Windows]
    medians: np.ndarray


def normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    weights = adjacency.copy()
    np.fill_diagonal(weights, 1.0)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def read_dataset(path: Path, config) -> Dataset:
    with ZipFile(path) as archive:
        values = np.load(BytesIO(archive.read("node_values.npy")), allow_pickle=False)
        speeds = values[:, :, SPEED_CHANNEL].astype(np.float32)
        time_fraction = values[:, 0, TIME_CHANNEL].copy()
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
    boundaries = [train_end, validation_end]
    parts = np.split(speeds, boundaries)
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
        config.time_of_day,
    )

    splits = {
        name: Windows(part, encode_features(part, spec, clock), spec, clock)
        for name, part, clock in zip(
            PARTITIONS, parts, np.split(time_fraction, boundaries), strict=True
        )
    }
    return Dataset(
        spec,
        normalize_adjacency(adjacency),
        normalize_adjacency(adjacency.T),
        splits,
        medians,
    )


def write_example(data: Dataset, path: Path) -> None:
    spec = data.spec
    test = data.splits["test"]
    speed = test.speeds[: spec.history_steps]
    step = timedelta(minutes=spec.interval_minutes)
    end = SAMPLE_END
    if spec.time_of_day:
        clock_seconds = round(
            test.time_fraction[spec.history_steps - 1] * SECONDS_PER_DAY
        )
        end = end.replace(hour=0, minute=0) + timedelta(seconds=clock_seconds)
    timestamps = [
        end - offset * step for offset in range(spec.history_steps - 1, -1, -1)
    ]
    write_speeds(
        path, spec, timestamps, np.where(observed_speeds(speed), speed, np.nan)
    )
