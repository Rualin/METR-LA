"""Shared feature schema and CSV input/output for training and serving."""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

MISSING_SPEED = 0.0
FEATURE_COUNT = 2
SECONDS_PER_DAY = timedelta(days=1).total_seconds()
TIMESTAMP_COLUMN = "timestamp"
MODEL_INPUT = "features"
MODEL_OUTPUT = "speeds"


@dataclass(frozen=True)
class ForecastSpec:
    sensor_count: int
    history_steps: int
    horizon_steps: int
    interval_minutes: int
    speed_mean: float
    speed_std: float
    time_of_day: bool = False

    @property
    def feature_count(self) -> int:
        return FEATURE_COUNT + 2 * self.time_of_day

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return (1, self.history_steps, self.sensor_count, self.feature_count)

    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (1, self.horizon_steps, self.sensor_count)

    @property
    def sensor_columns(self) -> list[str]:
        return [f"sensor_{index:03d}" for index in range(self.sensor_count)]

    @classmethod
    def read(cls, path: Path) -> "ForecastSpec":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def observed_speeds(speeds: np.ndarray) -> np.ndarray:
    return np.isfinite(speeds) & (speeds > MISSING_SPEED)


def encode_features(
    speeds: np.ndarray, spec: ForecastSpec, time_fraction: np.ndarray | None = None
) -> np.ndarray:
    observed = observed_speeds(speeds)
    standardized = np.zeros_like(speeds, dtype=np.float32)
    standardized[observed] = (speeds[observed] - spec.speed_mean) / spec.speed_std
    if not spec.time_of_day:
        return np.stack((standardized, observed), axis=-1, dtype=np.float32)
    if time_fraction is None or time_fraction.shape != (len(speeds),):
        raise ValueError("Provide one local time-of-day fraction per observation.")
    angle = 2 * np.pi * time_fraction
    sine = np.broadcast_to(np.sin(angle)[:, None], speeds.shape)
    cosine = np.broadcast_to(np.cos(angle)[:, None], speeds.shape)
    return np.stack((standardized, observed, sine, cosine), axis=-1, dtype=np.float32)


def read_history(path: Path, spec: ForecastSpec) -> tuple[np.ndarray, datetime]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != [TIMESTAMP_COLUMN, *spec.sensor_columns]:
            raise ValueError(
                "CSV must start with timestamp and ordered sensor columns."
            )
        times, rows = [], []
        for row in reader:
            if len(rows) == spec.history_steps:
                raise ValueError(f"Expected exactly {spec.history_steps} CSV rows.")
            if len(row) != spec.sensor_count + 1:
                raise ValueError(f"CSV row {len(rows) + 2} has the wrong column count.")
            times.append(datetime.fromisoformat(row[0]))
            speeds = [float(cell) if cell.strip() else np.nan for cell in row[1:]]
            if any(
                cell.strip() and (not np.isfinite(speed) or speed < MISSING_SPEED)
                for cell, speed in zip(row[1:], speeds)
            ):
                raise ValueError("Speeds must be finite nonnegative numbers or empty.")
            rows.append(speeds)
    if len(rows) != spec.history_steps:
        raise ValueError(f"Expected exactly {spec.history_steps} CSV rows.")
    interval = timedelta(minutes=spec.interval_minutes)
    for before, after in zip(times, times[1:]):
        if (before.tzinfo is None) != (
            after.tzinfo is None
        ) or after - before != interval:
            raise ValueError(
                "CSV timestamps must be consecutive at the configured interval."
            )
    time_fraction = None
    if spec.time_of_day:
        elapsed = [
            time - time.replace(hour=0, minute=0, second=0, microsecond=0)
            for time in times
        ]
        time_fraction = np.asarray(
            [delta.total_seconds() / SECONDS_PER_DAY for delta in elapsed]
        )
    return (
        encode_features(np.asarray(rows, dtype=np.float32), spec, time_fraction)[None],
        times[-1],
    )


def write_speeds(
    path: Path, spec: ForecastSpec, timestamps: list[datetime], speeds: np.ndarray
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([TIMESTAMP_COLUMN, *spec.sensor_columns])
        for timestamp, row in zip(timestamps, speeds, strict=True):
            writer.writerow(
                [
                    timestamp.isoformat(),
                    *(str(float(speed)) if np.isfinite(speed) else "" for speed in row),
                ]
            )


def write_forecast(
    path: Path, spec: ForecastSpec, last_timestamp: datetime, speeds: np.ndarray
) -> None:
    step = timedelta(minutes=spec.interval_minutes)
    timestamps = [
        last_timestamp + index * step for index in range(1, spec.horizon_steps + 1)
    ]
    write_speeds(path, spec, timestamps, speeds)
