"""Train both neural architectures and evaluate them against persistence."""

import csv
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from matplotlib.figure import Figure
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from traffic_forecast.dataset import Dataset, Windows, read_dataset
from traffic_forecast.metrics import ForecastErrors, persistence
from traffic_forecast.models import ForecastModule, load_forecaster

LEARNED_MODELS = ("temporal", "graph")
MODEL_ORDER = ("persistence", *LEARNED_MODELS)
PLOT_METRICS = {
    "train_loss": "Training loss (standardized MAE)",
    "val_loss": "Validation loss (standardized MAE)",
    "val_mae": "Validation MAE (mph)",
}


def evaluate(dataset: Dataset, windows: Windows, predictor, config) -> dict[str, float]:
    spec = dataset.spec
    errors = ForecastErrors(spec.horizon_steps)
    slow_count = 0
    slow_absolute_error = 0.0
    batch_size = config.batch_size
    offsets = np.arange(spec.history_steps + spec.horizon_steps)
    for start in range(0, len(windows), batch_size):
        indices = (
            np.arange(start, min(start + batch_size, len(windows)))[:, None] + offsets
        )
        history = indices[:, : spec.history_steps]
        target = windows.speeds[indices[:, spec.history_steps :]]
        predictions = predictor(windows, history)
        mask = np.isfinite(target) & (target > 0)
        errors.update(predictions, target, mask)
        slow = mask[:, -1] & (target[:, -1] < config.slow_speed_mph)
        slow_count += np.count_nonzero(slow)
        slow_absolute_error += np.abs(
            predictions[:, -1][slow] - target[:, -1][slow]
        ).sum(dtype=np.float64)
    results = errors.summarize(spec.interval_minutes)
    if slow_count:
        horizon = spec.interval_minutes * spec.horizon_steps
        limit = config.slow_speed_mph
        results[f"mae_{horizon}min_below_{limit:g}_mph"] = (
            slow_absolute_error / slow_count
        )
    return results


def fit_model(
    root: Path,
    dataset: Dataset,
    variant: str,
    config,
    run_dir: Path,
    logger: MLFlowLogger,
) -> tuple[Path, Path, torch.device]:
    settings = config.train
    seed_everything(settings.seed, workers=True)
    adjacency = (
        dataset.adjacency
        if variant == "graph"
        else np.eye(dataset.spec.sensor_count, dtype=np.float32)
    )
    reverse = None
    if variant == "graph" and config.model.bidirectional:
        reverse = torch.from_numpy(dataset.reverse_adjacency)
    module = ForecastModule(
        dataset.spec,
        torch.from_numpy(adjacency),
        config.model.hidden_channels,
        config.model.first_kernel,
        settings.learning_rate,
        reverse_adjacency=reverse,
        lr_plateau_patience=settings.lr_plateau_patience,
        lr_plateau_factor=settings.lr_plateau_factor,
        min_learning_rate=settings.min_learning_rate,
    )
    artifacts = root / settings.checkpoint_dir
    artifacts.mkdir(parents=True, exist_ok=True)
    csv_logger = CSVLogger(save_dir=run_dir, name=variant, version="history")
    with TemporaryDirectory(prefix=f"{variant}-", dir=artifacts) as temporary:
        checkpoint = ModelCheckpoint(
            dirpath=temporary,
            filename="best",
            monitor="val_mae",
            mode="min",
            save_top_k=1,
            save_weights_only=True,
        )
        callbacks = [
            checkpoint,
            EarlyStopping(monitor="val_mae", patience=settings.patience),
            LearningRateMonitor(logging_interval="epoch"),
        ]
        trainer = Trainer(
            accelerator=settings.accelerator,
            devices=1,
            max_epochs=settings.max_epochs,
            deterministic=True,
            logger=[csv_logger, logger],
            callbacks=callbacks,
            gradient_clip_val=settings.gradient_clip_val,
            enable_progress_bar=settings.progress_bar,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        loader_options = {
            "batch_size": settings.batch_size,
            "num_workers": settings.num_workers,
            "pin_memory": trainer.strategy.root_device.type == "cuda",
        }
        trainer.fit(
            module,
            DataLoader(dataset.splits["train"], shuffle=True, **loader_options),
            DataLoader(dataset.splits["validation"], **loader_options),
        )
        final_checkpoint = artifacts / f"{variant}.ckpt"
        Path(checkpoint.best_model_path).replace(final_checkpoint)
    return (
        final_checkpoint,
        Path(csv_logger.log_dir) / "metrics.csv",
        trainer.strategy.root_device,
    )


def save_plots(run_dir: Path, histories: dict[str, Path]) -> list[Path]:
    if not histories:
        return []
    series = {}
    for model, history in histories.items():
        with history.open(newline="", encoding="utf-8") as stream:
            series[model] = list(csv.DictReader(stream))

    outputs = []
    for metric, title in PLOT_METRICS.items():
        figure = Figure(figsize=(7, 4), layout="constrained")
        axes = figure.subplots()
        for model, rows in series.items():
            points = [
                (int(row["epoch"]) + 1, float(row[metric]))
                for row in rows
                if row.get(metric)
            ]
            if points:
                epochs, values = zip(*points)
                axes.plot(epochs, values, label=model, marker=".", linewidth=1.5)
        axes.set(xlabel="Epoch", ylabel=title)
        axes.grid(alpha=0.25)
        axes.legend()
        output = run_dir / f"{metric}.png"
        figure.savefig(output, dpi=150)
        outputs.append(output)
    return outputs


def train_models(root: Path, archive: Path, config, selection: str) -> Path:
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    torch.set_num_threads(config.train.cpu_threads)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dataset = read_dataset(archive, config.data)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if config.train.run_name:
        stamp = f"{config.train.run_name}-{stamp}"
    run_dir = root / "plots" / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(config, resolve=True), encoding="utf-8"
    )
    (run_dir / "git-commit.txt").write_text(commit + "\n", encoding="utf-8")
    rows, histories, loggers = [], {}, []
    variants = MODEL_ORDER if selection == "all" else (selection,)
    for variant in variants:
        logger = MLFlowLogger(
            experiment_name=config.train.experiment,
            run_name=f"{variant}-{stamp}",
            tracking_uri=config.train.tracking_uri,
            tags={"git.commit": commit, "mlflow.source.git.commit": commit},
        )
        logger.log_hyperparams(
            {"variant": variant, **OmegaConf.to_container(config, resolve=True)}
        )
        loggers.append(logger)

        if variant == "persistence":

            def predictor(windows, indices):
                return persistence(
                    windows.speeds[indices], dataset.medians, dataset.spec.horizon_steps
                )

        else:
            checkpoint, histories[variant], device = fit_model(
                root, dataset, variant, config, run_dir, logger
            )
            model = load_forecaster(checkpoint).to(device)

            @torch.inference_mode()
            def predictor(windows, indices):
                features = torch.from_numpy(windows.inputs[indices]).to(device)
                return model.to_mph(model(features)).cpu().numpy()

        for split in config.train.evaluation_splits:
            metrics = evaluate(dataset, dataset.splits[split], predictor, config.train)
            logger.log_metrics(
                {f"final_{split}_{key}": value for key, value in metrics.items()}
            )
            rows.append({"model": variant, "split": split, **metrics})
        logger.finalize("success")

    summary = run_dir / "metrics.csv"
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with summary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    outputs = [
        summary,
        run_dir / "config.yaml",
        run_dir / "git-commit.txt",
        *save_plots(run_dir, histories),
    ]
    for logger in loggers:
        for output in outputs:
            logger.experiment.log_artifact(logger.run_id, str(output))
    return summary
