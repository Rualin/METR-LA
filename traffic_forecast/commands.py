"""Command-line entry points for the METR-LA forecasting package."""

from pathlib import Path

import click
from hydra import compose, initialize_config_module
from hydra.errors import HydraException
from omegaconf import OmegaConf

from traffic_forecast.storage import ensure_dataset


def compose_config(overrides: tuple[str, ...]):
    try:
        with initialize_config_module(
            config_module="traffic_forecast.configs", version_base=None
        ):
            config = compose(config_name="config", overrides=list(overrides))
        OmegaConf.resolve(config)
    except HydraException as error:
        raise click.ClickException(str(error)) from error
    return config


@click.group()
@click.option(
    "--root",
    default=Path.cwd,
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    help="Root of the cloned project containing the DVC configuration.",
)
@click.pass_context
def main(context: click.Context, root: Path) -> None:
    """Train and run a METR-LA traffic speed forecaster."""
    context.obj = root.resolve()


@main.command()
@click.option(
    "--example", type=click.Path(path_type=Path), help="Write a real CSV window."
)
@click.argument("overrides", nargs=-1)
@click.pass_obj
def prepare(root: Path, example: Path | None, overrides: tuple[str, ...]) -> None:
    """Restore the archive and check the chronological partitions."""
    from traffic_forecast.dataset import read_dataset, write_example

    config = compose_config(overrides)
    archive = ensure_dataset(root, config.data)
    data = read_dataset(archive, config.data)
    click.echo(f"Archive: {archive}")
    for name, windows in data.splits.items():
        click.echo(f"{name}: {len(windows.speeds)} timestamps, {len(windows)} windows")
    if example is not None:
        write_example(data, root / example)
        click.echo(f"Example: {root / example}")


@main.command()
@click.option(
    "--model",
    type=click.Choice(["all", "persistence", "temporal", "graph"]),
    default="all",
    show_default=True,
)
@click.argument("overrides", nargs=-1)
@click.pass_obj
def train(root: Path, model: str, overrides: tuple[str, ...]) -> None:
    """Train, evaluate and log forecasts using Hydra key=value overrides."""
    from traffic_forecast.training import train_models

    config = compose_config(overrides)
    archive = ensure_dataset(root, config.data)
    results = train_models(root, archive, config, model)
    click.echo(f"Results: {results}")


@main.command("export-onnx")
@click.option(
    "--checkpoint", default="artifacts/graph.ckpt", type=click.Path(path_type=Path)
)
@click.argument("overrides", nargs=-1)
@click.pass_obj
def export_onnx(root: Path, checkpoint: Path, overrides: tuple[str, ...]) -> None:
    """Build the ONNX bundle and Triton model repository."""
    from traffic_forecast.exporting import export_bundle

    config = compose_config(overrides)
    archive = ensure_dataset(root, config.data)
    bundle = export_bundle(root, root / checkpoint, archive, config)
    click.echo(f"ONNX bundle: {bundle}")


@main.command("export-tensorrt")
@click.argument("overrides", nargs=-1)
@click.pass_obj
def export_tensorrt(root: Path, overrides: tuple[str, ...]) -> None:
    """Build a TensorRT engine from ONNX and compare predictions on CUDA."""
    from traffic_forecast.exporting import export_engine

    config = compose_config(overrides)
    archive = ensure_dataset(root, config.data)
    engine = export_engine(root, archive, config)
    click.echo(f"TensorRT engine: {engine}")


@main.command("export-mlflow")
@click.argument("overrides", nargs=-1)
@click.pass_obj
def export_mlflow(root: Path, overrides: tuple[str, ...]) -> None:
    """Build an MLflow Serving bundle from the exported ONNX model."""
    from traffic_forecast.exporting import export_mlflow_bundle

    config = compose_config(overrides)
    path = export_mlflow_bundle(root, config.serving)
    click.echo(f"MLflow bundle: {path}")


@main.command()
@click.option("--input", "input_path", type=click.Path(path_type=Path), required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option(
    "--triton-url", help="Triton server base URL, e.g. http://localhost:8000."
)
@click.option(
    "--mlflow-url", help="MLflow Serving base URL, e.g. http://localhost:5001."
)
@click.argument("overrides", nargs=-1)
@click.pass_obj
def infer(
    root: Path,
    input_path: Path,
    output: Path,
    triton_url: str | None,
    mlflow_url: str | None,
    overrides: tuple[str, ...],
) -> None:
    """Forecast traffic speeds for the next six timestamps."""
    from traffic_forecast.inference import predict

    if triton_url and mlflow_url:
        raise click.UsageError("Choose only one serving endpoint.")
    config = compose_config(overrides)
    ensure_dataset(root, config.data)
    try:
        predict(
            root,
            root / input_path,
            root / output,
            config.serving,
            triton_url,
            mlflow_url,
        )
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"Forecast: {root / output}")


if __name__ == "__main__":
    main()
