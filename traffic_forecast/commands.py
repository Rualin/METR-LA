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


if __name__ == "__main__":
    main()
