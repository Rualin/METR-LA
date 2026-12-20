"""Retrieve and validate the versioned METR-LA archive."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def verify_archive(path: Path, expected_digest: str) -> None:
    with path.open("rb") as stream:
        actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_digest != expected_digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual_digest}")


def download_data(destination: Path, url: str, digest: str, timeout: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(url, timeout=timeout) as response:
                shutil.copyfileobj(response, stream)
            stream.close()
            verify_archive(temporary, digest)
            temporary.replace(destination)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def dvc(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "dvc", *arguments],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )


def seed_storage(root: Path, pointer: str) -> None:
    descriptor = root / pointer
    expected = descriptor.read_bytes()
    result = dvc(root, "commit", pointer)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    written = descriptor.read_bytes()
    if expected.splitlines() != written.splitlines():
        raise ValueError(f"Unexpected change to the versioned DVC pointer {pointer}.")
    if written != expected:
        # DVC can rewrite the pointer using native line endings on Windows.
        with NamedTemporaryFile(dir=descriptor.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(expected)
                stream.close()
                temporary.replace(descriptor)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
    result = dvc(root, "push", pointer)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())


def ensure_dataset(root: Path, config) -> Path:
    archive = root / config.archive_path
    if not archive.is_file():
        pointer = f"{config.archive_path}.dvc"
        result = dvc(root, "pull", pointer)
        if result.returncode or not archive.is_file():
            download_data(
                archive,
                config.archive_url,
                config.archive_sha256,
                config.download_timeout,
            )
            seed_storage(root, pointer)
    verify_archive(archive, config.archive_sha256)
    return archive
