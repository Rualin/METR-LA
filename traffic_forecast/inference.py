"""Run a forecast locally or send the same tensor to a serving endpoint."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from onnxruntime import InferenceSession, SessionOptions

from traffic_forecast.features import (
    MODEL_INPUT,
    MODEL_OUTPUT,
    ForecastSpec,
    read_history,
    write_forecast,
)

ONNX_FILE = "model.onnx"
METADATA_FILE = "metadata.json"


def predict_onnx(path: Path, features: np.ndarray) -> np.ndarray:
    options = SessionOptions()
    options.intra_op_num_threads = 1
    session = InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return session.run([MODEL_OUTPUT], {MODEL_INPUT: features})[0]


def post_json(url: str, payload: dict, timeout: int) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def predict_triton(url: str, features: np.ndarray, config) -> np.ndarray:
    payload = {
        "inputs": [
            {
                "name": MODEL_INPUT,
                "shape": list(features.shape),
                "datatype": "FP32",
                "data": features.reshape(-1).tolist(),
            }
        ],
        "outputs": [{"name": MODEL_OUTPUT}],
    }
    response = post_json(
        f"{url.rstrip('/')}/v2/models/{config.model_name}/infer",
        payload,
        config.request_timeout,
    )
    result = next(
        output for output in response["outputs"] if output["name"] == MODEL_OUTPUT
    )
    return np.asarray(result["data"], dtype=np.float32).reshape(result["shape"])


def predict_mlflow(url: str, features: np.ndarray, timeout: int) -> np.ndarray:
    response = post_json(
        f"{url.rstrip('/')}/invocations",
        {"inputs": {MODEL_INPUT: features.tolist()}},
        timeout,
    )
    return np.asarray(response["predictions"][MODEL_OUTPUT], dtype=np.float32)


def predict(
    root: Path,
    source: Path,
    output: Path,
    config,
    triton_url: str | None,
    mlflow_url: str | None,
) -> None:
    bundle = root / config.bundle_dir
    spec = ForecastSpec.read(bundle / METADATA_FILE)
    features, last_timestamp = read_history(source, spec)
    if triton_url:
        speeds = predict_triton(triton_url, features, config)
    elif mlflow_url:
        speeds = predict_mlflow(mlflow_url, features, config.request_timeout)
    else:
        speeds = predict_onnx(bundle / ONNX_FILE, features)
    if speeds.shape != spec.output_shape or not np.isfinite(speeds).all():
        raise ValueError(f"Expected finite speeds with shape {spec.output_shape}.")
    write_forecast(output, spec, last_timestamp, speeds[0])
