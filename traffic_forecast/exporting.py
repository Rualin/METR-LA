"""Export a trained network to ONNX, TensorRT, Triton, and MLflow."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from traffic_forecast.dataset import read_dataset
from traffic_forecast.features import MODEL_INPUT, MODEL_OUTPUT, ForecastSpec
from traffic_forecast.inference import METADATA_FILE, ONNX_FILE, predict_onnx

TENSORRT_FILE = "model.plan"


def example_features(archive: Path, config, spec: ForecastSpec) -> np.ndarray:
    data = read_dataset(archive, config.data)
    if data.spec != spec:
        raise ValueError("Use the same data overrides as when training the checkpoint.")
    return data.splits["test"].inputs[None, : spec.history_steps].copy()


def write_triton_repository(
    root: Path, model: Path, config, spec: ForecastSpec
) -> None:
    destination = root / config.triton_repo / config.model_name
    version = destination / "1"
    version.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, version / ONNX_FILE)
    input_dims = ", ".join(map(str, spec.input_shape))
    output_dims = ", ".join(map(str, spec.output_shape))
    (destination / "config.pbtxt").write_text(
        f'name: "{config.model_name}"\n'
        'backend: "onnxruntime"\n'
        "max_batch_size: 0\n"
        f'input [ {{ name: "{MODEL_INPUT}" data_type: TYPE_FP32 '
        f"dims: [{input_dims}] }} ]\n"
        f'output [ {{ name: "{MODEL_OUTPUT}" data_type: TYPE_FP32 '
        f"dims: [{output_dims}] }} ]\n"
        "instance_group [ { kind: KIND_CPU count: 1 } ]\n",
        encoding="utf-8",
    )


def export_bundle(root: Path, checkpoint: Path, archive: Path, config) -> Path:
    import onnx
    import torch

    from traffic_forecast.models import load_forecaster

    class ProductionForecast(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, features):
            return self.network.to_mph(self.network(features))

    torch.set_num_threads(config.train.cpu_threads)
    network = load_forecaster(checkpoint)
    model = ProductionForecast(network).eval()
    spec = network.spec
    features = example_features(archive, config, spec)
    example = torch.from_numpy(features)
    bundle = root / config.serving.bundle_dir
    bundle.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="onnx-", dir=bundle) as work:
        staging = Path(work)
        staged_model = staging / ONNX_FILE
        with torch.no_grad():
            torch.onnx.export(
                model,
                example,
                staged_model,
                input_names=[MODEL_INPUT],
                output_names=[MODEL_OUTPUT],
                opset_version=config.serving.opset,
                dynamo=False,
            )
            expected = model(example).numpy()
        onnx.checker.check_model(staged_model)
        predicted = predict_onnx(staged_model, features)
        check_parity(predicted, expected, config.serving)
        spec.write(staging / METADATA_FILE)
        for filename in (ONNX_FILE, METADATA_FILE):
            (staging / filename).replace(bundle / filename)
    write_triton_repository(root, bundle / ONNX_FILE, config.serving, spec)
    return bundle


def check_parity(predicted: np.ndarray, expected: np.ndarray, config) -> None:
    if predicted.shape != expected.shape or not np.isfinite(predicted).all():
        raise ValueError("Unexpected output shape or nonfinite model predictions.")
    np.testing.assert_allclose(
        predicted, expected, rtol=config.parity_rtol, atol=config.parity_atol
    )
    print(f"Maximum absolute difference: {np.abs(predicted - expected).max():.8f} mph")


def build_engine(model_path: Path, logger, config):
    import tensorrt as trt

    with trt.Builder(logger) as builder:
        network = builder.create_network()
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(model_path)):
            errors = "\n".join(
                str(parser.get_error(index)) for index in range(parser.num_errors)
            )
            raise RuntimeError(f"TensorRT ONNX parsing failed:\n{errors}")
        options = builder.create_builder_config()
        options.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, config.workspace_mib * 1024**2
        )
        options.clear_flag(trt.BuilderFlag.TF32)
        serialized = builder.build_serialized_network(network, options)
        if serialized is None:
            raise RuntimeError("TensorRT engine build failed.")
        return bytes(serialized)


def predict_engine(engine_bytes: bytes, logger, features: np.ndarray) -> np.ndarray:
    import tensorrt as trt
    import torch

    with trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise RuntimeError("TensorRT engine could not be deserialized.")
        context = engine.create_execution_context()
        shape = tuple(engine.get_tensor_shape(MODEL_OUTPUT))
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            input_tensor = torch.from_numpy(features).to("cuda").contiguous()
            output = torch.empty(shape, dtype=torch.float32, device="cuda")
            context.set_tensor_address(MODEL_INPUT, input_tensor.data_ptr())
            context.set_tensor_address(MODEL_OUTPUT, output.data_ptr())
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
        stream.synchronize()
        return output.cpu().numpy()


def export_engine(root: Path, archive: Path, config) -> Path:
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "TensorRT conversion requires NVIDIA CUDA and the cuda extra."
        )
    bundle = root / config.serving.bundle_dir
    source = bundle / ONNX_FILE
    spec = ForecastSpec.read(bundle / METADATA_FILE)
    features = example_features(archive, config, spec)
    # Initialize the current CUDA device before creating the TensorRT builder.
    torch.cuda.init()
    logger = trt.Logger(trt.Logger.WARNING)
    serialized = build_engine(source, logger, config.serving)
    predicted = predict_engine(serialized, logger, features)
    expected = predict_onnx(source, features)
    check_parity(predicted, expected, config.serving)
    output = bundle / TENSORRT_FILE
    with TemporaryDirectory(prefix="tensorrt-", dir=bundle) as work:
        staged = Path(work) / TENSORRT_FILE
        staged.write_bytes(serialized)
        staged.replace(output)
    return output


def export_mlflow_bundle(root: Path, config) -> Path:
    import mlflow.onnx
    import onnx
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec

    bundle = root / config.bundle_dir
    spec = ForecastSpec.read(bundle / METADATA_FILE)
    model = onnx.load(bundle / ONNX_FILE)
    target = root / config.mlflow_dir
    target.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix="model-", dir=target))
    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype("float32"), spec.input_shape, MODEL_INPUT)]),
        outputs=Schema(
            [TensorSpec(np.dtype("float32"), spec.output_shape, MODEL_OUTPUT)]
        ),
    )
    mlflow.onnx.save_model(
        model,
        destination,
        signature=signature,
        onnx_execution_providers=["CPUExecutionProvider"],
        pip_requirements=mlflow.onnx.get_default_pip_requirements(),
    )
    return destination
