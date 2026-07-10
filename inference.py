import numpy as np
import onnxruntime as ort


def run_onnx_inference(
    onnx_path: str, input_coords: np.ndarray, enable_tensorrt: bool = False
) -> np.ndarray:
  # Configure execution providers in priority order
  if enable_tensorrt:
    providers = [
        (
            "TensorrtExecutionProvider",
            {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": "./trt_cache",
            },
        ),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
  else:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

  session = ort.InferenceSession(onnx_path, providers=providers)

  input_name = session.get_inputs()[0].name
  output_name = session.get_outputs()[0].name

  input_data = input_coords.astype(np.float32)

  outputs = session.run([output_name], {input_name: input_data})
  return outputs[0]


if __name__ == "__main__":
  onnx_file = "MF_PINN_model.onnx"
  sample_input = np.array([[0.5, 0.2, 1.0]], dtype=np.float32)

  # Run inference via CUDA / GPU execution
  prediction = run_onnx_inference(
      onnx_file, sample_input, enable_tensorrt=False
  )

  print(f"Active Provider: {ort.InferenceSession(onnx_file).get_providers()}")
  print(f"Input Coordinate (x, y, t): {sample_input}")
  print(f"ONNX Runtime Output (u, v, p): {prediction}")