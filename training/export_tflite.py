"""Passo 7 — exporta UNet para TFLite FP32 (via ONNX + SavedModel)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from dataset import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, NUM_CLASSES
from evaluate import CHECKPOINT_DIR, load_model, resolve_device
from model import build_unet

EXPORT_DIR = Path(__file__).resolve().parent / "exports"
DEFAULT_TFLITE = EXPORT_DIR / "petseg_fp32.tflite"
METADATA_PATH = EXPORT_DIR / "model_metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export TFLite FP32 — Passo 7")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_iou.pt")
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    parser.add_argument("--tflite-name", type=str, default="petseg_fp32.tflite")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args()


def export_onnx(model: torch.nn.Module, onnx_path: Path) -> None:
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    print(f"ONNX salvo: {onnx_path}")


def _patch_onnx2tf_test_data() -> None:
    """Contorna .npy legado do onnx2tf que quebra no numpy 2.x."""
    import onnx2tf.onnx2tf as onnx2tf_core
    import onnx2tf.utils.common_functions as onnx2tf_common

    def _fake_test_data() -> np.ndarray:
        return np.random.randn(2, IMAGE_SIZE, IMAGE_SIZE, 3).astype(np.float32)

    # onnx2tf importa a funcao por valor no modulo principal
    onnx2tf_common.download_test_image_data = _fake_test_data
    onnx2tf_core.download_test_image_data = _fake_test_data


def convert_onnx_to_saved_model(onnx_path: Path, saved_model_dir: Path, export_dir: Path) -> None:
    import onnx2tf

    _patch_onnx2tf_test_data()

    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir, ignore_errors=True)
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    test_npy = export_dir / "onnx2tf_test_input.npy"
    # ONNX/Torch usam NCHW; onnx2tf pode manter ou transpor — tentamos NCHW primeiro
    test_input = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    np.save(test_npy, test_input)

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_model_dir),
        copy_onnx_input_output_names_to_tflite=True,
        custom_input_op_name_np_data_path=[["input", str(test_npy)]],
        check_onnx_tf_outputs_elementwise_close=False,
        check_onnx_tf_outputs_elementwise_close_full=False,
        non_verbose=True,
    )
    print(f"SavedModel: {saved_model_dir}")


def convert_saved_model_to_tflite(saved_model_dir: Path, tflite_path: Path) -> None:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = []
    tflite_bytes = converter.convert()
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(tflite_bytes)
    print(f"TFLite FP32 salvo: {tflite_path} ({len(tflite_bytes) / (1024 * 1024):.1f} MiB)")


def write_metadata(
    tflite_path: Path,
    checkpoint: dict,
    input_shape: list[int],
    output_shape: list[int],
) -> None:
    metadata = {
        "model_name": tflite_path.name,
        "format": "tflite_fp32",
        "task": "semantic_segmentation_binary",
        "classes": {"0": "background", "1": "pet"},
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "input": {
            "name": "input",
            "shape": input_shape,
            "layout": "NHWC",
            "dtype": "float32",
            "normalize": {
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
            },
            "preprocess_android": [
                "resize bitmap para 256x256",
                "float32 [0,1] por canal RGB",
                "normalized[c] = (pixel[c] - mean[c]) / std[c]",
                "tensor final: [1, 256, 256, 3]",
            ],
        },
        "output": {
            "name": "output",
            "shape": output_shape,
            "layout": "NHWC_logits",
            "dtype": "float32",
            "postprocess": "argmax na ultima dim (classe) -> mascara [256,256]",
        },
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "android_assets_hint": "copiar para android/app/src/main/assets/",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Metadata: {METADATA_PATH}")


def verify_tflite(
    pytorch_model: torch.nn.Module,
    tflite_path: Path,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = [int(v) for v in input_details[0]["shape"]]
    output_shape = [int(v) for v in output_details[0]["shape"]]

    print("\n--- TFLite I/O ---")
    print(f"  input:  {input_shape} {input_details[0]['dtype']}")
    print(f"  output: {output_shape} {output_details[0]['dtype']}")

    torch.manual_seed(0)
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        pt_logits = pytorch_model(x).cpu().numpy()

    inp = x.cpu().numpy().astype(np.float32)
    if input_shape == [1, IMAGE_SIZE, IMAGE_SIZE, 3]:
        inp = np.transpose(inp, (0, 2, 3, 1))

    interpreter.set_tensor(input_details[0]["index"], inp)
    interpreter.invoke()
    tflite_out = interpreter.get_tensor(output_details[0]["index"])

    if tflite_out.shape != pt_logits.shape:
        if tflite_out.shape == (1, IMAGE_SIZE, IMAGE_SIZE, NUM_CLASSES):
            tflite_out = np.transpose(tflite_out, (0, 3, 1, 2))
        else:
            raise RuntimeError(
                f"Shape TFLite {tflite_out.shape} != PyTorch {pt_logits.shape}"
            )

    abs_diff = float(np.mean(np.abs(tflite_out - pt_logits)))
    pt_pred = pt_logits.argmax(axis=1)
    tf_pred = tflite_out.argmax(axis=1)
    pixel_agreement = float((pt_pred == tf_pred).mean())

    print(f"  diff media logits: {abs_diff:.6f}")
    print(f"  concordancia argmax: {pixel_agreement * 100:.2f}%")

    if pixel_agreement < 0.95:
        print("  AVISO: concordancia < 95% — revisar preprocessamento no Android.")
    else:
        print("  Verificacao export: OK")

    return input_shape, output_shape


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    print("=== Passo 7 — Export TFLite FP32 ===")
    args.export_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = args.export_dir / "petseg.onnx"
    saved_model_dir = args.export_dir / "saved_model"
    tflite_path = args.export_dir / args.tflite_name

    model, checkpoint = load_model(args.checkpoint, device)
    export_onnx(model, onnx_path)
    convert_onnx_to_saved_model(onnx_path, saved_model_dir, args.export_dir)
    convert_saved_model_to_tflite(saved_model_dir, tflite_path)

    input_shape = [1, IMAGE_SIZE, IMAGE_SIZE, 3]
    output_shape = [1, IMAGE_SIZE, IMAGE_SIZE, NUM_CLASSES]
    if not args.skip_verify:
        input_shape, output_shape = verify_tflite(model, tflite_path, device)

    write_metadata(tflite_path, checkpoint, input_shape, output_shape)

    print("\nPasso 7 validado: modelo pronto para o app Android.")
    print(f"Copie {tflite_path.name} + {METADATA_PATH.name} para o projeto Android.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
