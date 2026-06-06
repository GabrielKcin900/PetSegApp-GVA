"""Valida ambiente GPU local (Passo 1)."""

from __future__ import annotations

import sys


def main() -> int:
    print("Python:", sys.version.split()[0])

    try:
        import torch
    except ImportError:
        print("ERRO: PyTorch nao instalado.")
        print("Instale com: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        return 1

    print("PyTorch:", torch.__version__)
    print("CUDA disponivel:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        print("ERRO: CUDA nao detectada. Verifique drivers NVIDIA e instalacao cu118.")
        return 1

    device_count = torch.cuda.device_count()
    print("GPUs detectadas:", device_count)

    for index in range(device_count):
        props = torch.cuda.get_device_properties(index)
        print(f"  [{index}] {props.name} ({props.total_memory // (1024 ** 2)} MiB)")

    device = torch.device("cuda:0")
    x = torch.randn(4, 4, device=device)
    y = x @ x
    print("Teste tensor GPU: OK (shape", tuple(y.shape), ")")
    print("\nPasso 1 validado: ambiente pronto para treino.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
