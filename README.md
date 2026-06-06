# PetSegApp

Segmentação semântica de pets (Oxford-IIIT Pet) com UNet, métricas IoU/acurácia e implantação Android (TFLite FP32).

## Documentação

- [Especificação da atividade](especificacoes.md)
- [Referências](docs/referencias.md)
- [Tutorial Android (DIP)](docs/tutorial-dip-android.md)
- [Treinamento](training/README.md)
- [App Android](android/README.md)

## Resultados (checkpoint `best_iou.pt`, época 37)

| Métrica (val) | Valor |
|---------------|-------|
| IoU pet | 75,25% |
| Acurácia pixel | 90,6% |
| IoU macro | 81% |

## Treinamento

```bash
conda activate deepl
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r training/requirements.txt
python training/check_cuda.py
python training/train.py
python training/evaluate.py --checkpoint training/checkpoints/best_iou.pt
python training/export_tflite.py --checkpoint training/checkpoints/best_iou.pt --device cpu
```

## App Android

1. Exporte o TFLite (comando acima).
2. Copie o modelo: `training/exports/petseg_fp32.tflite` → `android/app/src/main/assets/`.
3. Abra `android/` no Android Studio e execute no dispositivo.
4. Galeria/Foto → **Inferir** → overlay da máscara na imagem.

## Entregáveis

- Print do app com segmentação funcionando

<img width="738" height="1600" alt="WhatsApp Image 2026-06-06 at 20 36 35" src="https://github.com/user-attachments/assets/38854c60-f7af-4168-9d2d-0873b76d8f73" />

- Link do repositório (classroom): https://github.com/GabrielKcin900/PetSegApp-GVA.git

