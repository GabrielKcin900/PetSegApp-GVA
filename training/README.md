# Treinamento — PetSegApp

Pipeline passo a passo para segmentação semântica (Oxford-IIIT Pet + UNet).

## Ambiente (GPU local)

```bash
conda create --name deepl python=3.10 --no-default-packages
conda activate deepl
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r training/requirements.txt
```

## Passo 1 — Validar CUDA

```bash
python training/check_cuda.py
```

Esperado: `CUDA disponivel: True`, nome da GPU e `Teste tensor GPU: OK`.

## Passo 2 — Dataset + preview

Baixa Oxford-IIIT Pet, aplica subset (500 train / 100 val) e salva previews:

```bash
python training/preview_dataset.py
```

Esperado no terminal:
- `Train subset: 2944`
- `Val subset: 736`
- contagem de pixels por classe em cada amostra

Arquivos gerados em `training/outputs/dataset_preview/`:
- `train_sample_00.png` … imagem | mascara | overlay
- `val_sample_00.png`

Uso no codigo:

```python
from training.dataset import build_dataloaders

train_loader, val_loader, info = build_dataloaders(batch_size=8)
```

## Passo 3 — UNet + forward pass

Valida arquitetura e shapes de entrada/saida:

```bash
python training/check_model.py
```

Esperado:
- `Parametros treinaveis: ~31M` (ordem de grandeza)
- entrada `(B, 3, 256, 256)` → saida `(B, 2, 256, 256)`
- `Passo 3 validado: UNet pronta para treino.`

Teste rapido so com tensor fake (sem DataLoader):

```bash
python training/check_model.py --skip-dataloader
```

## Passo 4 — Treino na GPU

**Exige GPU** — nao faz fallback automatico para CPU. Se falhar, o script para e voce decide o proximo passo.

```bash
python training/train.py
```

Defaults melhorados: 40 epocas, batch 8, dataset completo (~2944/736), CE+Dice, borda ignorada, `best_iou.pt`.

```bash
python training/train.py
```

Treino anterior (subset 500): ainda suportado com `--train-size 500 --val-size 100 --epochs 30`.

Saida esperada:
- `Teste GPU forward/backward: OK`
- loss train/val por epoca (val deve tender a cair)
- `training/checkpoints/best.pt` e `last.pt`
- `training/checkpoints/history.json`

Opcoes uteis:

```bash
python training/train.py --epochs 5 --batch-size 4
```

## Passo 5 — IoU e acuracia

Avalia `best.pt` no subset de validacao com `torchmetrics`:

```bash
python training/evaluate.py
```

Esperado no terminal (ordem de grandeza apos ~10 epocas):
- Acuracia pixel > ~90%
- IoU pet > ~50%

Relatorio JSON: `training/outputs/metrics.json`

Opcional — incluir treino na avaliacao:

```bash
python training/evaluate.py --eval-train
```

## Passo 6 — Visualizacao das predicoes

Gera PNGs com 4 colunas: **Original | GT | Predicao | Overlay**:

```bash
python training/visualize_predictions.py
```

Saida: `training/outputs/predictions/val_pred_00.png` …

Opcoes:

```bash
python training/visualize_predictions.py --num-samples 8 --split train
```

## Passo 7 — Export TFLite FP32

Converte `best.pt` para `.tflite` (ONNX → SavedModel → TFLite):

```bash
pip install onnx onnx2tf tensorflow
python training/export_tflite.py
```

Saida em `training/exports/`:
- `petseg_fp32.tflite` — modelo para o Android
- `model_metadata.json` — shapes, normalizacao, pos-processamento
- `petseg.onnx` e `saved_model/` — artefatos intermediarios

## Estrutura (em construção)

```
training/
  requirements.txt    # deps (exceto torch/torchvision)
  check_cuda.py       # validacao Passo 1
  dataset.py          # Passo 2 — Oxford-IIIT Pet + subset
  preview_dataset.py  # Passo 2 — estatisticas e PNGs
  model.py            # Passo 3 — UNet
  check_model.py      # Passo 3 — validacao forward pass
  train.py            # Passo 4 — treino GPU + checkpoints
  metrics.py          # Passo 5 — torchmetrics (IoU/acc)
  evaluate.py         # Passo 5 — avaliacao do checkpoint
  visualize_predictions.py  # Passo 6 — PNGs comparativos
  export_tflite.py    # Passo 7 — TFLite FP32
```

Pastas geradas durante o treino (nao versionadas):

- `data/` — download Oxford-IIIT Pet
- `checkpoints/` — pesos do modelo
- `outputs/` — visualizacoes
- `exports/` — modelo TFLite
