# PetSegApp — Android

App de segmentação semântica de pets com TFLite FP32 (UNet, Oxford-IIIT Pet).

## Requisitos

- Android Studio Hedgehog (2023.1+) ou superior
- JDK 17
- Dispositivo/emulador Android API 24+

## Modelo

O app espera `petseg_fp32.tflite` em `app/src/main/assets/`.

Após exportar o modelo (Passo 7):

```powershell
Copy-Item training\exports\petseg_fp32.tflite android\app\src\main\assets\
```

Metadados de pré/pós-processamento: `training/exports/model_metadata.json` (época 37, `best_iou.pt`).

## Executar

1. Abra a pasta `android/` no Android Studio.
2. Sincronize o Gradle e aguarde o download das dependências.
3. Conecte o celular (depuração USB) ou use um emulador.
4. Run ▶ `app`.

## Uso

1. **Galeria** — escolha uma foto de pet.
2. **Foto** — capture uma imagem com a câmera.
3. **Inferir** — executa o modelo TFLite FP32 no dispositivo.
4. A tela inferior exibe o **overlay** ciano/verde sobre a região segmentada.

## Arquitetura

| Componente | Função |
|------------|--------|
| `MainActivity` | UI, picker de imagem, câmera, botão inferir |
| `PetSegmentationHelper` | `Interpreter` TFLite, preprocess ImageNet, argmax, overlay |

## Entrega (classroom)

Tire um print da tela com imagem original + overlay após inferência e envie junto com o link do repositório.
