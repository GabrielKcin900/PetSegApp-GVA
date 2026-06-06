@echo off
set SRC=%~dp0..\training\exports\petseg_fp32.tflite
set DST=%~dp0app\src\main\assets\petseg_fp32.tflite

if not exist "%SRC%" (
    echo Modelo nao encontrado. Execute primeiro:
    echo   python training/export_tflite.py --checkpoint training/checkpoints/best_iou.pt --device cpu
    exit /b 1
)

if not exist "%~dp0app\src\main\assets" mkdir "%~dp0app\src\main\assets"
copy /Y "%SRC%" "%DST%"
echo Modelo copiado para %DST%
