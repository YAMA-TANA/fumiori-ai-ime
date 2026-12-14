@echo off
setlocal
cd /d "%~dp0"
set "YAMATANA_MULTISLOT_MODEL=%CD%\models\onnx\dual-encoder-v2-130m-int8.onnx"
if not defined FUMIORI_GPT_DIR set "FUMIORI_GPT_DIR=%CD%\models\gpt"
set "FUMIORI_CPU130_TRIAL=1"
set "FUMIORI_CPU130_OVERLAP=shared"
set "FUMIORI_MORPH_SUFFIX=1"
set "HF_HUB_OFFLINE=1"
if /i "%~1"=="--check-native" (
  python check_280.py --native
  exit /b
)
if /i "%~1"=="--check" (
  python check_280.py
  exit /b
)
python ai_ime_tray.py --start-on
if errorlevel 1 pause
