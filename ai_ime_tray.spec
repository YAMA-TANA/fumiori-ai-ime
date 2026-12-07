# -*- mode: python ; coding: utf-8 -*-

import os
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs
from scripts.release_version import (
    DEFAULT_PRODUCT_VERSION,
    DEFAULT_RELEASE_LABEL,
    write_pyinstaller_version_info,
)

ROOT = Path(os.path.abspath(".")).resolve()
VERSION_INFO = write_pyinstaller_version_info(
    ROOT / "build" / "pyinstaller-version-info.txt",
    os.environ.get("YAMATANA_PRODUCT_VERSION", DEFAULT_PRODUCT_VERSION),
    os.environ.get("YAMATANA_RELEASE_LABEL", DEFAULT_RELEASE_LABEL),
)
INSTALLED_RUNTIME = Path(os.environ.get(
    "YAMATANA_INSTALLED_RUNTIME",
    r"C:\Program Files (x86)\Yamatana AI IME\ai_runtime\_internal",
))


def asset(local_path, installed_path):
    local = ROOT / local_path
    if local.exists():
        return str(local)
    installed = INSTALLED_RUNTIME / installed_path
    if installed.exists():
        return str(installed)
    return str(local)


def staged_asset(local_path, installed_path, output_name):
    """Copy a model to a stable package name before PyInstaller collects it."""
    source = Path(asset(local_path, installed_path))
    if source.name == output_name:
        return str(source)
    staged = ROOT / "build" / "pyinstaller-models" / output_name
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, staged)
    return str(staged)

block_cipher = None

# Keep distribution lightweight and within Windows Installer 2GB limit.
# ONNX Runtime leverages DirectML (DmlExecutionProvider) for universal GPU acceleration
# without bundling 2.3GB of redundant CUDA/cuDNN DLLs.
cuda_binaries = []

multislot_dir = os.environ.get("YAMATANA_BUNDLE_MULTISLOT")
all_datas = [
    (staged_asset('build/onnx-model-70m-dual-encoder/dual-encoder-70m-int8.onnx', 'models/onnx/dual-encoder-70m-int8.onnx', 'dual-encoder-70m-int8.onnx'), 'models/onnx'),
    (staged_asset('build/onnx-model-70m-lora3-20260909/ruri-ime-fp16.onnx', 'models/onnx/ruri-ime-lora3-fp16.onnx', 'ruri-ime-lora3-fp16.onnx'), 'models/onnx'),
    (staged_asset('build/onnx-model-70m-lora3-20260909/ruri-ime-int8.onnx', 'models/onnx/ruri-ime-lora3-int8.onnx', 'ruri-ime-lora3-int8.onnx'), 'models/onnx'),
    (staged_asset('build/onnx-model-70m-lora6-preceding-only-20260915/ruri-ime-fp16.onnx', 'models/onnx/ruri-ime-lora6-fp16.onnx', 'ruri-ime-lora6-fp16.onnx'), 'models/onnx'),
    (staged_asset('build/onnx-model-70m-lora6-preceding-only-20260915/ruri-ime-int8.onnx', 'models/onnx/ruri-ime-lora6-int8.onnx', 'ruri-ime-lora6-int8.onnx'), 'models/onnx'),
    (asset('data/massive_homophone_database.json', 'data/massive_homophone_database.json'), 'data'),
    ('PRIVACY.md', 'documents'),
    ('LICENSE', 'documents'),
    ('NOTICE', 'documents'),
    ('THIRD_PARTY_LICENSES.md', 'documents'),
    ('docs/SYSTEM_REQUIREMENTS_JA.md', 'documents'),
    ('docs/README_DISTRIBUTION_JA.md', 'documents'),
]

if multislot_dir:
    from scripts.build_candidate_vectors import packaged_vector_count

    model_root = Path(multislot_dir).resolve()
    multislot_model = None
    for candidate_name in (
        "dual-encoder-v2-130m-int8.onnx",
        "dual-encoder-v2-130m-fp16.onnx",
        "dual-encoder-v2-70m-int8.onnx",
        "dual-encoder-v2-70m-fp16.onnx",
    ):
        p = model_root / candidate_name
        if p.is_file():
            multislot_model = p
            break
    if multislot_model is None:
        raise FileNotFoundError(f"No Multi-Slot ONNX model found in {model_root}")
    for filename in (multislot_model.name, "proj_heads.npz", "tokenizer.json",
                     "candidate_vectors.sqlite3"):
        source = model_root / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        all_datas.append((str(source), "models/onnx"))
    if not packaged_vector_count(multislot_model,
                                 model_root / "candidate_vectors.sqlite3"):
        raise ValueError("The bundled Multi-Slot candidate vectors are incomplete or use different weights")
    calibration = model_root / "ranking_calibration.json"
    if calibration.is_file():
        all_datas.append((str(calibration), "models/onnx"))
else:
    all_datas.extend([
        (staged_asset('build/onnx-model-70m-dual-encoder/dual-encoder-70m-fp16.onnx', 'models/onnx/dual-encoder-70m-fp16.onnx', 'dual-encoder-70m-fp16.onnx'), 'models/onnx'),
        (asset('build/onnx-model-70m-dual-encoder/tokenizer.json', 'models/onnx/tokenizer.json'), 'models/onnx'),
    ])

all_hidden = [
    'pystray',
    'pystray._win32',
    'PIL',
    'PIL.Image',
    'PIL.ImageDraw',
    'PIL.ImageFont',
    'tkinter',
    'tkinter.ttk',
    'tkinter.messagebox',
    'tkinter.filedialog',
    'numpy',
    'onnxruntime',
    'onnxruntime.capi._pybind_state',
    'tokenizers',
    'product_settings',
    'settings_ui',
    'onboarding_ui',
    'ranker.ranker',
    'ranker.onnx_ranker',
    'ranker.onnx_dual_encoder_base',
    'ranker.onnx_dual_encoder_ranker',
    'ranker.multislot',
    'ranker.typo_corrector',
    'ranker.custom_rules',
    'ranker.user_dictionary',
    'ranker.live_conversion',
    'ranker.persistent_embedding_store',
    'ranker.lexicon',
    'ranker.scoring',
    'ranker.protocol',
    'ranker.loading_ui',
    'client.windows_pipe',
]

a = Analysis(
    ['ai_ime_tray.py'],
    pathex=[str(ROOT)],
    binaries=cuda_binaries,
    datas=all_datas,
    hiddenimports=all_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'torch', 'transformers', 'matplotlib', 'scipy', 'pandas', 'nltk', 'pygame',
        'diffusers', 'yt_dlp', 'librosa', 'datasets', 'pyarrow', 'sqlalchemy',
        'uvicorn', 'fastapi', 'starlette', 'rich', 'optuna', 'lightning',
        'aiohttp', 'aiofiles', 'gradio', 'gradio_client', 'openai', 'typer',
        'soundfile', 'torchaudio', 'torchvision', 'trio', 'anyio', 'httpx', 'httpcore',
        'peft', 'tensorboard', 'huggingface_hub', 'requests',
        'pkg_resources', 'setuptools', 'onnxruntime.transformers',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Strip unnecessary heavy CUDA/cuDNN/TensorRT DLLs (1.3GB+) pulled in by onnxruntime-gpu hook.
# DirectML (DmlExecutionProvider) provides universal, lightweight DirectX 12 GPU acceleration.
heavy_prefixes = ('cublas', 'cudnn', 'cufft', 'curand', 'cusolver', 'cusparse', 'nvrtc', 'onnxruntime_providers_cuda', 'onnxruntime_providers_tensorrt')
a.binaries = [b for b in a.binaries if not any(Path(b[0]).name.lower().startswith(p) for p in heavy_prefixes)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='YamatanaAIIME',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    version=str(VERSION_INFO),
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='YamatanaAIIME',
)
