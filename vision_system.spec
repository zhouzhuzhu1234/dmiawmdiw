# -*- mode: python ; coding: utf-8 -*-

import importlib
import site

from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, copy_metadata


project_dir = Path(SPECPATH)

hik_sdk_dir = "C:\\Program Files (x86)\\Common Files\\MVS\\Runtime\\Win64_x64"

# Runtime resources (config.yaml, models, figs) are copied next to the exe by
# build_exe.ps1, so they are not bundled into _internal.
datas = []

# Include package metadata for onnxruntime runtime dependency checks.
datas += copy_metadata("onnx")
datas += copy_metadata("onnxruntime-directml")

# ---- 收集 ONNX Runtime 所有二进制文件（包括 onnxruntime.dll, onnxruntime_providers_shared.dll 等） ----
binaries = collect_dynamic_libs("onnxruntime-directml") + [
    (hik_sdk_dir, "MVS"),
]

# 额外收集 onnxruntime 的 capi 目录下所有 DLL（包含 OpenMP DLL）
try:
    import onnxruntime as ort  # onnxruntime-directml registers as 'onnxruntime'
    ort_pkg_dir = Path(ort.__file__).parent
    capi_dir = ort_pkg_dir / "capi"
    if capi_dir.is_dir():
        for dll_file in capi_dir.glob("*.dll"):
            binaries.append((str(dll_file), "onnxruntime/capi"))
except Exception:
    pass

# ---- 收集 OpenCV 的 DLL（libjpeg-turbo, libpng, zlib 等） ----
try:
    import cv2
    cv2_pkg_dir = Path(cv2.__file__).parent
    # cv2 的 DLL 通常在 site-packages/cv2 或 site-packages 下的 .libs 目录
    cv2_data_dirs = [cv2_pkg_dir]
    # 尝试查找 .libs 目录
    for parent_dir in [cv2_pkg_dir, cv2_pkg_dir.parent]:
        libs_candidate = parent_dir / ".libs"
        if libs_candidate.is_dir():
            cv2_data_dirs.append(libs_candidate)
            break
    for data_dir in cv2_data_dirs:
        for dll_file in data_dir.glob("*.dll"):
            binaries.append((str(dll_file), "."))
except Exception:
    pass

# ---- 收集 numpy 的 DLL ----
try:
    import numpy as np
    np_pkg_dir = Path(np.__file__).parent
    np_core_dir = np_pkg_dir / "core"
    if np_core_dir.is_dir():
        for dll_file in np_core_dir.glob("*.dll"):
            binaries.append((str(dll_file), "numpy/core"))
    # 也收集 .libs 中的 DLL
    libs_dir = np_pkg_dir / ".libs"
    if libs_dir.is_dir():
        for dll_file in libs_dir.glob("*.dll"):
            binaries.append((str(dll_file), "numpy/.libs"))
except Exception:
    pass

# ---- 收集 PIL 的 DLL ----
try:
    from PIL import Image
    pil_pkg_dir = Path(Image.__file__).parent
    for dll_file in pil_pkg_dir.glob("*.dll"):
        binaries.append((str(dll_file), "PIL"))
except Exception:
    pass

hiddenimports = [
    "onnxruntime",
    "onnxruntime.capi",
    "onnxruntime.capi._pybind_state",
    "onnxruntime.capi.onnxruntime_inference_collection",
    "onnxruntime.capi.onnxruntime_validation",
    "CameraParams_const",
    "CameraParams_header",
    "MvCameraControl_class",
    "MvErrorDefine_const",
    "PixelType_header",
]

a = Analysis(
    ["main.py"],
    pathex=[str(project_dir), str(project_dir / "camera")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(project_dir / "hooks" / "runtime_onnxruntime.py")],
    excludes=[
        # The service only runs ONNX inference. These optional ONNX Runtime
        # training/tooling modules pull in torch/matplotlib and can break
        # PyInstaller's bytecode analysis in mixed development environments.
        "onnxruntime.training",
        "onnxruntime.tools",
        "onnxruntime.transformers",
        "onnxruntime.quantization",
        "torch",
        "torchvision",
        "ultralytics",
        "matplotlib",
        "tensorboard",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisionSystem",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[
        "*.pyd",
    ],
    name="VisionSystem",
)
