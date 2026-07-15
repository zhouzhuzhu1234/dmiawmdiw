# -*- coding: utf-8 -*-
"""Runtime hook to ensure onnxruntime DLLs can be found.

This hook runs BEFORE onnxruntime is imported. It adds the onnxruntime/capi
directory to the DLL search path so that onnxruntime_pybind11_state.pyd can
find onnxruntime.dll and onnxruntime_providers_shared.dll at load time.
"""
import os
import sys


def _setup_onnxruntime_dll_path():
    if hasattr(sys, "frozen") and sys.frozen:
        base_path = sys._MEIPASS
        onnxruntime_capi = os.path.join(base_path, "onnxruntime", "capi")
        if os.path.isdir(onnxruntime_capi):
            # Python 3.8+: Use add_dll_directory for safe DLL search path addition
            try:
                # This is the recommended way on Python 3.8+ for Windows
                os.add_dll_directory(onnxruntime_capi)
            except AttributeError:
                # Fallback for older Python versions
                os.environ["PATH"] = onnxruntime_capi + os.pathsep + os.environ.get("PATH", "")


_setup_onnxruntime_dll_path()
