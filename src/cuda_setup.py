import os
import sys
from pathlib import Path


def setup_cuda_dlls(extra_dirs: list[str] | None = None) -> list[str]:
    """Register NVIDIA CUDA/cuDNN DLL directories on Windows before importing CUDA libs."""
    added: list[str] = []
    if sys.platform != "win32":
        return added

    candidates: list[Path] = []
    # Check inside active virtual environment site-packages/nvidia/*/bin
    venv_site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if venv_site.exists():
        for bin_dir in venv_site.glob("*/bin"):
            if bin_dir.is_dir():
                candidates.append(bin_dir)
        for lib_dir in venv_site.glob("*/lib"):
            if lib_dir.is_dir():
                candidates.append(lib_dir)

    if extra_dirs:
        for d in extra_dirs:
            p = Path(d)
            if p.is_dir():
                candidates.append(p)

    current_path = os.environ.get("PATH", "")
    path_parts = [p.lower() for p in current_path.split(os.pathsep) if p]

    for c in candidates:
        c_str = str(c.resolve())
        try:
            os.add_dll_directory(c_str)
        except Exception:
            pass
        if c_str.lower() not in path_parts:
            os.environ["PATH"] = c_str + os.pathsep + os.environ.get("PATH", "")
            path_parts.append(c_str.lower())
        added.append(c_str)

    return added
