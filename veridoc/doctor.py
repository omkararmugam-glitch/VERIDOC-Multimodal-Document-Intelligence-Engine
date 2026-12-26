"""Local hardware and dependency report."""
import importlib.util
import platform
import shutil
import subprocess
import sys

import psutil


def doctor():
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                           "--format=csv,noheader"], text=True, timeout=10).strip()
        except (subprocess.SubprocessError, OSError):
            pass
    modules = ["torch", "transformers", "cv2", "pymupdf", "PIL", "pytesseract", "mlflow"]
    dependencies = {name: importlib.util.find_spec(name) is not None for name in modules}
    torch_info = None
    if dependencies["torch"]:
        import torch
        torch_info = {"version": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    memory = psutil.virtual_memory()
    return {"platform": platform.platform(), "python": sys.version, "cpu_threads": psutil.cpu_count(),
            "ram_gib": memory.total / 2**30, "available_ram_gib": memory.available / 2**30,
            "gpu": gpu, "dependencies": dependencies, "torch": torch_info,
            "tesseract": shutil.which("tesseract")}
