"""Load CuPy only when a GPU computation starts."""
import os
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution


_dll_directories = []


@lru_cache(maxsize=1)
def load_cupy():
    if os.name == "nt":
        # Python and NVRTC locate DLLs through different Windows search paths.
        for component in ("cuda_runtime", "cuda_nvrtc"):
            try:
                wheel = distribution("nvidia-" + component.replace("_", "-") + "-cu12")
            except PackageNotFoundError:
                continue
            root = wheel.locate_file("nvidia/" + component)
            bin_dir = str(root / "bin")
            _dll_directories.append(os.add_dll_directory(bin_dir))
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            if component == "cuda_runtime":
                os.environ.setdefault("CUDA_PATH", str(root))
    try:
        import cupy
    except ModuleNotFoundError as error:
        if error.name == "cupy":
            raise RuntimeError('Install GPU dependencies with python -m pip install ".[cuda12]"') from error
        raise
    return cupy
