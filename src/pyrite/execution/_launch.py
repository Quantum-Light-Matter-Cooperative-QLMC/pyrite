"""Shell launch shared by native SLURM arrays and SLURM Dask workers."""

from __future__ import annotations

import shlex

from .._compute import AUTO_GPU


def gpu_launch(request: str, python: str) -> list[str]:
    """Select before importing PyRITE's backend or starting a worker nanny."""
    initial_python = shlex.quote(python)
    lines = [f"pyrite_backend=$({initial_python} -m pyrite._compute {request}) || exit 1"]
    if request == AUTO_GPU:
        lines += [
            'case "$pyrite_backend" in',
            f"  cuda) pyrite_python=${{PYRITE_CUDA_PYTHON:-{initial_python}}} ;;",
            f"  rocm) pyrite_python=${{PYRITE_ROCM_PYTHON:-{initial_python}}} ;;",
            "esac",
        ]
    lines.append(
        "export PYRITE_MC_BACKEND=" + ('"$pyrite_backend"' if request == AUTO_GPU else request)
    )
    return lines
