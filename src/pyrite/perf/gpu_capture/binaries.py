"""SASS/PTX extraction from the profiling build's CuPy kernel cache.

A ``--line-info`` capture compiles into a profiling-only ``CUPY_CACHE_DIR``.
Each cached entry holds a checksum prefix and an ELF cubin; the cubin is
copied out and disassembled with ``cuobjdump -sass`` and ``nvdisasm -g``
(SASS with source-line annotations). NVRTC cubins normally embed no PTX; a
missing PTX is recorded with that reason. Only entries whose cubin contains
a symbol matching the kernel regex are extracted when one is given.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .tools import find_tool

_ELF = b"\x7fELF"


def cubin_payload(data: bytes) -> bytes | None:
    """The ELF cubin inside one CuPy cache entry, or None."""
    offset = data.find(_ELF, 0, 128)
    return data[offset:] if offset >= 0 else None


def _run_to(argv: list[str], path: Path) -> str | None:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{argv[0]} did not run: {exc}"
    if result.returncode != 0 or not result.stdout.strip():
        return f"{Path(argv[0]).name} exited {result.returncode}: {result.stderr.strip()[:200]}"
    path.write_text(result.stdout, encoding="utf-8")
    return None


def extract(cache_dir: Path, out_dir: Path, kernel_regex: str | None = None) -> dict:
    """Write cubins plus SASS/PTX dumps for matching cache entries; return an index."""
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    if not cache_dir.is_dir():
        return {"entries": [], "reason": f"profiling kernel cache {cache_dir} does not exist"}
    cuobjdump, nvdisasm = find_tool("cuobjdump"), find_tool("nvdisasm")
    pattern = re.compile(kernel_regex.encode()) if kernel_regex else None
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(p for p in cache_dir.iterdir() if p.is_file() and p.suffix != ".cu"):
        cubin = cubin_payload(path.read_bytes())
        if cubin is None or (
            pattern is not None and not any(pattern.search(s) for s in cubin.split(b"\0"))
        ):
            continue  # the regex is matched against each NUL-terminated cubin string
        stem = out_dir / path.name.split(".")[0]
        stem.with_suffix(".cubin").write_bytes(cubin)
        entry = {"cubin": stem.with_suffix(".cubin").name, "sass": None, "line_sass": None}
        reasons = {}
        if cuobjdump is None:
            reasons["sass"] = reasons["ptx"] = "cuobjdump not found"
        else:
            reasons["sass"] = _run_to(
                [cuobjdump, "-sass", str(stem.with_suffix(".cubin"))], stem.with_suffix(".sass")
            )
            ptx = _run_to(
                [cuobjdump, "-ptx", str(stem.with_suffix(".cubin"))], stem.with_suffix(".ptx")
            )
            reasons["ptx"] = ptx and f"no embedded PTX (NVRTC cubin): {ptx}"
        if nvdisasm is None:
            reasons["line_sass"] = "nvdisasm not found"
        else:
            reasons["line_sass"] = _run_to(
                [nvdisasm, "-g", "-c", str(stem.with_suffix(".cubin"))],
                stem.with_suffix(".line.sass"),
            )
        for key, suffix in (("sass", ".sass"), ("ptx", ".ptx"), ("line_sass", ".line.sass")):
            entry[key] = stem.with_suffix(suffix).name if reasons[key] is None else None
        entry["reasons"] = {key: value for key, value in reasons.items() if value}
        source = path.with_name(path.name + ".cu")  # CUPY_CACHE_SAVE_CUDA_SOURCE
        entry["source"] = source.name if source.is_file() else None
        entries.append(entry)
    reason = None if entries else "no cached cubin matched the kernel filter"
    return {"entries": entries, "reason": reason}
