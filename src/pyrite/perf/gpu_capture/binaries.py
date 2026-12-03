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

from .tools import find_tool, tool_version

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


def _mismatch_hint(tool: str | None, nvrtc_version: str | None) -> str:
    if tool is None:
        return ""
    version = tool_version(tool)
    if not version or not nvrtc_version or version.startswith(nvrtc_version):
        return ""
    return (
        f" [{Path(tool).name} is CUDA {version}; the cubins come from NVRTC {nvrtc_version}: "
        "use matching tools, or ncu/source-sass.csv]"
    )


def _dump(cubin: Path, tools: tuple[str | None, str | None], nvrtc_version: str | None) -> dict:
    """SASS, PTX and line-annotated SASS next to ``cubin``, with reasons for gaps."""
    cuobjdump, nvdisasm = tools
    reasons: dict[str, str | None] = {}
    if cuobjdump is None:
        reasons["sass"] = reasons["ptx"] = "cuobjdump not found"
    else:
        reasons["sass"] = _run_to([cuobjdump, "-sass", str(cubin)], cubin.with_suffix(".sass"))
        ptx = _run_to([cuobjdump, "-ptx", str(cubin)], cubin.with_suffix(".ptx"))
        reasons["ptx"] = ptx and f"no embedded PTX (NVRTC cubin): {ptx}"
    if nvdisasm is None:
        reasons["line_sass"] = "nvdisasm not found"
    else:
        reasons["line_sass"] = _run_to(
            [nvdisasm, "-g", "-c", str(cubin)], cubin.with_suffix(".line.sass")
        )
    hints = {
        "sass": _mismatch_hint(cuobjdump, nvrtc_version),
        "line_sass": _mismatch_hint(nvdisasm, nvrtc_version),
    }
    entry: dict = {"cubin": cubin.name}
    for key, suffix in (("sass", ".sass"), ("ptx", ".ptx"), ("line_sass", ".line.sass")):
        entry[key] = cubin.with_suffix(suffix).name if reasons[key] is None else None
    entry["reasons"] = {key: value + hints.get(key, "") for key, value in reasons.items() if value}
    return entry


def _matches(cubin: bytes, pattern) -> bool:
    """Whether any NUL-terminated string of the cubin (symbol names) matches."""
    return pattern is None or any(pattern.search(text) for text in cubin.split(b"\0"))


def extract(
    cache_dir: Path,
    out_dir: Path,
    kernel_regex: str | None = None,
    nvrtc_version: str | None = None,
) -> dict:
    """Write cubins plus SASS/PTX dumps for matching cache entries; return an index."""
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    if not cache_dir.is_dir():
        return {"entries": [], "reason": f"profiling kernel cache {cache_dir} does not exist"}
    tools = (find_tool("cuobjdump"), find_tool("nvdisasm"))
    pattern = re.compile(kernel_regex.encode()) if kernel_regex else None
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(p for p in cache_dir.iterdir() if p.is_file() and p.suffix != ".cu"):
        payload = cubin_payload(path.read_bytes())
        if payload is None or not _matches(payload, pattern):
            continue
        cubin = (out_dir / path.name.split(".")[0]).with_suffix(".cubin")
        cubin.write_bytes(payload)
        entry = _dump(cubin, tools, nvrtc_version)
        source = path.with_name(path.name + ".cu")  # CUPY_CACHE_SAVE_CUDA_SOURCE
        entry["source"] = source.name if source.is_file() else None
        entries.append(entry)
    reason = None if entries else "no cached cubin matched the kernel filter"
    return {"entries": entries, "reason": reason}
