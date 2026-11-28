"""Review Pixi's JSON dependency diffs without parsing or updating lockfiles."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Include ABI-sensitive transitives, not only direct manifest dependencies.
REVIEW_PREFIXES = (
    "python",
    "numpy",
    "scipy",
    "numba",
    "llvmlite",
    "llvm",
    "libllvm",
    "cupy",
    "cuda",
    "cudatoolkit",
    "nvidia-",
    "libcu",
    "rocm",
    "hip",
    "roc",
    "intel-",
    "dpctl",
    "dpnp",
    "dpcpp",
    "mkl",
    "svml",
    "tbb",
    "oneapi",
    "blas",
    "libblas",
    "libcblas",
    "liblapack",
    "openblas",
    "libopenblas",
    "hdf5",
    "libhdf5",
    "h5py",
    "fft",
    "libfft",
    "finufft",
    "cufinufft",
    "pyfftw",
    "libgcc",
    "libstdcxx",
    "libgfortran",
    "libomp",
    "libgomp",
    "libcxx",
    "gcc",
    "gxx",
    "gfortran",
    "clang",
    "vc",
    "ucrt",
    "gemmi",
    "endf-parserpy",
    "abtem",
    "xraylib",
    "pandas",
    "polars",
)


def _run(args: list[str], data: bytes | None = None) -> bytes:
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, cwd=ROOT, check=True).stdout


def _extension(name: str, *args: str, data: bytes) -> bytes:
    return _run(["pixi", "exec", "--channel", "conda-forge", name, *args], data)


def _origin(record: dict | None) -> str:
    if not record:
        return "-"
    if "conda" in record:
        # The final two URL components are the subdir and package archive.
        return f"conda: {record['conda'].rsplit('/', 2)[0]}"
    if "pypi" in record:
        return "PyPI"
    return "unknown"


def review_summary(diff: dict) -> str:
    """Summarize actual changed rows and highlight provenance/ABI changes."""
    if diff.get("version") != 1 or not isinstance(diff.get("environment"), dict):
        msg = "Unsupported Pixi JSON diff schema; review/update the reporting tools."
        raise ValueError(msg)
    lines = ["## Lockfile review", "", "### Affected environments and platforms", ""]
    flagged = set()
    sources = set()
    affected = []
    for env, platforms in sorted(diff["environment"].items()):
        for platform, rows in sorted(platforms.items()):
            if not rows:
                continue
            affected.append(f"- `{env}/{platform}`: {len(rows)} package changes")
            for row in rows:
                name = row["name"]
                if name.lower().startswith(REVIEW_PREFIXES):
                    flagged.add(name)
                before, after = _origin(row.get("before")), _origin(row.get("after"))
                # Some diff producers represent a conda/PyPI switch as separate
                # removal and addition rows; list those in the same environment.
                if before != after:
                    sources.add(f"- `{env}/{platform}` `{name}`: `{before}` → `{after}`")
    lines.extend(affected or ["No package changes reported."])
    lines.extend(["", "### Numerical / ABI review", ""])
    lines.append(
        ", ".join(f"`{name}`" for name in sorted(flagged))
        if flagged
        else "No watched numerical or ABI package changed."
    )
    lines.extend(["", "### Package source changes (including additions/removals)", ""])
    lines.extend(sorted(sources) or ["None reported."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base", default="origin/main", help="Git revision (default: origin/main)")
    source.add_argument("--json-file", type=Path, help="Use JSON from pixi update instead")
    args = parser.parse_args()
    if args.json_file is not None:
        data = args.json_file.read_bytes()
    else:
        # Resolve the revision first, so a user argument cannot become a Git option.
        rev = _run(["git", "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}"])
        old = _run(["git", "show", f"{rev.decode().strip()}:pixi.lock"])
        data = _extension("pixi-diff", "--before", "-", "--after", "pixi.lock", data=old)
    summary = review_summary(json.loads(data))
    rendered = _extension(
        "pixi-diff-to-markdown", "--merge-dependencies=no", "--package-type-column", data=data
    )
    sys.stdout.write(summary + "\n## Package details\n\n" + rendered.decode("utf-8"))


if __name__ == "__main__":
    main()
