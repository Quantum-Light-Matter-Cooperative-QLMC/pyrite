"""CPU-only stand-ins for Nsight Systems/Compute output (#1624).

``TRACE_SQL`` builds a minimal ``nsys export --type sqlite`` database: two
kernels launched inside an NVTX range, one outside, a memcpy and a sync.
``RAW_CSV`` is an ``ncu --page raw --csv --print-units base`` export with a
units row. :func:`install_fake_tools` writes executable ``nsys``/``ncu``
scripts that run the profiled child for real and emit these fixtures.
"""

import os
import sys
import textwrap
from pathlib import Path

TRACE_SQL = """
CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
INSERT INTO StringIds VALUES (1, 'brems_fused'), (2, 'other_kernel'),
  (3, 'cudaLaunchKernel_v7000'), (4, 'brems.fused_kernel'), (5, 'cudaMemcpy_v3020');
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT,
  correlationId INT, gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
  registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
  localMemoryPerThread INT);
INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
  (1000, 1600, 1, 11, 64, 1, 1, 256, 1, 1, 96, 0, 0, 0),
  (1500, 2000, 1, 12, 64, 1, 1, 256, 1, 1, 96, 0, 0, 0),
  (5000, 5100, 2, 13, 1, 1, 1, 32, 1, 1, 16, 0, 0, 0);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT,
  correlationId INT, globalTid INT);
INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
  (900, 950, 3, 11, 7), (1400, 1450, 3, 12, 7), (4900, 4950, 3, 13, 7),
  (2100, 2300, 5, 14, 7);
CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT, globalTid INT,
  eventType INT);
INSERT INTO NVTX_EVENTS VALUES (800, 2050, NULL, 4, 7, 59);
CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, copyKind INT, bytes INT,
  correlationId INT);
INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2150, 2250, 2, 4096, 14);
CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INT, end INT, syncType INT);
INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (2000, 2100, 3);
"""

RAW_CSV = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream",'
    '"Block Size","Grid Size","Device","CC","gpu__time_duration.sum",'
    '"sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",'
    '"smsp__sass_thread_inst_executed_op_dfma_pred_on.sum","launch__registers_per_thread",'
    '"sm__throughput.avg.pct_of_peak_sustained_elapsed"\n'
    '"","","","","","","","","","","","nsecond","%","inst","register/thread","%"\n'
    '"0","42","python","qlmc","brems_fused","1","7","(256, 1, 1)","(64, 1, 1)","0","12.0",'
    '"5,120","81.5","1,048,576","96","70.1"\n'
    '"1","42","python","qlmc","brems_fused","1","7","(256, 1, 1)","(64, 1, 1)","0","12.0",'
    '"5,000","80.5","1,048,576","96",""\n'
)

QUERY_METRICS = """\
Device NVIDIA GeForce RTX 5080 (GB203)
----------------------------------------------------------------
Metric Name                                               Metric Description
gpu__time_duration                                        total duration
sm__pipe_fp64_cycles_active                               fp64 pipe active
smsp__sass_thread_inst_executed_op_dfma_pred_on           dfma thread instructions
launch__registers_per_thread                              registers
sm__throughput                                            SM throughput
"""

_FAKE_NSYS = """\
import os, sqlite3, subprocess, sys
args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("NVIDIA Nsight Systems version 2025.3.1.90-253135822126v0")
    raise SystemExit(0)
if args[0] == "profile":
    out = next(a.split("=", 1)[1] for a in args if a.startswith("--output="))
    child = args[next(i for i, a in enumerate(args) if i > 0 and not a.startswith("--")):]
    rc = subprocess.call(child)
    if not os.environ.get("FAKE_NSYS_NO_REPORT"):
        open(out + ".nsys-rep", "wb").write(b"fake")
    raise SystemExit(rc)
if args[0] == "export":
    out = args[args.index("--output") + 1]
    db = sqlite3.connect(out)
    db.executescript(os.environ.get("FAKE_TRACE_SQL") or TRACE_SQL)
    db.commit()
    raise SystemExit(0)
raise SystemExit(2)
"""

_FAKE_NCU = """\
import os, subprocess, sys
args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("NVIDIA (R) Nsight Compute Command Line Profiler Version 2025.2.1.0")
    raise SystemExit(0)
if args[:1] == ["--query-metrics"]:
    print(QUERY_METRICS)
    raise SystemExit(0)
if args[:1] == ["--import"]:
    sys.stdout.write(RAW_CSV)
    raise SystemExit(0)
if os.environ.get("FAKE_NCU_PERM"):
    print("==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access "
          "NVIDIA GPU Performance Counters on the target device 0.")
    raise SystemExit(1)
with_value = {"--target-processes", "--launch-skip", "--launch-count", "--export",
              "--profile-from-start", "--kernel-name", "--nvtx-include", "--section",
              "--metrics", "--csv"}
i = 0
out = None
while i < len(args) and args[i].startswith("--"):
    if args[i] == "--export":
        out = args[i + 1]
    i += 2 if args[i] in with_value else 1
rc = subprocess.call(args[i:])
open(out + ".ncu-rep", "wb").write(b"fake")
raise SystemExit(rc)
"""


def install_fake_tools(directory: Path, monkeypatch) -> Path:
    """Put fake ``nsys`` and ``ncu`` first on PATH; return the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    header = (
        f"#!{sys.executable}\n"
        f"TRACE_SQL = {TRACE_SQL!r}\nRAW_CSV = {RAW_CSV!r}\nQUERY_METRICS = {QUERY_METRICS!r}\n"
    )
    for name, body in (("nsys", _FAKE_NSYS), ("ncu", _FAKE_NCU)):
        path = directory / name
        path.write_text(header + textwrap.dedent(body), encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ.get('PATH', '')}")
    return directory


WORKLOAD = """\
import json, os
path = os.environ.get("PYRITE_GPU_CAPTURE_RECORD")
if path:
    with open(path, "w") as handle:
        json.dump({"dispatch": {"fused": 3, "fallback": 0},
                   "qualification": {"bitwise_equal": True}}, handle)
"""
