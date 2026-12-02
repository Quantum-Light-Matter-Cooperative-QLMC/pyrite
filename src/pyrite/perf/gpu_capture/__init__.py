"""Bounded GPU profiler captures: Nsight Systems/Compute drivers and reports (#1624).

Developer tooling behind ``pyrite-dev performance doctor|capture|report|compare``.
A capture runs one Python workload (a frozen benchmark that brackets its
warmed repetitions with ``cudaProfilerStart/Stop``) under ``nsys`` and/or
``ncu``, keeps the native reports, and writes a normalized ``report.json``
(:mod:`.report`, schema ``pyrite.gpu-capture.v1``).

The vendor is a field of every report and tool record, and hardware metrics
are namespaced by vendor and tool (``nvidia.ncu.<metric>``), so ROCm tools
(#1626) add a backend without changing the schema. Nothing here imports CuPy
at module scope; the CPU-only install imports the package without a GPU.
Profiler wall times are never speedup evidence: replay and tracing perturb
clocks and caches.
"""
