"""Foreground sweep dispatch shared by the command and terminal workspace."""

from pyrite.console.output import invoke_legacy
from pyrite.runs._case_failures import DEFAULT_MAX_CASE_FAILURES


def launch_local(
    *,
    catalog_profile,
    material,
    checkpoint_dir,
    workers,
    max_minutes,
    performance_profile=None,
    verbose=0,
    json_output=False,
    **options,
):
    """Admit the selected profile and supply ordinary local defaults to the runner.

    Command-only profiling, cache and execution overrides arrive already resolved.
    Keep the optional trajectory and distributed-execution arguments absent
    unless requested.
    """
    from pyrite.runs import scan

    resolved = scan._resolve_catalog_profile(catalog_profile, performance_profile)
    scan.resolve_profile_materials(resolved, material)
    arguments = {
        "catalog_profile": catalog_profile,
        "material": material,
        "checkpoint_dir": checkpoint_dir,
        "workers": workers,
        "max_minutes": max_minutes,
        "performance_profile": performance_profile,
        "max_case_failures": DEFAULT_MAX_CASE_FAILURES,
        "performance_dir": None,
        "performance_interval": 5.0,
        "progress_file": None,
        "no_progress": False,
        "allow_physics_fallback": False,
        "quick": False,
        "n_families": None,
        "all": False,
        "beam_uvw": None,
        "cache_read": True,
        "cache_write": True,
        "resume_checkpoint": True,
        **options,
    }
    if json_output:
        return invoke_legacy(scan._run_json, **arguments)
    return invoke_legacy(scan.run, verbose=verbose, **arguments)
