"""Named machine-specific remote targets; never part of scientific identity."""

from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, replace

from ..console import config as store
from ..console.output import emit_diagnostic
from . import config
from .config import RemoteTarget

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")
_FIELDS = (
    "host",
    "remote_dir",
    "pixi",
    "gpu_vendor",
    "partition",
    "nodelist",
    "gres",
    "account",
    "qos",
    "constraint",
    "max_time",
    "mail_type",
    "mail_user",
    "sbatch_extra",
    "host_exec",
    "nice",
    "transfer_host",
    "environment",
    "env_transfer",
    "gpu_setup",
    "description",
)


def validate_name(name: str) -> str:
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise ValueError(
            "target name must start with a letter and contain up to 64 letters, digits, _, . or -"
        )
    return name


def _remote_table(document):
    remote = document.get("remote", {})
    if not isinstance(remote, dict):
        raise store.ConfigError("[remote] must be a table")
    return remote


def _target_table():
    table = _remote_table(store._read_store()).get("targets", {})
    if not isinstance(table, dict):
        raise store.ConfigError("remote.targets must be a table")
    return table


_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        emit_diagnostic(f"warning: {message}")


def _drop_legacy(values, where: str | None):
    """Drop uv-era keys (``uv``, ``extras``) from stored target values (#1462).

    ``where`` names a user-configured target to warn about; ``None`` drops
    silently (local job provenance records written before the migration).
    """
    if not isinstance(values, dict):
        return values
    legacy = [key for key in config.LEGACY_TARGET_FIELDS if key in values]
    if legacy and where is not None:
        replaced = ", ".join(f"{key} -> {config.LEGACY_TARGET_FIELDS[key]}" for key in legacy)
        _warn_once(
            f"target:{where}",
            f"remote target {where!r} has uv-era fields ignored since the pixi migration "
            f"({replaced}); set the replacements with: pyrite remote target edit {where} "
            "--pixi PATH --environment ENV",
        )
    return {key: value for key, value in values.items() if key not in legacy}


def stored_target(record: dict) -> RemoteTarget:
    """Rebuild a target from a local job provenance record, ignoring uv-era fields."""
    return RemoteTarget(**_drop_legacy(record, None))


def _load_target(name, values):
    validate_name(name)
    values = _drop_legacy(values, name)
    if not isinstance(values, dict) or set(values) - set(_FIELDS):
        raise store.ConfigError(f"invalid remote.targets.{name}: unknown fields or non-table")
    try:
        return RemoteTarget(**(_fallback_values(values) | values), name=name)
    except (TypeError, ValueError) as exc:
        raise store.ConfigError(f"invalid remote.targets.{name}: {exc}") from exc


def named_targets() -> dict[str, RemoteTarget]:
    return {name: _load_target(name, values) for name, values in _target_table().items()}


def selected_name() -> str | None:
    value = os.environ.get("PYRITE_REMOTE_TARGET")
    if value is None:
        value = _remote_table(store._read_store()).get("default_target")
    if value is not None:
        validate_name(value)
    return value


#: Per-call environment overrides that outrank a named target's stored value, so a
#: single job can pick another partition or node without editing the target (#1637).
#: ``PYRITE_REMOTE_NODELIST=any`` drops the target's node restriction. Empty is unset.
_ENV_OVERRIDES = (("partition", "PYRITE_REMOTE_PARTITION"), ("nodelist", "PYRITE_REMOTE_NODELIST"))


def is_named_target(name: str) -> bool:
    """Whether ``name`` is a stored target, so ``-R=NAME`` can mean the target, not a host."""
    try:
        return _NAME.fullmatch(name) is not None and name in _target_table()
    except store.ConfigError:
        return False


def _apply_env_overrides(target: RemoteTarget) -> RemoteTarget:
    values = {
        field: os.environ[variable]
        for field, variable in _ENV_OVERRIDES
        if os.environ.get(variable)
    }
    if not values:
        return target
    try:
        return replace(target, **values)
    except ValueError as exc:
        raise ValueError(f"invalid environment override for target {target.name!r}: {exc}") from exc


def resolve_target(target: str | RemoteTarget | None = None) -> RemoteTarget:
    """Resolve explicit value/name > selected name > environment > flat keys > defaults.

    Stored named fields override per-field environment variables, except
    ``PYRITE_REMOTE_PARTITION`` and ``PYRITE_REMOTE_NODELIST``, which override the
    named target's ``partition``/``nodelist`` when set and non-empty. Omitted fields
    fall back to environment, flat keys, then defaults. Unknown names raise ``ValueError``.
    """
    if isinstance(target, RemoteTarget):
        return target
    if target is not None and not isinstance(target, str):
        raise TypeError("target must be a name, RemoteTarget or None")
    name = target if target is not None else selected_name()
    if name is not None:
        validate_name(name)
        try:
            return _apply_env_overrides(_load_target(name, _target_table()[name]))
        except KeyError as exc:
            raise ValueError(
                f"unknown remote target {name!r}; use pyrite remote target list"
            ) from exc
    try:
        host = config._legacy_remote_host()
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc
    return RemoteTarget(host=host, **_fallback_values())


def _is_cpu_only(vendor) -> bool:
    """Whether VENDOR spells ``none``; a non-string is left for ``RemoteTarget`` to reject."""
    return isinstance(vendor, str) and vendor.strip().lower() == config.NO_GPU


def _fallback_values(exclude=()):
    """Flat ``remote.*`` values for fields not in EXCLUDE (a mapping of explicit fields)."""
    if "PYRITE_REMOTE_UV" in os.environ:
        _warn_once(
            "env:PYRITE_REMOTE_UV",
            "PYRITE_REMOTE_UV is ignored since the pixi migration; set PYRITE_REMOTE_PIXI",
        )
    values = {
        "remote_dir": os.environ.get("PYRITE_REMOTE_DIR", config.REMOTE_DIR),
        "pixi": os.environ.get("PYRITE_REMOTE_PIXI", config.REMOTE_PIXI),
        **{
            field: store.resolve(f"remote.{field}", getattr(config, override)).value
            for field, override in (
                ("gpu_vendor", "REMOTE_GPU_VENDOR"),
                ("partition", "SLURM_PARTITION"),
                ("nodelist", "SLURM_NODELIST"),
                ("gres", "SLURM_GRES"),
                ("account", "SLURM_ACCOUNT"),
                ("constraint", "SLURM_CONSTRAINT"),
                ("max_time", "SLURM_MAX_TIME"),
                ("mail_type", "SLURM_MAIL_TYPE"),
                ("mail_user", "SLURM_MAIL_USER"),
                ("qos", "SLURM_QOS"),
                ("sbatch_extra", "SLURM_SBATCH_EXTRA"),
                ("host_exec", "HOST_EXEC"),
                ("nice", "SLURM_NICE"),
            )
            if field not in exclude
        },
    }
    # A CPU-only target does not inherit the built-in ``gpu:1`` request. A named target
    # (EXCLUDE is its stored mapping) also ignores a flat config-store gres, which
    # describes the GPU default; an environment or command-line gres stays explicit.
    named = isinstance(exclude, dict)
    vendor = (exclude.get("gpu_vendor") if named else None) or values.get("gpu_vendor", "")
    ignored = ("built-in default", "config store") if named else ("built-in default",)
    if (
        _is_cpu_only(vendor)
        and "gres" not in exclude
        and store.resolve("remote.gres", config.SLURM_GRES).source in ignored
    ):
        del values["gres"]
    return values


def save_target(name: str, values: dict, *, edit: bool = False) -> RemoteTarget:
    validate_name(name)
    targets = named_targets()
    if edit != (name in targets):
        hint = (
            f"add it with: pyrite remote target add {name} --host HOST"
            if edit
            else f"change it with: pyrite remote target edit {name} --FIELD VALUE"
        )
        raise ValueError(
            f"target {name!r} {'does not exist' if edit else 'already exists'}; {hint}"
        )
    # A CPU-only target never inherits the flat ``gpu:1`` default; an explicit gres is checked.
    cpu_only = _is_cpu_only(values.get("gpu_vendor", ""))
    if edit:
        unset = cpu_only and "gres" not in _target_table().get(name, {})
        target = replace(targets[name], **({"gres": ""} if unset else {}) | values)
    else:
        target = RemoteTarget(**(_fallback_values(values) | values), name=name)
    document = store._load_document()
    table = document.setdefault("remote", {}).setdefault("targets", {})
    # An edit also retires uv-era keys from the stored table.
    table[name] = (_drop_legacy(dict(table[name]), None) | values) if edit else values
    store._write_document(document)
    return target


def default_target(name: str) -> None:
    resolve_target(name)
    document = store._load_document()
    document.setdefault("remote", {})["default_target"] = name
    store._write_document(document)


def remove_target(name: str) -> None:
    resolve_target(name)
    document = store._load_document()
    remote = document["remote"]
    del remote["targets"][name]
    if remote.get("default_target") == name:
        del remote["default_target"]
    store._write_document(document)


def remember_job(jobid: str) -> None:
    """Persist target provenance locally, so job commands need no host search."""
    target = config._selected_target()
    if target is None:
        return
    document = store._load_document()
    records = document.setdefault("remote_jobs", {}).setdefault(jobid, {})
    # Different explicit destinations can use the same profile-based job ID.
    key = hashlib.sha256(f"{target.host}\0{target.remote_dir}".encode()).hexdigest()[:16]
    records[key] = {k: v for k, v in asdict(target).items() if v is not None}
    store._write_document(document)


def job_target(jobid: str) -> RemoteTarget | None:
    table = store._read_store().get("remote_jobs", {})
    if not isinstance(table, dict):
        raise store.ConfigError("remote_jobs must be a table")
    records = table.get(jobid, {})
    if not isinstance(records, dict):
        raise store.ConfigError(f"remote_jobs.{jobid} must be a table")
    if len(records) > 1:
        raise ValueError(f"job {jobid!r} exists on multiple targets; specify --target")
    return stored_target(next(iter(records.values()))) if records else None


def profile_job_target(profile: str) -> RemoteTarget | None:
    """Return the one target that ran jobs named for ``profile``, from local records.

    Profile submissions name their job ``PROFILE`` or ``PROFILE-N``. ``None``
    means no such job was recorded locally; records on several targets raise.
    """
    table = store._read_store().get("remote_jobs", {})
    if not isinstance(table, dict):
        raise store.ConfigError("remote_jobs must be a table")
    pattern = re.compile(rf"{re.escape(profile)}(?:-\d+)?\Z")
    found: dict[tuple[str, str], RemoteTarget] = {}
    for jobid, records in table.items():
        if pattern.match(jobid) and isinstance(records, dict):
            for record in records.values():
                target = stored_target(record)
                found[(target.host, target.remote_dir)] = target
    if len(found) > 1:
        names = ", ".join(sorted(t.name or t.host for t in found.values()))
        raise ValueError(
            f"profile {profile!r} has jobs on several targets ({names}); specify --target"
        )
    return next(iter(found.values()), None)


@contextmanager
def selected_for_profile(profile: str):
    """Bind the target that ran ``profile``'s jobs unless one is already chosen.

    An explicit ``--target`` or ``PYRITE_REMOTE_TARGET`` wins; otherwise local
    job records beat the default target, as they do for a job ID.
    """
    if config._TARGET.get() is not None or os.environ.get("PYRITE_REMOTE_TARGET") is not None:
        yield
        return
    target = profile_job_target(profile)
    if target is None:
        yield
    else:
        with config.use_target(target):
            yield


@contextmanager
def selected(target=None, *, jobid=None):
    if target is None and jobid is not None and os.environ.get("PYRITE_REMOTE_TARGET") is None:
        target = job_target(jobid)
    if target is None:
        yield
    else:
        with config.use_target(target):
            yield
