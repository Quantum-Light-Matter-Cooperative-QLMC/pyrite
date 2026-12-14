"""Serve configuration-driven paired scoring on the pinned science deployment."""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib import import_module
from math import cos, log, radians, sqrt
from pathlib import Path

import numpy as np

from pyrite._backend import BACKEND
from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.reflection_cutoff import iter_reflection_shells

from .memory import sample_memory

FIELDS = ("E_grid", "E_grid_brem", "spec", "spec_characteristic", "brem_wide")


def open_factory(factory):
    module, name = factory.split(":")
    return getattr(import_module(module), name)


def scoring_policy(base, scoring, policy):
    width = base["reflection_selection"]["shell_width_invang"]
    shells = tuple(
        iter_reflection_shells(
            base["crystal"],
            base["B_ang2"],
            max(row["reflection_cap"] for row in scoring.values()),
            width,
        )
    )
    settings = {}
    for key, row in scoring.items():
        cap, density = row["reflection_cap"], row["line_density"]
        hkl = [hkl for edge, members in shells if edge <= cap for hkl in members]
        grid = np.unique(
            np.concatenate(
                [
                    np.arange(low, high + 0.001, step / density)
                    for low, high, step in row["line_grid"]
                ]
            )
        )
        if (
            canonical_json_digest([list(map(int, item)) for item in hkl])
            != policy["hkl_sha256"][str(cap)]
            or canonical_json_digest(grid.tolist()) != policy["line_grid_sha256"][str(density)]
            or canonical_json_digest(base["E_grid_brem"].tolist())
            != policy["brem_grid_sha256"][str(row["brem_density"])]
        ):
            raise ValueError(f"{key} reflection or grid digest differs from numerical policy")
        settings[key] = dict(hkl_list=hkl, E_grid=grid, E_grid_line=grid)
    return settings


def source(case, settings, offset):
    if "source_factory" in settings:
        return open_factory(settings["source_factory"])(case, settings, offset)
    if settings.get("explicit_entry", False):
        return legacy_entry_source(case, settings, offset)
    if settings["method"] != "iid" or settings.get("conditioned", False):
        raise ValueError("ordinary transport entry supports only unconditioned IID")
    # Reuse the #1938 continuation namespace without generating unused pilot entry points.
    sequence = np.random.SeedSequence(settings["seed"], spawn_key=(0x189801, offset, 0))
    seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    metadata = {"generator": "ordinary-iid", "seed": seed}
    return dict(entry=canonical_json_digest(metadata), continuation=str(seed)), seed, {}, 1.0


def legacy_entry_source(case, settings, offset):
    try:
        from pyrite.montecarlo.transport.entry_design import (
            condition_rectangular_positions,
            make_entry_design,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "pyrite.montecarlo.transport.entry_design":
            raise
        raise ValueError(
            "explicit pilot entry requires the pinned #1938 science deployment"
        ) from exc
    design = make_entry_design(settings["method"], case["Ne"], settings["seed"], offset)
    weight = 1.0
    if settings.get("conditioned", False):
        sigma = case["beam_fwhm_mm"] / (2 * sqrt(2 * log(2)))
        limits = (
            0.5 * case["crystal_width_mm"] * cos(radians(case["tilt_deg"])) / sigma,
            0.5 * case["crystal_height_mm"] / sigma,
        )
        design, weight = condition_rectangular_positions(design, limits)
        seed = design.continuation_seed(0)
    stream = dict(entry=canonical_json_digest(design.provenance()), continuation=str(seed))
    return stream, seed, {"_entry_design": design}, weight


def score(case, policies, arm, offset, directory):
    stream, seed, engine, weight = source(case, arm, offset)
    case = {**case, "seed": seed, **policies["output"]}
    trajectories = runner._transport_case(case, transport_core="cuda", engine_options=engine)
    segments = trajectories["segs"]
    if arm.get("conditioned", False) and segments["n_missed"]:
        raise RuntimeError("conditioned draw missed the target")
    hashes = {}
    for label, policy in policies.items():
        scoring = {**case, **policy}
        transport = {**trajectories, "E_grid": policy["E_grid"], "E_brem": case["E_grid_brem"]}
        spectrum = runner._spectrum_case(scoring, transport)
        values = {key: np.asarray(spectrum[key]) for key in FIELDS}
        for key in FIELDS[2:]:
            values[key] = values[key] * weight
        path = directory / f"{offset}-{label}.npz"
        np.savez(path, **values)
        hashes[label] = file_sha256(path)
    return dict(
        stream=stream,
        draws=case["Ne"],
        sha256=hashes,
        interacting=case["Ne"] - int(segments["n_missed"]),
    )


class Worker:
    def __init__(self, config, policy):
        if BACKEND.name != config["backend"] or BACKEND.name not in {"cuda", "rocm"}:
            raise ValueError("worker backend differs from the sealed CUDA/ROCm configuration")
        if policy["revision"] != os.environ["CODE_SHA"]:
            raise ValueError("worker revision differs from numerical policy")
        if file_sha256(Path("pixi.lock")) != policy["lock_sha256"]:
            raise ValueError("worker lock differs from numerical policy")
        for name, digest in policy["tables"].items():
            if file_sha256(Path(name)) != digest:
                raise ValueError(f"worker table differs from numerical policy: {name}")
        self.config = config
        self.fixture = open_factory(config["fixture"]["factory"])
        self.policies = {
            name: scoring_policy(self.case(name), config["scoring"], policy)
            for name in config["arms"]
        }

    def case(self, name):
        fixture = self.config["fixture"]
        return self.fixture(self.config["arms"][name]["draws"], **fixture.get("options", {}))

    def handle(self, message):
        action = message["action"]
        if action == "memory":
            return sample_memory()
        if action == "streams":
            arm = message["arm"]
            case = self.case(arm)
            return [
                source(case, self.config["arms"][arm], offset)[0] for offset in message["offsets"]
            ]
        if action == "setup":
            self.arm = message["arm"]
            self.active_case = self.case(self.arm)
            self.active_case.pop("reflection_selection")
            return {}
        if action == "score":
            return score(
                self.active_case,
                self.policies[self.arm],
                self.config["arms"][self.arm],
                message["offset"],
                Path(message["directory"]),
            )
        raise ValueError(f"unknown worker action {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    bundle = parser.parse_args().bundle
    reply = sys.stdout
    with redirect_stdout(sys.stderr):
        worker = Worker(
            json.loads((bundle / "config.json").read_text()),
            json.loads((bundle / "policy.json").read_text()),
        )
        print(
            json.dumps(dict(status="ready", device=asdict(BACKEND.device))), file=reply, flush=True
        )
        for line in sys.stdin:
            try:
                response = dict(status="ok", payload=worker.handle(json.loads(line)))
            except MemoryError as exc:
                response = dict(
                    status="interrupted",
                    classification="worker_memory_error",
                    reason=f"{type(exc).__name__}: {exc}",
                )
            except FloatingPointError as exc:
                response = dict(status="numerical_failure", reason=f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                response = dict(status="operational_failure", reason=f"{type(exc).__name__}: {exc}")
            print(json.dumps(response, allow_nan=False), file=reply, flush=True)


if __name__ == "__main__":
    main()
