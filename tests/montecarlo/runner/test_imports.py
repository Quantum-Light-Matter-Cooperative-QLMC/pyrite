# tests/montecarlo/runner/test_imports.py

import os
import subprocess
import sys
import textwrap
import warnings

import pytest


def test_public_scene_construction_does_not_initialize_execution() -> None:
    script = textwrap.dedent(
        """
        import sys
        import pyrite as pr
        import pyrite.beams
        import pyrite.geometry
        scene = pr.Scene(
            pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
            pr.geometry.Slab("hopg", footprint=pr.geometry.Footprint(1.0, 1.0)),
            pr.Detector(),
        )
        assert scene.beam.energy_keV == 30.0
        assert {
            "numba", "pyrite._backend", "pyrite.campaign.lowering",
            "pyrite.montecarlo.runner", "pyrite.montecarlo.transport",
            "pyrite.instrument.acquisition", "pyrite.montecarlo._openpmd_hdf5",
            "beamphysics", "matplotlib",
        }.isdisjoint(sys.modules)
        import pyrite.montecarlo as mc
        assert "run_case" in dir(mc)
        assert mc.Case.__module__ == "pyrite.montecarlo.case"
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "module",
    [
        "pyrite.montecarlo.transport._jit_device",
        "pyrite.montecarlo.transport._jit_kernel",
        "pyrite.montecarlo.transport._jit_kernel_variants",
        "pyrite.montecarlo.transport._jit_launch",
        "pyrite.montecarlo.transport._jit_lut_kernel",
        "pyrite.montecarlo.transport._jit_mixed_device",
        "pyrite.montecarlo.transport._jit_shell_device",
        "pyrite.montecarlo.spectrum.brem_jit_kernel",
        "pyrite.montecarlo.spectrum.cxr_jit_kernel",
        "pyrite.montecarlo.spectrum.coherent_jit_kernel",
        "pyrite.montecarlo.spectrum.coherent_stream_jit_kernel",
        "pyrite.montecarlo.spectrum.coherent_grouped_jit_kernel",
    ],
)
def test_rawkernel_import_does_not_emit_experimental_warning(module: str) -> None:
    """CuPy's known experimental notice must not pollute normal PyRITE runs."""
    pytest.importorskip("cupy")
    sys.modules.pop(module, None)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r"cupyx\.jit\.rawkernel is experimental.*",
            category=FutureWarning,
        )
        __import__(module)


def test_cpu_import_path_does_not_require_cupy() -> None:
    """The normal CPU import path must work when CuPy is unavailable."""

    script = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        import numpy as np


        class RejectCupyImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname == "cupy"
                    or fullname.startswith("cupy.")
                    or fullname == "cupyx"
                    or fullname.startswith("cupyx.")
                ):
                    raise ModuleNotFoundError(
                        "No module named 'cupy'",
                        name="cupy",
                    )

                return None


        sys.meta_path.insert(0, RejectCupyImports())

        # Reproduce the import chain that originally failed:
        #
        # config
        # -> montecarlo
        # -> spectrum.cxr_jit_kernel
        #
        # The import should now finish using the CPU backend.
        importlib.import_module("pyrite.campaign.config")

        from pyrite import _backend
        from pyrite.montecarlo import runner
        from pyrite.montecarlo import spectrum
        from pyrite.montecarlo import transport

        assert _backend._GPU is False
        assert spectrum.xp is np
        assert runner._RESOURCE_POLICY.gpu is False

        # Workers reconstruct the adapter selection from serialized case data.
        # Selection/preflight must not load tables or initialize device code.
        import pickle
        from pyrite.montecarlo.runner.emission_adapters import select_emission

        for payload in (
            {},
            {"bremsstrahlung_model": "bremslib"},
            {"bremsstrahlung_model": "bremslib", "radiative_model": "bremslib-soft-hard"},
        ):
            selected = select_emission(pickle.loads(pickle.dumps(payload)))
            selected.preflight(payload, streaming=True, adaptive_observables=("cxr", "brem"))
            assert selected.continuum.descriptor.model == payload.get("bremsstrahlung_model", "eedl")

        # CUDA-only implementation modules must remain unloaded on CPU.
        cuda_modules = {
            "pyrite.montecarlo.transport._jit_device",
            "pyrite.montecarlo.transport._jit_kernel",
            "pyrite.montecarlo.transport._jit_kernel_variants",
            "pyrite.montecarlo.transport._jit_launch",
            "pyrite.montecarlo.transport._jit_lut_kernel",
            "pyrite.montecarlo.transport._jit_mixed_device",
            "pyrite.montecarlo.transport._jit_shell_device",
            "pyrite.montecarlo.spectrum.cxr_jit_kernel",
            "pyrite.montecarlo.spectrum.coherent_jit_kernel",
            "pyrite.montecarlo.spectrum.brem_jit_kernel",
        }

        assert cuda_modules.isdisjoint(sys.modules)
        """
    )

    env = os.environ.copy()
    env["PYRITE_MC_BACKEND"] = "cpu"
    env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"CPU import path unexpectedly required CuPy:\n{result.stderr}"


def test_sincsq_lineshape_runs_on_cpu() -> None:
    # Import in-process picks up whatever backend this process already
    # resolved (cuda, on a GPU-equipped host); force CPU explicitly via env
    # so this exercises the NumPy path regardless of host hardware.
    script = textwrap.dedent(
        """
        import numpy as np

        from pyrite.montecarlo import spectrum

        assert spectrum.xp is np

        result = spectrum._sincsq_lineshape(
            np.array([1.0]),
            np.array([0.0, 1.0, 2.0]),
            np.array([1.0]),
        )

        assert isinstance(result, np.ndarray)
        assert np.all(np.isfinite(result))
        assert result[1] == 1.0
        """
    )

    env = os.environ.copy()
    env["PYRITE_MC_BACKEND"] = "cpu"

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"CPU sincsq path failed:\n{result.stderr}"


# tests/montecarlo/test_init_imports.py


def test_config_import_does_not_require_cupy() -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys


        class RejectCupyImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname == "cupy"
                    or fullname.startswith("cupy.")
                    or fullname == "cupyx"
                    or fullname.startswith("cupyx.")
                ):
                    raise ModuleNotFoundError(
                        "No module named 'cupy'",
                        name="cupy",
                    )

                return None


        sys.meta_path.insert(0, RejectCupyImports())

        # This is the import chain that originally prevented CLI startup
        # and pytest discovery.
        import pyrite.campaign.config

        from pyrite._backend import BACKEND

        assert BACKEND.name not in {"cuda", "rocm"}

        assert not any(
            name == "cupy"
            or name.startswith("cupy.")
            or name == "cupyx"
            or name.startswith("cupyx.")
            for name in sys.modules
        )
        """
    )

    env = os.environ.copy()
    env["PYRITE_MC_BACKEND"] = "cpu"
    env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)

    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
