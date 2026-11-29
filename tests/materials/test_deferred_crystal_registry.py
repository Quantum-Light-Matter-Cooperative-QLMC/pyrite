"""Geometry imports must not force default catalog projection."""

import os
import subprocess
import sys


def test_default_registry_is_created_on_access_and_refreshes_in_place():
    env = dict(os.environ)
    env["PYRITE_MC_BACKEND"] = "cpu"
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
from pyrite.materials import catalog, crystal
assert catalog._DEFAULT_CATALOG is None
assert 'CRYSTALS' not in vars(crystal)
assert 'CRYSTALS' in dir(crystal)
# Refresh before projection must not force it.
snapshot = catalog.load_material_catalog()
catalog._refresh_default_catalog(snapshot)
assert 'CRYSTALS' not in vars(crystal)
from pyrite.materials.crystal import CRYSTALS
assert type(CRYSTALS) is dict
assert CRYSTALS is crystal.CRYSTALS
assert CRYSTALS['hopg']['V_cell'] > 0
catalog._refresh_default_catalog(snapshot)
assert CRYSTALS is crystal.CRYSTALS
assert 'hopg' in CRYSTALS
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)


def test_inline_attenuation_composition_needs_no_default_catalog():
    env = dict(os.environ)
    env.pop("PYTHON_LAZY_IMPORTS", None)
    code = """
from pyrite.materials import MediumSpec, catalog
from pyrite.materials.attenuation import _resolve_composition
assert catalog._DEFAULT_CATALOG is None
medium = MediumSpec('foil', (('Al', .06),))
assert _resolve_composition(medium) == medium.composition
assert catalog._DEFAULT_CATALOG is None
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
