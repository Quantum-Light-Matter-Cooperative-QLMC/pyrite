"""Region attribution and held-out replay for the named tungsten filter (#2063)."""

import gzip
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3] / "checks" / "photon_full_track"


@pytest.fixture(scope="module")
def check():
    with pytest.MonkeyPatch.context() as imports:
        for name in (
            "cases",
            "compare",
            "annihilation_escape",
            "pyrite_bench",
            "coupled_shower",
            "electron_shower",
            "filter_feedback",
        ):
            spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            imports.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
        return module


def test_target_only_feedback_cannot_become_a_filter_signal(check):
    # Same history, species, photon energy and detector. A target-born charge
    # can cross into the plate before it emits. Its birth is still in the slab.
    positions = np.array([[0, 0, 3.99], [0, 0, 6.01], [0, 0, 2]]) * 1e7
    tags = check.tag_births(positions, np.array([0, 0, 2]))
    assert tags.tolist() == [1, 2, 3]
    target = check.counts([0], [511_000], [4.0], tags[:1], blocks=2)
    assert target["all"] == target["control"] == [4.0, 0.0]
    assert target["filter_only"] == target["mixed"] == [0.0, 0.0]
    mixed = check.counts([0, 0, 0], [511_000] * 3, [4.0, 1.0, 0.5], tags, blocks=2)
    assert mixed["all"] == [5.5, 0.0]
    assert mixed["control"] == mixed["target_only"] == [4.0, 0.0]
    assert mixed["filter_only"] == [1.0, 0.0]
    assert mixed["mixed"] == [0.5, 0.0]
    with pytest.raises(ValueError, match="outside"):
        check.tag_births(np.array([[0, 0, 5]]) * 1e7, np.array([0]))


def test_matched_tallies_keep_empty_blocks_and_window_edges(check):
    values = check.counts(
        [0, 0, 0, 2, 2, 2],
        [99_999, 100_000, 504_000, 519_999, 520_000, 4_100_000],
        [1] * 6,
        [2, 0, 1, 3, 2, 2],
        blocks=3,
    )
    assert values["all"] == [2, 0, 2]
    assert values["control"] == [2, 0, 0]
    assert values["filter_peak"] == [0, 0, 1]
    with pytest.raises(ValueError, match="tag"):
        check.counts([0], [511_000], [1], [4], blocks=1)


def test_reference_requires_real_tags_full_exposure_and_resolved_settings(check, tmp_path):
    settings = """geant4-11-04-patch-02
PhysicsList::AddPhysicsList: <empenelope>
Checking overlaps for volume TungstenFilter:0 (G4Box) ... OK!
2048 matched W filter: centre 6.5 mm, thickness 1 mm
Lowest e+e- kinetic energy 1 keV
Fluctuations of dE/dx are enabled 0
Fluorescence enabled 1
Auger electron cascade enabled 1
PIXE atomic de-excitation enabled 1
De-excitation module ignores cuts 1
Material : Tungsten
 Range cuts : gamma 10 Ang e- 10 Ang e+ 10 Ang proton 10 Ang
 Energy thresholds : gamma 990 eV e- 990 eV e+ 990 eV
The run was 100 e- of 4 MeV through 4 mm of Tungsten (density: 19.3 g/cm3 )
"""
    events = "".join(f"G4WT0 > DEP {i} 0\n" for i in range(100))
    text = (
        settings
        + events
        + """G4WT0 > BIRTH Absorber e-
G4WT0 > BIRTH TungstenFilter e+
G4WT0 > CROSS Absorber
G4WT0 > GAM 0 511000 8 0 0 1 0 0 annihil 0 1
G4WT0 > GAM 98 511000 8 0 0 1 0 0 annihil 0 2
G4WT0 > GAM 99 511000 -8 0 0 -1 0 0 annihil 0 2
"""
    )
    log = tmp_path / "test.log.gz"
    commands = tmp_path / "test.mac"
    commands.write_text(check.macro(100, 42, True))

    def reduce(data):
        log.write_bytes(gzip.compress(data.encode()))
        return check.geant4_blocks(log, commands, 100, 42)

    record = reduce(text)
    assert record["births"] == [1, 0, 0, 1]
    assert record["crossings"] == [1, 0]
    assert record["counts"]["control"] == [1] + [0] * 99
    assert record["counts"]["filter_only"] == [0] * 98 + [1, 0]
    with pytest.raises(ValueError, match="lineage tags"):
        reduce(text.replace("annihil 0 2", "annihil 0"))
    with pytest.raises(ValueError, match="end-of-event"):
        reduce(text.replace("DEP 45 ", "DEP 44 "))
    with pytest.raises(ValueError, match="reference missing"):
        reduce(text.replace("990 eV", "3 keV"))
    with pytest.raises(ValueError, match="macro"):
        check.geant4_blocks(log, commands, 100, 43)
