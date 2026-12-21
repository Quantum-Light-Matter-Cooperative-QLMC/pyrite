"""Independent integrated-yield checks for the Pb measurement at 4° (#1042)."""

import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "checks" / "faddegon_pb"
BANDS_MEV = np.array([0.145, 0.760, 1.780, 4.200, 8.540, 12.580, 15.630])


def test_reference_spheres():
    pilot = runpy.run_path(str(BENCH / "pilot.py"))
    # Central 4° ray, then an offset axial ray. A 6.5 cm offset gives
    # 3.73° at 1 m and 1.10° at 3.4 m. The last ray is below threshold.
    angle = math.radians(4)
    central = [math.sin(angle), 0, math.cos(angle)]
    exits = {
        "position_ang": np.array([[0, 0, 0], [6.5e8, 0, 0], [0, 0, 0]]),
        "direction": np.array([central, [0, 0, 1], central]),
        "energy_eV": np.array([1e6, 2e6, 144e3]),
        "history_id": np.array([0, 0, 1]),
        "weight": np.ones(3),
    }
    counts = pilot["score_rings"](exits, 2)
    np.testing.assert_array_equal(counts.sum(axis=2), [[2, 0], [1, 0], [1, 0]])


def test_cylinder_charged_streams():
    # Arrays 22031 and 23449 reused charged keys despite different beam seeds.
    launch = runpy.run_path(str(BENCH / "pilot.py"))["launch_batch"]
    schedules = (range(128, 9344), range(40000, 48192))
    keys = [launch(8, 104200 + 2 * batch)["key"] for batches in schedules for batch in batches]
    assert np.unique(np.concatenate(keys)).size == 139264


@pytest.mark.parametrize(
    ("job", "digest", "multiplicity", "mean", "se", "pull"),
    [
        (
            23591,
            "bf34624bf564c23f6a61e3a9148ab09fefe4cdb48b69f3905c3675de8db2bd1c",
            [8052, 138, 2],
            2.2660,
            0.1912,
            1.28,
        ),
        (
            24113,
            "9d1c753e992dc88c43d5302b24b213ac40e776157932cf06a322481dc22f5631",
            [64546, 986, 4],
            1.9828,
            0.0627,
            -0.06,
        ),
    ],
    ids=["original", "repeat"],
)
def test_cylinder_integrated_yield(job, digest, multiplicity, mean, se, pull):
    archive = BENCH / f"cylinder-{job}.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    with np.load(archive) as data:
        np.testing.assert_array_equal(data["rings"][0], [100, 3.5, 4.5])
        np.testing.assert_array_equal(data["edges_MeV"][[0, -1]], [0.145, 15.63])
        counts = data["counts"][0].sum(axis=1)
    np.testing.assert_array_equal(np.bincount(counts.astype(int)), multiplicity)
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    samples = counts / omega
    error = samples.std(ddof=1) / math.sqrt(samples.size)
    # LA-13440 Table I, Pb at 4°. Tolerances are half the last reported digit.
    residual = (samples.mean() - 1.99) / math.hypot(error, 0.05 * 1.99)
    assert samples.mean() == pytest.approx(mean, abs=0.00005)
    assert error == pytest.approx(se, abs=0.00005)
    assert residual == pytest.approx(pull, abs=0.005)


@pytest.mark.parametrize(
    ("job", "expected_differences", "expected_errors", "total"),
    [
        (
            23591,
            [-0.022, 0.029, 0.246, 0.113, 0.068, -0.005],
            [0.070, 0.099, 0.112, 0.082, 0.053, 0.016],
            0.429,
        ),
        (
            24113,
            [0.026, 0.112, -0.053, 0.047, 0.016, -0.003],
            [0.028, 0.038, 0.033, 0.028, 0.017, 0.006],
            0.146,
        ),
        (
            24852,
            [-0.010, 0.053, 0.030, 0.053, 0.004, -0.009],
            [0.027, 0.037, 0.035, 0.028, 0.016, 0.005],
            0.122,
        ),
    ],
)
def test_matched_cylinder_bands(job, expected_differences, expected_errors, total):
    archive = BENCH / "geant4-23631.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "f90542de071be1579242e3c61d43ca7f182f2157335821c155ffe610d42312fe"
    )
    with np.load(archive) as geant:
        rings = geant["rings"]
        hits = geant["hits"]
        hits = hits[hits["ring"] == 0]
        n = int(geant["shard_histories"]) * len(geant["shard_seeds"])

    if job == 24852:
        with np.load(REPEAT) as data:
            primary, ring, energy = data["baseline_crossings"][:, :3].T
        edges = BANDS_MEV
        counts = np.histogram2d(
            primary[ring == 0], energy[ring == 0], bins=(np.arange(65537), edges * 1e6)
        )[0]
    else:
        with np.load(BENCH / f"cylinder-{job}.npz") as pilot:
            np.testing.assert_array_equal(rings, pilot["rings"])
            edges = pilot["edges_MeV"]
            counts = pilot["counts"][0]

    indices = np.searchsorted(edges, BANDS_MEV)
    np.testing.assert_array_equal(edges[indices], BANDS_MEV)
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    if job == 24852:
        total_geant = np.bincount(hits["event"], minlength=n) / omega
        bands = counts / omega
        np.testing.assert_allclose(
            bands.mean(axis=0), [0.315, 0.598, 0.567, 0.355, 0.112, 0.012], atol=0.0005
        )
        np.testing.assert_allclose(
            bands.std(axis=0, ddof=1) / math.sqrt(len(bands)),
            [0.025, 0.035, 0.034, 0.027, 0.015, 0.005],
            atol=0.0005,
        )
        total_pilot = bands.sum(axis=1)
        se = math.sqrt(total_geant.var(ddof=1) / n + total_pilot.var(ddof=1) / len(total_pilot))
        assert se == pytest.approx(0.066, abs=0.0005)

    differences = []
    errors = []
    for left, right in zip(indices[:-1], indices[1:], strict=True):
        selected = (hits["energy_eV"] >= edges[left] * 1e6) & (
            hits["energy_eV"] < edges[right] * 1e6
        )
        geant_yield = np.bincount(hits["event"][selected], minlength=n) / omega
        pilot_yield = counts[:, left:right].sum(axis=1) / omega
        differences.append(pilot_yield.mean() - geant_yield.mean())
        errors.append(
            math.sqrt(pilot_yield.var(ddof=1) / len(pilot_yield) + geant_yield.var(ddof=1) / n)
        )

    # Published precision of the archived comparison, independent of the CERN grid.
    np.testing.assert_allclose(differences, expected_differences, atol=0.0005)
    np.testing.assert_allclose(errors, expected_errors, atol=0.0005)
    assert sum(differences) == pytest.approx(total, abs=0.0005)


def test_nominal_repeat_yield_and_acceptance():
    with np.load(REPEAT) as data:
        primary, ring, energy = data["baseline_crossings"][:, :3].T
    assert np.all(energy >= 145000)
    yields = []
    for index, half_width in enumerate([0.5, 0.25, 0.25]):
        counts = np.bincount(primary[ring == index].astype(int), minlength=65536)
        assert counts.sum() == [982, 485, 498][index]
        if index == 0:
            np.testing.assert_array_equal(np.bincount(counts), [64562, 966, 8])
        omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(half_width))
        yields.append(counts / omega)

    nominal, narrow, distant = yields
    # Half the last decimal place in the validation report.
    for samples, mean, error in [
        (nominal, 1.959, 0.063),
        (narrow - nominal, -0.024, 0.062),
        (distant - narrow, 0.052, 0.046),
    ]:
        assert samples.mean() == pytest.approx(mean, abs=0.0005)
        assert samples.std(ddof=1) / math.sqrt(samples.size) == pytest.approx(error, abs=0.0005)
    combined = math.hypot(nominal.std(ddof=1) / math.sqrt(nominal.size), 0.05 * 1.99)
    assert combined == pytest.approx(0.118, abs=0.0005)
    assert (nominal.mean() - 1.99) / combined == pytest.approx(-0.27, abs=0.005)


def test_provisional_reference_reconstructions():
    record = BENCH / "geant-val-348438.json"
    assert hashlib.sha256(record.read_bytes()).hexdigest() == (
        "52e2fbfb3cc430af52b3b09aca0c2ae75399842776a18bdc147d89d32de0bfaf"
    )
    chart = json.loads(record.read_text())["chart"]
    centers = np.array(chart["xValues"])
    density = np.array(chart["yValues"])
    with np.load(BENCH / "cylinder-23591.npz") as data:
        edges = data["edges_MeV"]

    # Exclude the band straddling the endpoint. Neither reconstruction is a
    # source for the original edges or an experimental uncertainty estimate.
    linear = []
    candidate = []
    shifts = []
    ordinate_errors = np.array(chart["ySysErrorsPlus"])
    np.testing.assert_array_equal(ordinate_errors, chart["ySysErrorsMinus"])
    for lo, hi in zip(BANDS_MEV[:-2], BANDS_MEV[1:-1], strict=True):
        grid = np.r_[lo, centers[(centers > lo) & (centers < hi)], hi]
        linear.append(np.trapezoid(np.interp(grid, centers, density), grid))
        i, j = np.searchsorted(edges, [lo, hi])
        widths = np.diff(edges[i : j + 1])
        candidate.append(widths @ density[i:j])
        shifts.append(widths @ ordinate_errors[i:j])
    np.testing.assert_allclose(candidate, [0.3458, 0.5898, 0.5733, 0.3465, 0.1188], atol=0.00005)
    np.testing.assert_allclose(shifts, [0.0123, 0.0139, 0.0154, 0.0115, 0.0044], atol=0.00005)
    np.testing.assert_allclose(linear, [0.3452, 0.5903, 0.5734, 0.3463, 0.1184], atol=0.00005)
    np.testing.assert_allclose(linear, candidate, atol=0.0007)


def test_air_only_escape():
    archive = BENCH / "air-24546-24548.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "15abd0fe40fb51aa977d74a742db66b23cf325aaef4ff62aa83a5b1197923d30"
    )
    with np.load(archive) as data:
        assert data["primaries"] == 32 * 262144
        np.testing.assert_array_equal(data["rings"], [[100, 3.5, 4.5], [100, 0, 10], [100, 0, 180]])
        # PyRITE stores sparse ring, primary, bin, count tuples. Geant4
        # stores one primary, ring, energy (eV) tuple per crossing.
        ring, _, bins, counts = data["pyrite"].T
        event, g4_ring, energy = data["geant4"].T
        edges = data["edges_MeV"]
        np.testing.assert_array_equal(edges[[0, 10, 18]], [0.145, 0.760, 1.780])
        assert np.all((event >= 0) & (event < data["primaries"]))
        assert np.all(energy > 145000)
        np.testing.assert_array_equal(np.bincount(ring, weights=counts), [210, 2359, 2507])
        np.testing.assert_array_equal(np.bincount(g4_ring.astype(int)), [214, 2196, 2382])
        selected = (ring == 0) & (bins >= 10) & (bins < 18)
        assert counts[selected].sum() == 42
        assert np.count_nonzero((g4_ring == 0) & (energy >= 760000) & (energy < 1780000)) == 57


def test_birth_layer_follows_scatter_and_resets_on_feedback():
    from types import SimpleNamespace

    pilot = runpy.run_path(str(BENCH / "pilot.py"))
    daughter = pilot["daughter_stream_key"]
    # The root is produced in air. A charged descendant radiates in lead.
    photons = {
        "parent": np.array([0]),
        "ordinal": np.array([0]),
        "energy_eV": np.array([1e6]),
        "position_ang": np.array([[0, 0, 0.2e8]]),
    }
    trace = pilot["LayerTrace"](lambda rows, seed: SimpleNamespace(photons=photons))
    root = np.uint64(11)
    trace.record([root], np.array([[0, 0, -3.1e8]]))
    scattered = daughter(root, 0)
    recoil = daughter(scattered, 1)
    trace({"key": np.array([recoil])}, 21)
    feedback = daughter(recoil, 0)
    trace.scatter({"key": [root, scattered, feedback]})
    assert trace.birth[daughter(scattered, 0)] == 1
    assert trace.birth[daughter(feedback, 0)] == 5
    with pytest.raises(ValueError, match="ambiguous emission"):
        trace.record([np.uint64(13)], np.array([[0, 0, -1e8]]))


TAGGED = BENCH / "layers-24586-24588-24590.npz"
REPEAT = BENCH / "repeat-24852-24854.npz"


def test_cylinder_sensitivity_archives():
    for name, digest in {
        "cylinder-24250.npz": "57462afc37a014ead68b1b9ca273e0a7ff3ee281520800d5d380d546bcc9b976",
        "cylinder-24252.npz": "8312030d8b9d28906c1c517ef3089aa204183637590e81793c7fc4847bc6a295",
        "geant4-24265.npz": "00e1c7d5b34293a18f45cc0c929257935a45329d3922821d0b13cc0dd3836573",
        TAGGED.name: "09fdc9de2b64140c30626dda7181979b50b7ac0f3b6f2b735dea7c1896380a5e",
        REPEAT.name: "4cfd45806cf2aa1ff0b48a532e76ac706e0542f9e09ca415d7f1af8cef446459",
    }.items():
        assert hashlib.sha256((BENCH / name).read_bytes()).hexdigest() == digest

    with np.load(BENCH / "cylinder-24113.npz") as base:
        counts = base["counts"][0].sum(axis=1, dtype=np.int64)
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    for job, shift, error in [(24250, -0.050, 0.051), (24252, -0.040, 0.085)]:
        with np.load(BENCH / f"cylinder-{job}.npz") as data:
            # Cast before subtracting the unsigned archive counts.
            change = (data["counts"][0].sum(axis=1, dtype=np.int64) - counts) / omega
            assert change.mean() == pytest.approx(shift, abs=0.0005)
            assert change.std(ddof=1) / math.sqrt(change.size) == pytest.approx(error, abs=0.0005)
    with np.load(BENCH / "geant4-24265.npz") as data:
        assert [np.count_nonzero(data[k]["ring"] == 0) for k in ("low", "high", "vacuum")] == [
            7523,
            7634,
            7493,
        ]


@pytest.mark.parametrize(
    ("arm", "job", "g4_file", "field", "births", "g4_lead", "g4_air"),
    [
        ("baseline", 24113, "geant4-23631.npz", "hits", [20, 0, 10, 0, 18, 282], 1900, 3),
        ("vacuum", 24252, "geant4-24265.npz", "vacuum", [20, 0, 4, 0, 12, 235], 1914, 0),
    ],
)
def test_tagged_replay(arm, job, g4_file, field, births, g4_lead, g4_air):
    with np.load(TAGGED) as tagged, np.load(BENCH / f"cylinder-{job}.npz") as data:
        primary, ring, energy, layer, _, _ = tagged[arm + "_crossings"].T
        bins = np.searchsorted(data["edges_MeV"], energy * 1e-6, side="right") - 1
        original = data["counts"]
        replay = np.zeros_like(original)
        np.add.at(replay, (ring.astype(int), primary.astype(int), bins), 1)
        np.testing.assert_array_equal(replay, original)
        band = (ring == 0) & (energy >= 760000) & (energy < 1780000)
        np.testing.assert_array_equal(np.bincount(layer[band].astype(int)), births)
        hits = tagged[arm + "_g4_hits"]

    with np.load(BENCH / g4_file) as ref:
        for key in ("event", "ring", "energy_eV"):
            np.testing.assert_array_equal(hits[key], ref[field][key])
    band = (hits["ring"] == 0) & (hits["energy_eV"] >= 760000) & (hits["energy_eV"] < 1780000)
    assert np.count_nonzero(np.char.startswith(hits["layer"][band], "lead")) == g4_lead
    assert np.count_nonzero(np.char.startswith(hits["layer"][band], "air")) == g4_air


def test_paired_lead_entries():
    # Pair whole launch batches, since secondary entries are correlated.
    with np.load(TAGGED) as data:
        air, vacuum = (data[k + "_entries"] for k in ("baseline", "vacuum"))
    assert (len(air), len(vacuum)) == (65960, 65954)
    for column, shift, error in [(2, 8.3, 8.0), (3, -0.050, 0.020)]:
        means, replicates = [], []
        for rows in (air, vacuum):
            batch = rows[:, 0].astype(int) - 1152
            values = (
                rows[:, column] / 1000 if column == 2 else np.degrees(np.arccos(rows[:, column]))
            )
            means.append(values.mean())
            sums = np.bincount(batch, weights=values, minlength=8192)
            sizes = np.bincount(batch, minlength=8192)
            replicates.append((values.sum() - sums) / (values.size - sizes))
        delta = replicates[1] - replicates[0]
        tolerance = 0.05 if column == 2 else 0.0005
        assert means[1] - means[0] == pytest.approx(shift, abs=tolerance)
        assert delta.std() * math.sqrt(delta.size - 1) == pytest.approx(error, abs=tolerance)


@pytest.mark.parametrize(
    ("archive", "first_batch", "expected", "angle_change"),
    [
        (
            TAGGED,
            1152,
            [
                ("band", [330, 271], -0.118, 0.047),
                ("band_Pb", [282, 235], -0.094, 0.045),
                ("integrated", [994, 974], -0.040, 0.085),
            ],
            -0.050,
        ),
        (
            REPEAT,
            40000,
            [
                ("band", [300, 333], 0.066, 0.048),
                ("band_Pb", [247, 279], 0.064, 0.046),
                ("integrated", [982, 990], 0.016, 0.085),
            ],
            0.008,
        ),
    ],
    ids=["exploratory", "independent"],
)
def test_paired_air_removal_summary(archive, first_batch, expected, angle_change):
    summarize = runpy.run_path(str(BENCH / "paired.py"))["summarize"]
    with np.load(archive) as data:
        assert int(data.get("first_batch", 1152)) == first_batch
        result = summarize(data)
    # Half a unit in the last reported decimal place.
    for name, counts, change, se in expected:
        assert result[name]["counts"] == counts
        assert result[name]["change"] == pytest.approx(change, abs=0.0005)
        assert result[name]["se"] == pytest.approx(se, abs=0.0005)
    assert result["entry_angle_deg"]["change"] == pytest.approx(angle_change, abs=0.0005)
    assert result["entry_angle_deg"]["se"] == pytest.approx(0.020, abs=0.0005)


def test_paired_collection_rejects_reused_schedule(tmp_path):
    collect = runpy.run_path(str(BENCH / "paired.py"))["collect"]
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    with np.load(BENCH / "cylinder-24113.npz") as original:
        settings = json.loads(original["settings"][0]) | {"tag_layers": True}
    np.savez(baseline / "cylinder-0.npz", settings=json.dumps(settings))
    with pytest.raises(ValueError, match="settings"):
        collect(tmp_path, 40000)
