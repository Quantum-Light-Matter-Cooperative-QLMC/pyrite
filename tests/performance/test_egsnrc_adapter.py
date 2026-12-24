"""Bounded EGSnrc adapter checks without a native installation."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrite.perf._spectral_primary import finish_shard, population_statistics, reduce_block
from pyrite.perf.comparison import spectral_comparison_record

ADAPTER = Path(__file__).resolve().parents[2] / "checks/equal_precision/egsnrc_adapter.py"


@pytest.fixture(scope="module")
def adapter():
    return runpy.run_path(str(ADAPTER))


@pytest.mark.parametrize("material", ["silicon", "tungsten"])
def test_native_input_keeps_tracking_cut_and_production_cut_separate(adapter, material):
    request = adapter["resolve"](material, "A")
    script = adapter["engine_input"](request, {"count": 8}, (42, 150), 0.05)
    keys = dict(
        (part.strip() for part in line.split("=", 1)) for line in script.splitlines() if "=" in line
    )
    assert float(keys["Global ECUT"]) - adapter["REST_MEV"] == pytest.approx(0.01)
    assert float(keys["ae"]) == float(keys["Global ECUT"])
    assert float(keys["ap"]) == 0.001
    assert float(keys["Global PCUT"]) > float(keys["energy"]) == 0.100
    assert float(keys["rho"]) == request["scene"]["density_g_cm3"]
    z_min, z_max = map(float, keys["z-planes"].split())
    assert z_min == 0
    assert z_max * 10_000 == pytest.approx(request["scene"]["thickness_um"])
    assert keys["initial seeds"] == "42 150"
    assert keys["stopping powers"] == "unrestricted collision and restricted radiative"


TERMINALS = """PYRITE terminal 1 transmitted 0.040
PYRITE terminal 2 stopped 0
PYRITE terminal 3 side_exited 0.017
PYRITE terminal 4 backscattered 0.024
"""


def test_transport_terminal_scores_and_zero_spectra(adapter):
    request = adapter["resolve"]("silicon", "A")
    exact, fine = adapter["event_scores"](TERMINALS, request, 4)
    np.testing.assert_array_equal(sum(exact[name] for name in adapter["TERMINALS"]), np.ones(4))
    np.testing.assert_array_equal(exact["transmitted_energy_keV"], [40, 0, 0, 0])
    np.testing.assert_array_equal(fine["source_count"], np.zeros((4, 256)))
    with pytest.raises(ValueError, match="invalid terminal row"):
        adapter["event_scores"](TERMINALS.replace("terminal 3", "terminal 2"), request, 4)
    with pytest.raises(ValueError, match="exactly one terminal"):
        adapter["event_scores"](TERMINALS, request, 5)


def test_creation_record_preserves_zero_score_primaries_and_global_shard_ranges(adapter):
    request = adapter["resolve"]("tungsten", "B")
    log = (
        TERMINALS
        + """PYRITE photon 1 0.0005
PYRITE photon 2 0.001
PYRITE photon 4 0.100
"""
    )
    exact, fine = adapter["event_scores"](log, request, 4)
    np.testing.assert_array_equal(fine["source_count"].sum(axis=1), [0, 1, 0, 1])
    assert fine["source_count"][3, -1] == 1
    population = adapter["make_population"](request, {}, 0.05, 4, 2, "test/creation")
    assert population["edges_keV"] == request["fine_edges_keV"]
    assert population["scene"] != request["request_sha256"]
    shards = []
    for row in population["shards"]:
        block = reduce_block(population, row["id"], row["start"], exact=exact, fine=fine)
        shards.append(finish_shard(population, row["id"], [block]))
    record = spectral_comparison_record(population, shards=shards)
    stats = population_statistics(record)
    assert stats["n"] == 8
    assert stats["mean"][:2] == pytest.approx([0.5, 25.25])
    assert stats["variance_mean"][0] == pytest.approx(1 / 28)
    assert len(record["batches"]) == 2
    a = adapter["seed_pair"]("test/creation", "b0")
    assert a == adapter["seed_pair"]("test/creation", "b0")
    assert a != adapter["seed_pair"]("test/creation", "b1")


@pytest.mark.parametrize(("model", "flag"), [("BH", 0), ("NIST", 1)])
def test_brems_model_input_native_audit_and_population_identity(adapter, model, flag):
    request = adapter["resolve"]("tungsten", "B")
    seed = (42, 150)
    script = adapter["engine_input"](request, {"count": 8}, seed, 0.05, model)
    assert f"Brems cross sections = {model}" in script
    ecut = adapter["total_mev"](10)
    log = f"""PYRITE audit {adapter["REST_MEV"]} {ecut} 0.001 {
        request["scene"]["density_g_cm3"]
    } 0.1 1 {flag} 1 0
PYRITE transport {ecut} 0.11 0.05 1000000 1 0
initial seeds = 42 150
iunrst: 3
iaprim: 0
Brems cross sections    {model}
Brems angular sampling    KM
Atomic relaxations    Off
Number of electron CH steps: 0
estar::egsEstar: Formula is W with fraction 183.85
"""
    assert adapter["audit"](log, request, seed, 0.05, model)["brems_cross_sections"] == model
    other_model = "NIST" if model == "BH" else "BH"
    with pytest.raises(ValueError, match="differs from pinned controls"):
        adapter["audit"](log, request, seed, 0.05, other_model)
    make_population = adapter["make_population"]
    bh = make_population(request, {}, 0.05, 8, 1, "test/brems")
    nist = make_population(request, {"brems_cross_sections": "NIST"}, 0.05, 8, 1, "test/brems")
    assert bh["scene"] != nist["scene"]


@pytest.fixture
def campaign(adapter, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "egsnrc_adapter", SimpleNamespace(**adapter))
    return runpy.run_path(str(ADAPTER.with_name("egsnrc_campaign.py")))


def test_campaign_reserves_native_pairs_before_any_smoke(campaign, monkeypatch):
    freeze = campaign["freeze"]
    identity = {"brems_cross_sections": "NIST"}
    plan = freeze("local/1661", identity, [])
    assert plan == freeze("local/1661", identity, [])
    assert plan["comparison_released"] is False
    smoke = plan["smoke"]
    assert [row["name"] for row in smoke] == ["tungsten-100-A", "tungsten-100-B"]
    assert all(row["population"]["shards"][0]["count"] == 200 for row in smoke)
    proposal = plan["comparison_proposal"]
    assert len({(row["name"], row["estepe"]) for row in proposal}) == 8
    counts = [s["count"] for row in proposal for s in row["population"]["shards"]]
    assert counts == [10_000] * 24
    pairs = {tuple(pair) for row in smoke + proposal for pair in row["seeds"]}
    assert len(pairs) == 26
    assert (
        smoke[1]["population"]["edges_keV"]
        == campaign["egs"].resolve("tungsten", "B")["fine_edges_keV"]
    )
    prior = smoke[0]["population"]
    with pytest.raises(ValueError, match="reused primary substream"):
        freeze("local/1661", identity, [prior])
    original = campaign["egs"].seed_pair

    def reuse(namespace, stream):
        return (
            smoke[0]["seeds"][0]
            if namespace == "other/smoke/tungsten-100-B/nist/0.05"
            else original(namespace, stream)
        )

    monkeypatch.setattr(campaign["egs"], "seed_pair", reuse)
    with pytest.raises(ValueError, match="RANMAR pair"):
        freeze("other", identity, [prior])


def test_smoke_rechecks_native_records_and_resumes_only_missing_cells(
    campaign, tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace

    egs = campaign["egs"]
    identity = {"brems_cross_sections": "NIST"}
    plan = campaign["freeze"]("local/test", identity, [])
    args = SimpleNamespace(
        root=tmp_path, binary=tmp_path / "scorer", source=tmp_path, config=tmp_path / "linux.conf"
    )
    execute = campaign["execute"]
    monkeypatch.setitem(execute.__globals__, "runtime", lambda _: {})
    with pytest.raises(ValueError, match="runtime differs"):
        execute(args, plan)
    monkeypatch.setitem(execute.__globals__, "runtime", lambda _: identity)
    calls = []

    def native(command, **kwargs):
        request = (kwargs["cwd"] / "request.egsinp").read_text()
        i = int("pyrite score creation = 1" in request)
        calls.append(i)
        if i == 1 and len(calls) == 2:
            raise RuntimeError("interrupted")
        seed = plan["smoke"][i]["seeds"][0]
        assert f"initial seeds = {seed[0]} {seed[1]}" in request
        ecut = egs.total_mev(10)
        rho = egs.resolve("tungsten", "A")["scene"]["density_g_cm3"]
        log = f"""PYRITE audit {egs.REST_MEV} {ecut} 0.001 {rho} 0.1 1 1 1 0
PYRITE transport {ecut} 0.11 0.05 1000000 1 0
initial seeds = {seed[0]} {seed[1]}
iunrst: 3
iaprim: 0
Brems cross sections    NIST
Brems angular sampling    KM
Atomic relaxations    Off
Number of electron CH steps: 0
estar::egsEstar: Formula is W with fraction 183.85
"""
        kwargs["stdout"].write(
            log + "".join(f"PYRITE terminal {k} stopped 0\n" for k in range(1, 201))
        )

    monkeypatch.setitem(
        egs.run_shard.__globals__, "subprocess", SimpleNamespace(run=native, STDOUT=-2)
    )
    monkeypatch.setitem(campaign["collect"].__globals__, "allocation_bytes", lambda: 4096 * 1024**2)
    system = SimpleNamespace(sched_getaffinity=lambda _: {0, 1}, environ={})
    monkeypatch.setitem(execute.__globals__, "os", system)
    monkeypatch.setitem(egs.run_shard.__globals__, "os", system)
    monkeypatch.setitem(execute.__globals__, "cpu_identity", lambda cpu: {"core": cpu})
    with pytest.raises(ValueError, match="one bound worker"):
        execute(args, plan)
    system.sched_getaffinity = lambda _: {0}
    with pytest.raises(RuntimeError, match="interrupted"):
        execute(args, plan)
    execute(args, plan)
    execute(args, plan)
    assert calls == [0, 1, 1]
    directory = tmp_path / "tungsten-100-B"
    report = campaign["inspect"](directory, plan, plan["smoke"][1])
    assert report["n"] == 200 and report["means"]["source_yield"] == 0
    data = directory / "population.json"
    data.write_text(json.dumps(plan["smoke"][0]["population"]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        execute(args, plan)
    assert calls == [0, 1, 1]


def test_paired_forward_entrypoint_imports():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, ADAPTER.with_name("pyrite_forward_ab.py"), "--help"], check=True
    )
