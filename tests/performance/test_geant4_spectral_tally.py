"""Bounded g4bench spectral tallies against direct raw calculations (#1663).

The C++ tally core is compiled without Geant4 through a small driver, so these
known-event tests exercise the same reduction code g4bench runs.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.perf.benchmark_matrix import load_spectral_manifest
from pyrite.perf.comparison import resolve_spectral_request

HARNESS = Path(__file__).resolve().parents[2] / "checks/geant4_performance"
MANIFEST = json.loads((HARNESS / "forward-spectral-v1.json").read_text())
CASE = "spectral-v1-tungsten-300kev-tr0.3-0deg"


@pytest.fixture(scope="module")
def modules():
    sys.path.insert(0, str(HARNESS))
    try:
        import geant4_spectral
        import spectral_tally

        yield SimpleNamespace(tally=spectral_tally, adapter=geant4_spectral)
    finally:
        sys.path.remove(str(HARNESS))


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path_factory.mktemp("driver") / "tally_driver"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-o", str(exe), str(HARNESS / "g4bench/tally_driver.cc")],
        check=True,
    )
    return exe


def request(workload, floor=None, angle=None):
    return resolve_spectral_request(
        MANIFEST,
        CASE,
        workload,
        "ss",
        half_angle_deg=angle if workload in "CD" else None,
        score_floor_keV=floor,
    )


def header(req, workload, *, cotally=1, batches=4, top_k=3, first=0, n, raw=10_000, raw_t=None):
    edges = req["fine_edges_keV"]
    floor, cos = req["score_floor_keV"], req["acceptance"]["min_cosine"]
    return [
        f"request {workload} {floor!r} {cos!r} {cotally} {batches} {top_k} {first} {n} "
        f"{raw} {n if raw_t is None else raw_t}",
        "edges " + " ".join(repr(float(e)) for e in edges),
    ]


def run_driver(driver, tmp_path, lines, name="t"):
    stem = tmp_path / name
    done = subprocess.run(
        [str(driver), str(stem)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    return done, stem


def random_events(req, workload, n, rng, *, workers=3, first=0):
    """Event lines with exact edges, endpoints, floors and acceptance ties mixed in."""
    edges = np.asarray(req["fine_edges_keV"])
    floor, cos_min = req["score_floor_keV"], req["acceptance"]["min_cosine"]
    endpoint = edges[-1]
    per_worker = {w: [f"W {w}"] for w in range(workers)}
    for event in range(n):
        lines = per_worker[int(rng.integers(workers))]
        lines.append(f"P {event}")
        for _ in range(int(rng.poisson(2.0))):
            pick = rng.random()
            if pick < 0.15:
                energy = float(rng.choice(edges))
            elif pick < 0.2:
                energy = float(floor)
            elif pick < 0.25:
                energy = float(endpoint)
            else:
                energy = float(np.exp(rng.uniform(np.log(0.5), np.log(endpoint))))
            cosine = float(cos_min) if rng.random() < 0.1 else float(rng.uniform(-1, 1))
            lines.append(f"C {energy!r} {cosine!r}")
            admitted = floor <= energy <= endpoint and cosine >= cos_min
            if workload == "D" and admitted:
                if rng.random() < 0.6:
                    lines.append(f"E {energy!r} {cosine!r} {int(rng.integers(3))}")
                else:
                    lines.append(f"R {energy!r} {cosine!r}")
        terminal = int(rng.integers(4, 8))
        lines.append(f"T {terminal} {float(rng.uniform(1, 299)) if terminal != 7 else 0.0!r}")
        lines.append("END")
    return [line for w in sorted(per_worker) for line in per_worker[w]]


def oracle_for(m, req, workload, stem, workers, *, batches=4, top_k=3, cotally=True):
    stems = [Path(f"{stem}.w{w}") for w in range(workers)]
    photons, terminals = m.tally.read_raw(stems)
    ids, cov, fine = m.tally.primary_vectors(
        req, workload, photons, terminals, source_cotally=cotally
    )
    return m.tally.oracle_tally(ids, cov, fine, batches=batches, top_k=top_k)


@pytest.mark.parametrize(
    ("workload", "floor", "angle"), [("B", 1, None), ("C", 10, 15), ("D", 1, 30)]
)
def test_streaming_tally_matches_raw_oracle(modules, driver, tmp_path, workload, floor, angle):
    req = request(workload, floor, angle)
    rng = np.random.default_rng(1663)
    n = 400
    lines = header(req, workload, n=n) + random_events(req, workload, n, rng)
    done, stem = run_driver(driver, tmp_path, lines)
    assert done.returncode == 0, done.stderr
    tally = modules.tally.read_tally(f"{stem}.tally")
    modules.tally.check_identity(tally)
    oracle = oracle_for(modules, req, workload, stem, 3)
    modules.tally.compare_to_oracle(tally, oracle)
    assert tally["header"]["score_checksum"] == oracle["score_checksum"]
    assert tally["header"]["n"] == n
    assert 0 < oracle["zero_spectral"] < n
    summary = modules.tally.summarize(tally)
    cov = np.asarray(
        modules.tally.primary_vectors(
            req, workload, *modules.tally.read_raw([Path(f"{stem}.w{w}") for w in range(3)])
        )[1]
    )
    np.testing.assert_allclose(summary["cov_mean"], np.cov(cov, rowvar=False) / n, atol=1e-12)


def test_known_event_bins_faces_and_ties(modules, driver, tmp_path):
    req = request("D", 10, 30)
    edges = req["fine_edges_keV"]
    cos_min = req["acceptance"]["min_cosine"]
    interior = edges[100]
    lines = header(req, "D", n=3, batches=2, top_k=2) + [
        "W 0",
        "P 0",
        f"C {interior!r} {cos_min!r}",  # inclusive cone edge, interior edge -> higher bin
        f"E {interior!r} {cos_min!r} 1",
        "C 300.0 1.0",  # exact endpoint -> last bin
        "R 300.0 1.0",  # removed: source only
        "C 9.999 1.0",  # below the 10 keV floor
        f"C 50.0 {np.nextafter(cos_min, -1)!r}",  # just outside the cone
        "T 5 120.0",
        "END",
        "P 1",
        "T 7 0.0",
        "END",  # zero primary
        "P 2",
        "C 20.0 0.99",
        "E 20.0 0.99 2",  # side face
        "T 6 3.0",
        "END",
    ]
    done, stem = run_driver(driver, tmp_path, lines)
    assert done.returncode == 0, done.stderr
    t = modules.tally.read_tally(f"{stem}.tally")
    F = modules.tally.FINE
    agg = dict(zip(modules.tally.AGGREGATES, t["cov_sum"][: modules.tally.N_AGG], strict=True))
    assert agg["source_count"] == 3 and agg["escape_count"] == 2
    assert agg["source_energy_keV"] == interior + 300.0 + 20.0
    assert agg["escape_downstream_count"] == 1 and agg["escape_side_count"] == 1
    assert agg["escape_entrance_count"] == 0
    assert agg["transmitted"] == agg["stopped"] == agg["side_exited"] == 1
    assert agg["transmitted_energy_keV"] == 120.0
    assert t["fine_sum"][100] == 1 and t["fine_sum"][99] == 0  # tie goes to the higher bin
    assert t["fine_sum"][F - 1] == 1 and t["fine_sum"][2 * F + F - 1] == 0  # endpoint, removed
    h = t["header"]["counters"]
    assert (h["below_floor"], h["outside_acceptance"], h["removed"], h["escaped"]) == (1, 1, 1, 2)
    assert h["zero_spectral"] == 1
    assert np.all(t["fine_sum"][: np.searchsorted(edges, 10.0)] == 0)  # masked floor bins
    assert t["top_id"][0, 0] == 0 and t["top_value"][0, 0] == 2  # source_count top primary
    np.testing.assert_array_equal(t["batch_n"], [2, 1])


def test_worker_and_shard_merges_equal_single_run(modules, driver, tmp_path):
    req = request("D", 1, 45)
    n, split = 300, 170
    rng = np.random.default_rng(7)
    events = random_events(req, "D", n, rng, workers=1)
    body = events[1:]
    # single worker, one run
    single, s_stem = run_driver(driver, tmp_path, header(req, "D", n=n) + ["W 0"] + body, "single")
    assert single.returncode == 0, single.stderr
    whole = modules.tally.read_tally(f"{s_stem}.tally")
    # same events as two independent shards with local event ids
    cut = next(i for i, line in enumerate(body) if line == f"P {split}")
    shard_a = ["W 0"] + body[:cut]
    shard_b = ["W 0"] + [
        f"P {int(line.split()[1]) - split}" if line.startswith("P ") else line
        for line in body[cut:]
    ]
    shards = []
    for index, (first, count, lines) in enumerate(
        [(0, split, shard_a), (split, n - split, shard_b)]
    ):
        done, stem = run_driver(
            driver, tmp_path, header(req, "D", n=count, first=first) + lines, f"s{index}"
        )
        assert done.returncode == 0, done.stderr
        t = modules.tally.read_tally(f"{stem}.tally")
        t["shard"] = dict(
            index=index,
            seed=100 + index,
            first_primary=first,
            histories=count,
            request_sha256=req["request_sha256"],
        )
        shards.append(t)
    merged = modules.tally.merge_tallies(shards[::-1])
    for key in (*modules.tally.ADDITIVE, "top_value", "top_id"):
        np.testing.assert_allclose(merged[key], whole[key], rtol=1e-12, equal_nan=True)
    for key in ("id_checksum", "score_checksum", "n", "histories"):
        assert merged["header"][key] == whole["header"][key]
    # refusals: duplicate, missing, overlapping, reused seed, digest drift
    with pytest.raises(ValueError, match="duplicate shard"):
        modules.tally.merge_tallies([shards[0], shards[0]])
    with pytest.raises(ValueError, match="gap"):
        modules.tally.merge_tallies([shards[1]])
    reseeded = dict(shards[1], shard=dict(shards[1]["shard"], seed=100))
    with pytest.raises(ValueError, match="reused seed"):
        modules.tally.merge_tallies([shards[0], reseeded])
    drift = dict(shards[1], shard=dict(shards[1]["shard"], request_sha256="0" * 64))
    with pytest.raises(ValueError, match="different request"):
        modules.tally.merge_tallies([shards[0], drift])
    lying = dict(shards[1], header=dict(shards[1]["header"], first_primary=split - 1))
    with pytest.raises(ValueError, match="checksum"):
        modules.tally.merge_tallies([shards[0], lying])


def test_unaccounted_admitted_photon_is_refused_without_cotally(modules, driver, tmp_path):
    req = request("D", 1, 30)
    lines = header(req, "D", n=2, cotally=0) + ["W 0", "P 0", "C 20 1.0", "T 7 0", "END"]
    done, stem = run_driver(driver, tmp_path, lines + ["P 1", "T 7 0", "END"], "lost")
    assert done.returncode == 0, done.stderr
    with pytest.raises(ValueError, match="neither escaped nor removed"):
        modules.tally.check_identity(modules.tally.read_tally(f"{stem}.tally"))


def test_adapter_merge_reads_relative_records_and_refuses_build_drift(
    modules, driver, tmp_path, monkeypatch
):
    req = request("B", 1)
    (tmp_path / "out").mkdir()
    for index in range(2):
        lines = header(req, "B", n=2, first=2 * index) + ["W 0"]
        lines += ["P 0", "T 7 0", "END", "P 1", "T 7 0", "END"]
        done, stem = run_driver(driver, tmp_path / "out", lines, f"s{index}")
        assert done.returncode == 0, done.stderr
        tally = Path(f"{stem}.tally")
        record = dict(
            tally=tally.name,
            shard=dict(
                index=index,
                seed=index,
                first_primary=2 * index,
                histories=2,
                request_sha256=req["request_sha256"],
                tally_sha256=hashlib.sha256(tally.read_bytes()).hexdigest(),
            ),
            executable_sha256="a" * 64,
            source_sha256={},
            bounds=dict(runtime=dict(build=dict(g4version="1142", workers=str(index + 1)))),
        )
        (tmp_path / "out" / f"s{index}.json").write_text(json.dumps(record))
    monkeypatch.chdir(tmp_path)
    argv = ["merge", "out/s0.json", "out/s1.json", "--output", "out/merged.json"]
    modules.adapter.main(argv)  # thread layout may differ between shards
    drifted = dict(record, executable_sha256="b" * 64)
    (tmp_path / "out/s1.json").write_text(json.dumps(drifted))
    with pytest.raises(ValueError, match="different g4bench builds"):
        modules.adapter.main(argv)


def test_missing_primary_and_overflow_are_refused(modules, driver, tmp_path):
    req = request("B", 1)
    lines = header(req, "B", n=3) + ["W 0", "P 0", "T 7 0", "END", "P 2", "T 7 0", "END"]
    done, stem = run_driver(driver, tmp_path, lines, "missing")
    assert done.returncode == 0
    with pytest.raises(ValueError, match="covers 2 of 3"):
        modules.tally.check_identity(modules.tally.read_tally(f"{stem}.tally"))
    lines = header(req, "B", n=1) + ["W 0", "P 0", "C 300.5 0.1", "T 7 0", "END"]
    done, stem = run_driver(driver, tmp_path, lines, "over")
    with pytest.raises(ValueError, match="endpoint"):
        modules.tally.check_identity(modules.tally.read_tally(f"{stem}.tally"))
    for bad in (
        ["W 0", "P 0", "C 20 0.5", "E 20 0.5 1", "T 7 0", "END"],
        ["W 0", "P 0", "T 7 0", "T 5 1", "END"],
        ["W 0", "P 0", "END"],
        ["W 0", "P 3", "T 7 0", "END"],
    ):
        done, _ = run_driver(driver, tmp_path, header(req, "B", n=3) + bad, "bad")
        assert done.returncode == 3, bad


def test_memory_is_fixed_in_n_and_bounded_by_raw_capacity(modules, driver, tmp_path):
    req = request("C", 10, 30)
    rng = np.random.default_rng(3)
    sizes = {}
    # From N = 201 on, the top-score rows of the #1665 moments are full size.
    for n in (300, 2000):
        lines = header(req, "C", n=n, raw=0, raw_t=0) + random_events(req, "C", n, rng, workers=2)
        done, stem = run_driver(driver, tmp_path, lines, f"n{n}")
        assert done.returncode == 0, done.stderr
        t = modules.tally.read_tally(f"{stem}.tally")
        sizes[n] = (Path(f"{stem}.tally").stat().st_size, t["header"]["reserved_bytes"])
    assert sizes[300][1] == sizes[2000][1]  # reservation independent of N
    lines = header(req, "C", n=50, raw=0, raw_t=0) + random_events(req, "C", 50, rng, workers=1)
    done, stem = run_driver(driver, tmp_path, lines, "one")
    one = modules.tally.read_tally(f"{stem}.tally")["header"]["reserved_bytes"]
    assert sizes[300][1] == 2 * one  # linear in workers
    assert abs(sizes[300][0] - sizes[2000][0]) < 64  # only header digits differ
    lines = header(req, "C", n=50, raw=5, raw_t=50) + random_events(req, "C", 50, rng, workers=1)
    done, stem = run_driver(driver, tmp_path, lines, "capped")
    t = modules.tally.read_tally(f"{stem}.tally")
    assert t["header"]["raw_overflow"] is True
    assert t["header"]["reserved_bytes"] - one == 5 * 32 + 50 * 24
    assert Path(f"{stem}.w0.photons").stat().st_size == 5 * 32


def test_population_limits_and_cotally_policy(modules):
    validate = modules.adapter.validate_population
    validate(2**31 - 1, 0, 0)
    for bad in ((2**31, 0, 0), (0, 0, 0), (10, -1, 0), (10, 2**31, 0), (10, 0, 2**52)):
        with pytest.raises(ValueError, match="must"):
            validate(*bad)
    assert modules.adapter.source_cotally("D", "accuracy-reference")
    assert not modules.adapter.source_cotally("D", "confirmation")
    assert not modules.adapter.source_cotally("C", "pilot")


def fake_log(
    req,
    *,
    threads=2,
    build="multithreaded=1 ndebug=1 optimized=1",
    gammas=None,
    generator="ModifiedTsai",
):
    element = req["scene"]["composition"][0]
    gammas = gammas or (
        ["Transportation", "phot", "compt", "Rayl", "conv"]
        if req["workload"] == "D"
        else ["Transportation"]
    )
    workers = "\n".join(f"G4BENCH_WORKER tid={i} cpu={i} allowed_cpus=1" for i in range(threads))
    return f"""{workers}
G4BENCH_GEOMETRY z={element["atomic_number"]} a_g_mol=183.84161 density_g_cm3=19.26107 atoms_per_ang3={element["number_density_ang3"]!r} elements=1 isotopes=5 half_x_mm=5 half_y_mm=5 half_z_um={req["scene"]["thickness_um"] / 2!r}
G4BENCH_EMFLAGS fluo=0 auger=0 pixe=0 loss_fluctuations=0
G4BENCH_MODEL e- eBrem eBremSB emin_keV=1 emax_keV=1e9
G4BENCH_BREM_ANGULAR energy_model=eBremSB generator={generator}
G4BENCH_BUILD g4version=1142 {build} run_manager_type=1 workers={threads} g4ledata=/x
G4BENCH_SPECTRAL workload={req["workload"]} floor_keV={req["score_floor_keV"]!r} min_cosine={req["acceptance"]["min_cosine"]!r} source_cotally=1 first_primary=0 histories=10
""" + "\n".join(f"G4BENCH_PROCESS gamma {g}" for g in gammas)


def test_runtime_audit_refuses_drift(modules):
    req = request("D", 1, 30)
    audit = modules.adapter.audit_spectral
    record = audit(fake_log(req), req, 2)
    assert record["photon_processes"] == ["Rayl", "Transportation", "compt", "conv", "phot"]
    with pytest.raises(RuntimeError, match="Release"):
        audit(fake_log(req, build="multithreaded=0 ndebug=1 optimized=1"), req, 2)
    with pytest.raises(RuntimeError, match="workers"):
        audit(fake_log(req, threads=1), req, 2)
    with pytest.raises(RuntimeError, match="photon processes"):
        audit(fake_log(req, gammas=["Transportation"]), req, 2)
    wide = resolve_spectral_request(
        MANIFEST, CASE, "D", "ss", half_angle_deg=30, width_mm=40, score_floor_keV=1
    )
    with pytest.raises(RuntimeError, match="half_x_mm"):
        audit(fake_log(req), wide, 2)


@pytest.mark.parametrize("workload", ["A", "D"])
def test_command_lowers_the_request(modules, tmp_path, workload):
    req = (
        request("D", 10, 15)
        if workload == "D"
        else resolve_spectral_request(MANIFEST, CASE, "A", "ss")
    )
    args = SimpleNamespace(
        executable=tmp_path / "g4bench",
        histories=10,
        warmup=0,
        seed=5,
        threads=2,
        first_primary=40,
        batches=4,
        top_k=3,
        moment_block=64,
        raw_audit=True,
        raw_photon_capacity=99,
    )
    if workload == "A":
        edges = np.geomspace(1.0, req["scene"]["energy_keV"], 257)
        edges[128] = np.nextafter(edges[128], np.inf)
        cmd = modules.adapter.g4bench_command(
            req, args, tmp_path, cotally=False, transport_edges_keV=edges.tolist()
        )
        assert "--floor-kev" not in cmd
        np.testing.assert_array_equal(np.fromfile(tmp_path / "edges.f64", dtype="<f8"), edges)
        return

    cmd = modules.adapter.g4bench_command(req, args, tmp_path, cotally=True)
    opts = dict(zip(cmd[1::2], cmd[2::2], strict=True))
    assert opts["--workload"] == "D" and float(opts["--z"]) == 74
    assert opts["--brem-angular"] == "modified-tsai"
    assert float(opts["--density-g-cm3"]) == req["scene"]["density_g_cm3"]
    assert float(opts["--min-cosine"]) == req["acceptance"]["min_cosine"]
    assert opts["--floor-kev"] == "10.0" and opts["--first-primary"] == "40"
    assert opts["--raw-terminal-capacity"] == "10" and opts["--source-cotally"] == "1"
    assert opts["--moment-block"] == "64"
    edges = np.fromfile(tmp_path / "edges.f64", dtype="<f8")
    np.testing.assert_array_equal(edges, req["fine_edges_keV"])


def test_campaign_2bs_is_request_owned_and_audited(modules, tmp_path):
    adapter = modules.adapter
    manifest = load_spectral_manifest(adapter.MANIFEST)
    new = resolve_spectral_request(manifest, CASE, "D", "ss", half_angle_deg=30, score_floor_keV=1)
    old = request("D", 1, 30)
    assert new["contract_sha256"] != old["contract_sha256"]
    assert new["request_sha256"] != old["request_sha256"]
    assert new["engines"]["pyrite"] == old["engines"]["pyrite"]
    assert new["fine_edges_keV"] == old["fine_edges_keV"]
    args = SimpleNamespace(
        executable=tmp_path / "g4bench",
        histories=10,
        warmup=0,
        seed=5,
        threads=2,
        first_primary=0,
        batches=4,
        top_k=3,
        moment_block=64,
        raw_audit=False,
    )
    cmd = adapter.g4bench_command(new, args, tmp_path, cotally=True)
    assert cmd[cmd.index("--brem-angular") + 1] == "2bs"
    with pytest.raises(RuntimeError, match=r"angular generator.*2bs"):
        adapter.audit_spectral(fake_log(new), new, 2)
    audit = adapter.audit_spectral(fake_log(new, generator="AngularGen2BS"), new, 2)
    assert audit["brems_angular"] == {"energy_model": "eBremSB", "generator": "AngularGen2BS"}


def test_shards_seal_as_primary_spectral_evidence(modules, driver, tmp_path):
    """Native g4bench moments equal #1665 direct-array reduction of the same primaries."""
    from pyrite.perf._spectral_primary import (
        G4_SEED_MAX,
        finish_shard,
        freeze_population,
        merge_population,
        population_statistics,
        reduce_block,
    )

    t = modules.tally
    req = request("D", 1, 45)
    counts = (120, 260, 230)  # one shard below the 201 top scores
    starts = np.cumsum((0, *counts[:-1])).tolist()
    projections = {
        "escape_yield": dict(fine="escape_count", bins=[0, t.FINE]),
        "escape_energy": dict(fine="escape_energy_keV", bins=[0, t.FINE]),
        "escape_coarse_3": dict(fine="escape_count", bins=[24, 32]),
    }
    exact = ["escape_yield", "escape_energy", "transmitted", "escape_coarse_3"]
    exact.append("escape_entrance_count")
    fine = ["escape_count", "escape_energy_keV"]

    def freeze(**overrides):
        layout = dict(
            scene=req["request_sha256"],
            arm="geant4",
            role="pilot",
            namespace="g4-pilot",
            edges_keV=req["fine_edges_keV"],
            exact=exact,
            fine=fine,
            projections=projections,
            shards=[
                dict(id=f"b{i}", batch=f"b{i}", stream=f"s{i}", start=start, count=count)
                for i, (start, count) in enumerate(zip(starts, counts, strict=True))
            ],
        )
        return freeze_population(**{**layout, **overrides})

    population = freeze()
    rng = np.random.default_rng(1665)
    native, direct, tallies = [], [], []
    for i, count in enumerate(counts):
        planned = t.population_shard(population, f"b{i}")
        assert planned["first_primary"] == starts[i] and planned["histories"] == count
        assert 1 <= planned["seed"] <= G4_SEED_MAX
        events = random_events(req, "D", count, rng, workers=3)
        lines = header(req, "D", n=count, first=starts[i]) + ["moment_block 37", *events]
        done, stem = run_driver(driver, tmp_path, lines, f"pop{i}")
        assert done.returncode == 0, done.stderr
        tally = t.read_tally(f"{stem}.tally")
        compare = oracle_for(modules, req, "D", stem, 3)
        t.compare_to_oracle(tally, compare)  # block, worker and pairwise merges
        native.append(t.primary_shard(tally, population, f"b{i}", seed=planned["seed"]))
        tallies.append(tally)
        photons, terminals = t.read_raw([Path(f"{stem}.w{w}") for w in range(3)])
        ids, cov, fvec = t.primary_vectors(req, "D", photons, terminals)
        assert np.array_equal(ids, np.arange(starts[i], starts[i] + count))
        scores = dict(
            exact=dict(transmitted=cov[:, 0], escape_entrance_count=cov[:, 9]),
            fine=dict(
                escape_count=fvec[:, 2 * t.FINE : 3 * t.FINE],
                escape_energy_keV=fvec[:, 3 * t.FINE :],
            ),
        )
        block = reduce_block(population, f"b{i}", starts[i], **scores)
        direct.append(finish_shard(population, f"b{i}", [block]))

    for a, b in zip(native, direct, strict=True):
        ma, mb = a["moments"], b["moments"]
        assert ma["n"] == mb["n"] and ma["zeros"] == mb["zeros"]
        for key in ("mean", "m2", "m3", "m4", "scatter", "top"):
            x, y = np.asarray(ma[key]), np.asarray(mb[key])
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9 * np.abs(y).max())
    left = population_statistics(merge_population(population, native))
    right = population_statistics(merge_population(population, direct[::-1]))
    for key in ("mean", "covariance_mean", "variance_mean"):
        np.testing.assert_allclose(left[key], right[key], rtol=1e-9, atol=1e-15)

    seed = t.population_shard(population, "b1")["seed"]
    with pytest.raises(ValueError, match="frozen stream's seed"):
        t.primary_shard(tallies[1], population, "b1", seed=seed + 1)
    with pytest.raises(ValueError, match="primary range"):
        t.primary_shard(
            tallies[1], population, "b2", seed=t.population_shard(population, "b2")["seed"]
        )
    moved = freeze(edges_keV=np.asarray(req["fine_edges_keV"]) * 1.001)
    with pytest.raises(ValueError, match="edges"):
        t.primary_shard(tallies[1], moved, "b1", seed=t.population_shard(moved, "b1")["seed"])
    odd = freeze(
        projections={**projections, "escape_coarse_3": dict(fine="escape_count", bins=[1, 9])}
    )
    with pytest.raises(ValueError, match="not a Geant4 coarse"):
        t.primary_shard(tallies[1], odd, "b1", seed=t.population_shard(odd, "b1")["seed"])
    with pytest.raises(ValueError, match="missing, duplicate"):
        merge_population(population, native[:2])
    other = freeze(namespace="g4-confirmation")
    assert t.population_shard(other, "b1")["seed"] != seed

    # The run CLI takes range and seed from the frozen shard and refuses conflicts.
    path = tmp_path / "population.json"
    path.write_text(json.dumps(population))

    def cli(**given):
        base = dict(first_primary=None, histories=None, seed=None, purpose="pilot")
        return SimpleNamespace(**{**base, **given}, population=path, population_shard="b1")

    args = cli()
    assert modules.adapter.frozen_shard(args)["sha256"] == population["sha256"]
    assert (args.first_primary, args.histories, args.seed) == (starts[1], counts[1], seed)
    with pytest.raises(ValueError, match="role"):
        modules.adapter.frozen_shard(cli(purpose="confirmation"))
    with pytest.raises(ValueError, match="--seed differs"):
        modules.adapter.frozen_shard(cli(seed=seed + 1))
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(dict(population, namespace="other")))
    with pytest.raises(ValueError, match="digest"):
        modules.adapter.frozen_shard(SimpleNamespace(**{**vars(cli()), "population": tampered}))
    matching = cli(histories=counts[1])
    modules.adapter.frozen_shard(matching)
    assert matching.seed == seed


def test_geant4_and_pyrite_shards_share_one_comparison_plan(modules, driver, tmp_path):
    """Both adapters' records feed one frozen cross-engine comparison."""
    from pyrite.perf._spectral_equivalence import freeze_spectral_comparison, spectral_equivalence
    from pyrite.perf._spectral_primary import (
        freeze_population,
        merge_population,
        pyrite_seed,
        replay_shard,
    )

    t = modules.tally
    req = request("D", 1, 45)
    count, n_shards = 250, 3
    projections = {
        "escape_yield": dict(fine="escape_count", bins=[0, t.FINE]),
        "escape_energy": dict(fine="escape_energy_keV", bins=[0, t.FINE]),
    }

    def freeze(arm):
        return freeze_population(
            scene=req["request_sha256"],
            arm=arm,
            role="confirmation",
            namespace=f"confirm/{arm}",
            edges_keV=req["fine_edges_keV"],
            exact=list(projections),
            fine=["escape_count", "escape_energy_keV"],
            projections=projections,
            shards=[
                dict(id=f"b{i}", batch=f"b{i}", stream=f"b{i}", start=i * count, count=count)
                for i in range(n_shards)
            ],
        )

    g4, py = freeze("geant4"), freeze("pyrite")
    rng = np.random.default_rng(1665)
    g4_shards, py_shards = [], []
    eV = [1e3 * edge for edge in req["fine_edges_keV"]]
    for i in range(n_shards):
        events = random_events(req, "D", count, rng, workers=2)
        lines = header(req, "D", n=count, first=i * count) + events
        done, stem = run_driver(driver, tmp_path, lines, f"x{i}")
        assert done.returncode == 0, done.stderr
        tally = t.read_tally(f"{stem}.tally")
        g4_seed = t.population_shard(g4, f"b{i}")["seed"]
        g4_shards.append(t.primary_shard(tally, g4, f"b{i}", seed=g4_seed))
        photons, terminals = t.read_raw([Path(f"{stem}.w{w}") for w in range(2)])
        _, _, fine = t.primary_vectors(req, "D", photons, terminals)
        scores = dict(
            primary_ids=np.arange(count),
            escape_photons=fine[:, 2 * t.FINE : 3 * t.FINE],
            escape_energy_eV=1e3 * fine[:, 3 * t.FINE :],
        )
        seed = pyrite_seed(py["namespace"], f"b{i}")
        py_shards.append(replay_shard(py, f"b{i}", scores, bin_edges_eV=eV, seed=seed))
    tests = [
        dict(id="yield", kind="linear", weights=dict(escape_yield=1.0), margin=0.5),
        dict(
            id="survival",
            kind="ratio",
            numerator="escape_energy",
            denominator="escape_yield",
            margin=50.0,
        ),
    ]
    plan = freeze_spectral_comparison(g4, py, tests)
    result = spectral_equivalence(
        plan, merge_population(g4, g4_shards), merge_population(py, py_shards)
    )
    # Identical primaries in both arms: estimates agree to rounding, so wide
    # margins (0.5 photons per primary, 50 keV mean escape energy) must pass.
    for row in result.values():
        left, right = row["arm_estimates"]
        assert left == pytest.approx(right, rel=1e-12)
        assert row["status"] == "equivalent"


def test_runtime_audit_records_the_brems_split_separately_from_score_floor(modules):
    req = request("D", 10, 30)
    audit = modules.adapter.audit_spectral
    log = fake_log(req) + "\nG4BENCH_BREM_SPLIT beam_keV=300 gamma_cut_keV=1 model_min_keV=0 "
    log += "restricted_keV_per_mm=2 total_keV_per_mm=12\n"
    split = audit(log, req, 2)["brems_split"]
    assert split["gamma_cut_keV"] == 1
    assert split["effective_cut_keV"] == 1
    assert split["restricted_keV_per_mm"] == 2
    assert split["total_keV_per_mm"] == 12
    assert "brems_split" not in audit(fake_log(req), req, 2)
    with pytest.raises(RuntimeError, match="bremsstrahlung split"):
        audit(log.replace("total_keV_per_mm=12", "total_keV_per_mm=1"), req, 2)
