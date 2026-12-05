"""Source checks for native buffer ownership and shipped license notices."""

import re
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("binding", "function", "snapshots"),
    [
        ("rng", "keyed_uniforms", ("let keys = copy_slice(keys)?;",)),
        ("rng", "choice", ("let (probabilities, tolerance) = choice_probabilities(py, p)?;",)),
        (
            "special",
            "map_array",
            ("let shape = x.shape().to_vec();", "let mut values = copy_slice(values)?;"),
        ),
        (
            "special",
            "special_brentq_bracketed",
            ('let coefficients = copy_slice(contiguous("coefficients", &coefficients)?)?;',),
        ),
    ],
)
def test_native_array_snapshots_precede_detach(binding, function, snapshots):
    # Source checks make the ownership regression deterministic without racing writes
    # against a borrowed slice in the unfixed extension.
    source = (ROOT / "crates/pyrite-py/src" / f"{binding}.rs").read_text()
    body = re.search(
        rf"^(?P<indent> *)fn {function}\b(?P<body>.*?)\n(?P=indent)\}}",
        source,
        re.DOTALL | re.MULTILINE,
    )
    assert body is not None
    attached, detach, _ = body["body"].partition("py.detach(move ||")
    assert detach, f"{function} should move its owned inputs into detach"
    for snapshot in snapshots:
        assert snapshot in attached
    if function == "choice":
        assert "-> PyResult<(Option<Vec<f64>>, f64)>" in source


# SHA-256 of the whitespace-normalized upstream texts. NumPy and SciPy texts
# come from the locked distributions, with bundled notices from their sources.
@pytest.mark.parametrize(
    ("component", "digests"),
    [
        (
            "NumPy",
            [
                "6b7dbbd2e6dd1bf8cdc9ce51614aa39674136cc3d2d5969b4b7d4d5f12f5fab2",
                "4655d1b83156ba32ed4551179ec5c78073942a4e4c18c30a17cd9f3caca04dda",
                "20e7f639dea7870e6998c552492f6c44e68fe06d54a770036f00102306c3436a",
                "f1ded7ca77d461cc7d8dfc986ea25bfd6b50e8a20fef82fc763a9c152ba56c44",
                "0fedac8344f7456def7a16da731a5165ec170206130edbb43c1b2650ef01dcd6",
            ],
        ),
        (
            "SciPy",
            [
                "5609ac35fb93c19b9ca4d391bf810b26c0b20e5c7ab9d6e991dc532841b313a0",
                "f9dfe0d1c26038d03ce6fa8b1853501a6aedb0b3643e6048852ab86bd141c570",
                "7400569ec8932155658f76a7235d0f19682b3823f43d1533e6253fcdea7f5435",
            ],
        ),
        ("xsf", ["a65db1255d8d172fbe8f2e0a7f23479c334ac35ab83b3fca287471791c0e25b5"]),
        # Shared Reference LAPACK 3.12.0 and 3.12.1 LICENSE.
        (
            "Reference LAPACK",
            ["c5572b9bed1275dfca02369c9e32916713fef182ea949c35b49f839e73c6958e"],
        ),
        (
            "OpenBLAS",
            [
                "23d83387367aee873ee77efa2348c5bc30489c01ed0c7ab1b12df8ac73c30803",
                "43c909907543284a0dca68bd07286dcc8914bf200281342baf2b2829e0433b74",
                "f3592ebfe27aa429d60ce493a229f2eec21f7de238b6d051b97cc0ac740b052a",
            ],
        ),
        (
            "PCG",
            [
                "f262bb4b2d187146dcae3f08e514eadd91fbfdc2b8fd289f5db86c690cc8019f",
                "25b842a69ab6377bfab878b703aba1f7a615b4c01e1b4def6790ab2556e0f0c2",
            ],
        ),
    ],
)
def test_native_third_party_notices(component, digests):
    blocks = re.findall(r"```text\n(.*?)\n```", _notice_section(component), re.DOTALL)
    assert [_notice_digest(block) for block in blocks] == digests


def _notice_section(component):
    notices = (ROOT / "THIRD-PARTY-NOTICES.md").read_text()
    _, heading, section = notices.partition(f"\n## {component} (")
    assert heading
    return section.split("\n## ", 1)[0]


def _notice_digest(text):
    return sha256(" ".join(text.split()).encode()).hexdigest()


# Pin source and use statements as well as the verbatim licenses above.
@pytest.mark.parametrize(
    ("component", "digest"),
    [
        ("NumPy", "d924dd737a87f8f9f71851f2ceecc5c832bc275057eb32bcff89dbc677d3c22b"),
        ("SciPy", "6fd3f716a6f08304ea7b3a4b33ee1d1580a2cc602c1ae1edf6698ad8240b0ae6"),
        ("xsf", "d9d7137f07d080547b638b92e0993258cfd8d2fcd950b310827ecf4255ab6906"),
        ("Reference LAPACK", "0ac41a1dcda137550ee5d739e576e524d2214cf5fbb0aef5fca29f2e339934f5"),
        ("OpenBLAS", "ee131b8094ec4864c1d914fdfc9ed3bf655df58d8727f9ea194d2e00a8f781ef"),
    ],
)
def test_native_source_notices(component, digest):
    section = _notice_section(component)
    attribution = section[section.index("- **Source**:") : section.index("```text")]
    assert _notice_digest(attribution) == digest


def test_native_numpy_port_source_attribution():
    rng = ROOT / "crates/pyrite-rng/src"
    seed_sequence = (rng / "seed_sequence.rs").read_text()
    pcg64 = (rng / "pcg64.rs").read_text()
    assert "numpy/random/bit_generator.pyx" in seed_sequence
    assert "Copyright (c) 2005-2025, NumPy Developers." in seed_sequence
    assert "NumPy PCG64 wrapper, numpy/random/_pcg64.pyx" in pcg64
    assert "NumPy Developers, under BSD-3-Clause." in pcg64
