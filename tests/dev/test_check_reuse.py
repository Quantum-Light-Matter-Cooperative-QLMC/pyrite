"""The checks/ reuse rule gates known copies while allowing independent probes."""

import ast
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RULE_SCRIPT = ROOT / "checks" / "code_duplication.py"
NEW_CHECK = Path("checks/one_off.py")


@pytest.fixture(scope="module")
def findings_for():
    script = runpy.run_path(str(RULE_SCRIPT))

    def findings(source):
        return list(script["reuse_findings"](NEW_CHECK, source, ast.parse(source)))

    return findings


def test_tracked_checks_pass_reuse_gate():
    completed = subprocess.run(
        [sys.executable, str(RULE_SCRIPT), "--check-reuse"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_known_copies_name_the_canonical_import(findings_for):
    assert findings_for(
        "import hashlib\n"
        "import pyrite\n"
        "import numpy as np\n"
        "def checksummed(input_path: str) -> str:\n"
        "    return hashlib.sha256(input_path.read_bytes()).hexdigest()\n"
        "def error(actual, truth):\n"
        "    return float(np.sum(np.abs(actual - truth)) / np.sum(np.abs(truth)))\n"
    ) == [
        "checks/one_off.py:4: file-sha256: use `from pyrite._util.hashing import file_sha256`",
        "checks/one_off.py:6: spectral-l1: use "
        "`from pyrite.validation._spectral_error import relative_l1`",
    ]


@pytest.mark.parametrize(
    "source",
    [
        # The stand-alone preparation path has no PyRITE installation requirement.
        "import hashlib\n"
        "def digest(path):\n"
        "    return hashlib.sha256(path.read_bytes()).hexdigest()\n",
        "import hashlib\n"
        "import pyrite\n"
        "# check-reuse: allow file-sha256 - Keep this source identical to frozen evidence.\n"
        "def digest(path):\n"
        "    return hashlib.sha256(path.read_bytes()).hexdigest()\n",
        # Same domain, different observable and zero-reference policy.
        "import numpy as np\n"
        "import pyrite\n"
        "def error(candidate, reference):\n"
        "    return float(np.sum(np.abs(candidate - reference)) / max(np.sum(reference), 1e-3))\n",
        "from pyrite._util.hashing import file_sha256\n"
        "def record(path):\n"
        "    return {'sha256': file_sha256(path)}\n",
    ],
)
def test_distinct_and_intentional_scripts_are_admitted(findings_for, source):
    assert not findings_for(source)
