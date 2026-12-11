"""Verify source workload identity and parity for the qualification job."""

import json
import sys
from pathlib import Path

job = Path(sys.argv[1])
old = json.loads(Path(sys.argv[2]).read_text())
data = [
    json.loads((job / f"{mode}.json").read_text())
    for mode in ("plain", "memory", "device", "cprofile")
]
assert all(d["transport_precision"] == "fp64" and d["scoring_dtype"] == "float32" for d in data)
assert all(d["rows"] == old["rows"] and d["block_rows"] == old["block_rows"] for d in data)
for d in data:
    digests = {}
    for row in d["trials"]:
        digests.setdefault(row["arm"], set()).add(row["digest"])
    for arm, values in digests.items():
        assert len(values) == 1
        if arm.startswith("fused."):
            assert values == digests[arm.removeprefix("fused.")], arm
    for shape in ("joined", "blocks"):
        old_digest = {r["digest"] for r in old["trials"] if r["arm"] == shape}
        assert old_digest == digests["whole." + shape], shape
print("Historical joined and blocked digests matched in all four FP64 qualification passes.")
