"""Best-effort Linux process and memory-cgroup samples, in bytes."""

import re
from functools import cache
from pathlib import Path


@cache
def memory_cgroup():
    proc = Path("/proc/self")
    memberships = dict(
        line.split(":", 2)[1:] for line in (proc / "cgroup").read_text().splitlines()
    )
    for line in (proc / "mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        filesystem, _, options = right.split()
        if filesystem == "cgroup2" and "" in memberships:
            group, counter = memberships[""], "memory.current"
        elif filesystem == "cgroup" and "memory" in options.split(","):
            group = next(
                path for names, path in memberships.items() if "memory" in names.split(",")
            )
            counter = "memory.usage_in_bytes"
        else:
            continue
        mount_root, mount = (
            Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), part))
            for part in left.split()[3:5]
        )
        relative = Path(group)
        if relative.is_relative_to(mount_root):
            relative = relative.relative_to(mount_root)
        elif group == "/":  # A private cgroup namespace can expose just the mount root.
            relative = Path(".")
        else:
            continue
        return mount / relative / counter
    return None


def sample_memory():
    result = {}
    try:
        rss = next(
            line.split()[1]
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith("VmRSS:")
        )
        result["rss_bytes"] = int(rss) * 1024
    except (OSError, ValueError, StopIteration):
        result["rss_bytes"] = None
    try:
        counter = memory_cgroup()
        result["cgroup_memory_bytes"] = int(counter.read_text()) if counter is not None else None
    except (OSError, ValueError, StopIteration):
        result["cgroup_memory_bytes"] = None
    return result
