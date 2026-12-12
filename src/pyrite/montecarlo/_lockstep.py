"""Numerical contract for CPU lockstep (#1964), independent of execution policy."""

# Block zero keeps the original generator. The other blocks use SeedSequence
# children keyed by (0x1964, absolute block index). A full first attempt at
# 20,000 steps with all production columns needs 659 MiB at this width.
LOCKSTEP_BLOCK_SIZE = 256
LOCKSTEP_BLOCK_MODEL = f"lockstep-pcg64-1964-{LOCKSTEP_BLOCK_SIZE}-v1"
