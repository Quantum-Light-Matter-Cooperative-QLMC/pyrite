"""Row mapping for narrow BremsLib spectra (#2013).

CuPy compiles the scalar functions below as device functions. The same
mapping and ordered additions are testable without a CUDA device.
"""


def split_warps(n_energies, n_threads, n_segments):
    """Eight warps per block and eight blocks per energy, or zero to stay unsplit."""
    # At 29 energies the old launch occupied at most 29 of 84 SMs.
    # Limit the second launch to narrow grids with at least four tiles.
    # The padded tile increment must still fit in the kernel's uint32.
    warps = 8
    tile = n_threads * warps
    if n_threads == 256 and 0 < n_energies <= 64 and 4 * tile <= n_segments <= 2**32 - tile:
        return warps
    return 0


def row_offset(block, lane, warp, width, n_threads):
    """Warp w evaluates iteration w of this block's consecutive serial sums."""
    return warp * n_threads + block * width + lane


def fold_tile(shared, value, lane, width, n_threads):
    """Continue one original FP64 sum in iteration order, with no regrouping."""
    index = lane
    while index < n_threads:
        value += shared[index]
        index += width
    return value
