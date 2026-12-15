"""Portable VTK multiblock scenes for geometry-only inspection."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..montecarlo.trajectory_scene import _manifest, _polydata
from ._assembly_mesh import assembly_meshes, check_resolution

if TYPE_CHECKING:
    from ..geometry import Assembly


def export_assembly_vtm(
    assembly: Assembly, output: str | os.PathLike[str], *, resolution: int = 48
) -> Path:
    """Export one display surface per occurrence in lab mm (experimental).

    Open the returned new ``.vtm`` in ParaView. Keep its adjacent
    ``assembly-*`` directory with it when moving the scene. Each block name
    is the absolute assembly path. Field data records the role, substance
    reference and authoring digest. No catalog, VTK or simulation run is
    required to write a preview. Display triangles confer no transport
    capability.

    ``resolution`` is the number of segments per circle, a multiple of four
    from 8 to 256. Boolean previews use scikit-image and that many grid
    cells per local axis. Thin features may disappear. Existing outputs raise ``FileExistsError``. Publication
    requires a local filesystem supporting hard links.
    """
    target = Path(output)
    if target.suffix.lower() != ".vtm":
        raise ValueError("assembly output must have a .vtm extension")
    if target.exists():
        raise FileExistsError(target)
    check_resolution(resolution)
    metadata = {
        "schema": "pyrite.assembly-scene.v1",
        "assembly_sha256": assembly.digest(),
        "frame": "lab",
        "units": "mm",
        "resolution": resolution,
        "representation": "display-only",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="assembly-", dir=target.parent))
    staged = directory / "scene.vtm"
    try:
        blocks = []
        for path, part, points, faces in assembly_meshes(assembly, resolution=resolution):
            assert part.substance is not None
            filename = f"{len(blocks):06d}.vtp"
            _polydata(
                directory / filename,
                points,
                triangles=faces,
                metadata=dict(
                    metadata,
                    block=path,
                    solid=type(part.item).__name__,
                    label=part.label or "",
                    role=part.role,
                    substance_kind=part.substance.kind,
                    substance_key=part.substance.key,
                ),
            )
            blocks.append((path, f"{directory.name}/{filename}"))
        _manifest(staged, blocks, metadata)
        # Publish complete relative references without replacing a racing writer.
        os.link(staged, target)
    except BaseException:
        shutil.rmtree(directory)
        raise
    staged.unlink()
    return target
