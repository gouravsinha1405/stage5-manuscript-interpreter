from __future__ import annotations

import shutil
from pathlib import Path


def prepare_local_stage4_copy(stage4_run: Path, run_dir: Path) -> Path:
    """Copy external Stage 4 artifacts locally so neither source repo is changed."""
    source_l4 = stage4_run.resolve() / "L4"
    manifest = source_l4 / "line_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Stage 4 manifest not found: {manifest}")

    destination_l4 = run_dir.resolve() / "adaptive" / "run" / "L4"
    if destination_l4.exists():
        shutil.rmtree(destination_l4)
    destination_l4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_l4, destination_l4)
    return destination_l4


def line_manifest_path(run_dir: Path) -> Path:
    path = run_dir / "adaptive" / "run" / "L4" / "line_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Local Stage 4 manifest not found: {path}")
    return path
