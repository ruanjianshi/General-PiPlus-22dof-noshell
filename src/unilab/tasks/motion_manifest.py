"""Shared reference-motion manifest parsing for pi_plus tasks.

The pi_plus motion library carries one ``manifest.json`` next to its CSV clips
recording per-clip provenance: source project, frame count, duration, and the
FPS the CSV was authored at. Both pi_plus tasks need two things from it:

* the per-clip source FPS, so ``MotionLib`` resamples each clip from its real
  master rate instead of assuming one library-wide rate (a mixed 30 Hz / 50 Hz
  library would otherwise play the 50 Hz clips at 0.6x speed), and
* the source-project grouping that the reset samplers key their weights on.

This leaf deliberately lives at the ``tasks`` level rather than inside either
task package: both SuperMimic and UFO read the same manifest, and putting it in
one of them would make the other depend on a sibling task package for what is
really shared data-format knowledge. It has no torch, environment, backend, or
algorithm dependency — JSON and the filesystem only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def find_motion_manifest(motion_files: Sequence[str]) -> Path | None:
    """Return the manifest sitting next to a clip list, if there is one.

    The manifest is looked for beside the first clip and one directory up, which
    covers ``<root>/csv/clip.csv`` -> ``<root>/manifest.json`` (the shipped
    layout) as well as a manifest placed directly beside the CSVs.
    """
    if not motion_files:
        return None
    first_file = Path(motion_files[0]).resolve()
    for candidate in (
        first_file.parent / "manifest.json",
        first_file.parent.parent / "manifest.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def load_motion_clips(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load the ``clips`` array from a manifest, skipping non-mapping entries."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    clips = payload.get("clips")
    if not isinstance(clips, list):
        return []
    return [dict(item) for item in clips if isinstance(item, Mapping)]


def effective_source_fps(item: Mapping[str, Any]) -> float | None:
    """Return the CSV's effective source FPS from manifest metadata.

    Some generators store the original capture FPS in ``source_fps`` while the
    CSV is a 30 Hz master. Prefer ``(source_frames - 1) / duration_s`` when both
    are present so timing follows the actual CSV frame count.
    """
    source_frames = item.get("source_frames")
    duration = item.get("duration_s")
    if (
        isinstance(source_frames, (int, float))
        and source_frames > 1
        and isinstance(duration, (int, float))
        and duration > 0.0
    ):
        candidate = (float(source_frames) - 1.0) / float(duration)
        if math.isfinite(candidate) and candidate > 0.0:
            return candidate
    fps = item.get("source_fps")
    if isinstance(fps, (int, float)) and math.isfinite(float(fps)) and float(fps) > 0.0:
        return float(fps)
    return None


def motion_source_fps_map(motion_files: Sequence[str]) -> dict[str, float]:
    """Map each clip name to its effective source FPS.

    Returns an empty map when there is no manifest or it cannot be read, so a
    caller falls back to its library-wide ``src_fps`` exactly as before.
    """
    manifest_path = find_motion_manifest(motion_files)
    if manifest_path is None:
        return {}
    try:
        clips = load_motion_clips(manifest_path)
    except (OSError, ValueError, TypeError):
        return {}
    mapping: dict[str, float] = {}
    for item in clips:
        name = item.get("name")
        fps = effective_source_fps(item)
        if isinstance(name, str) and name and fps is not None:
            mapping[name] = fps
    return mapping


__all__ = [
    "effective_source_fps",
    "find_motion_manifest",
    "load_motion_clips",
    "motion_source_fps_map",
]
