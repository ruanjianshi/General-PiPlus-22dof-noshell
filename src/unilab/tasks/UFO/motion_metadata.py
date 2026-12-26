"""Read and audit PiPlus reference-motion manifest metadata."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def find_motion_manifest(motion_files: Sequence[str]) -> Path | None:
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


def motion_source_group(name: str, item: Mapping[str, Any] | None = None) -> str:
    """Bucket a clip by the importer that produced it.

    Shared by the audit tool and the sampling weights so the two cannot drift.
    The manifest's ``source_project`` is authoritative when present; the name
    prefixes are only a fallback, because ``bm_`` is claimed by both the old
    beyondmimic clips and the blinkmimic import.
    """
    project = str((item or {}).get("source_project") or "")
    if project.startswith("supermimic"):
        return "supermimic"
    if project.startswith("blinkmimic"):
        return "blinkmimic"
    if project.startswith("pi_plus_style_library"):
        return "style_library"
    if name.startswith("sm_"):
        return "supermimic"
    if name.startswith("lafan1_"):
        return "lafan1"
    if name.startswith("xt_"):
        return "gmr_extra"
    if name.startswith("zh_"):
        return "zh"
    if name.startswith("sl_"):
        return "style_library"
    if name.startswith("bm_"):
        return "beyondmimic_old"
    return "other"


def motion_clip_weight_map(
    motion_files: Sequence[str],
    weight_by_group: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Per-clip reset-sampling weights, keyed by clip stem.

    ``weight_by_group`` maps a source group (see :func:`motion_source_group`)
    to a multiplier. Groups absent from the mapping keep weight 1.0, so an
    empty mapping reproduces uniform clip sampling exactly.
    """
    if not weight_by_group:
        return {}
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
        if not isinstance(name, str) or not name:
            continue
        group = motion_source_group(name, item)
        mapping[name] = float(weight_by_group.get(group, 1.0))
    return mapping


def audit_motion_library(
    manifest_path: str | Path,
    *,
    motion_files: Sequence[str] | None = None,
    max_episode_steps: int = 500,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    clips = load_motion_clips(manifest_path)
    names: list[str] = []
    durations: list[float] = []
    output_frames: list[int] = []
    declared_fps: list[float] = []
    effective_fps: list[float] = []
    declared_effective_mismatch: list[dict[str, Any]] = []
    frame_formula_mismatch: list[dict[str, Any]] = []
    missing_fields: dict[str, list[str]] = {}
    joint_clamp_max = 0.0
    joint_clamped: list[str] = []
    root_correction_max = 0.0
    root_corrected: list[str] = []
    missing_project: list[str] = []
    source_projects: Counter[str] = Counter()
    required_fields = (
        "name",
        "source_frames",
        "source_fps",
        "output_frames",
        "duration_s",
    )

    for item in clips:
        name = str(item.get("name", "<missing>"))
        names.append(name)
        for field in required_fields:
            if field not in item or item[field] is None:
                missing_fields.setdefault(field, []).append(name)
        if not item.get("source_project"):
            missing_project.append(name)
        source_projects[str(item.get("source_project") or "<missing>")] += 1
        source_frames = item.get("source_frames")
        duration = item.get("duration_s")
        out_frames = item.get("output_frames")
        raw_fps = item.get("source_fps")
        eff_fps = effective_source_fps(item)
        if isinstance(duration, (int, float)) and duration > 0:
            durations.append(float(duration))
        if isinstance(out_frames, (int, float)):
            output_frames.append(int(out_frames))
        if isinstance(raw_fps, (int, float)) and raw_fps > 0:
            declared_fps.append(float(raw_fps))
        if eff_fps is not None:
            effective_fps.append(eff_fps)
            if (
                isinstance(raw_fps, (int, float))
                and raw_fps > 0
                and abs(float(raw_fps) - eff_fps) / eff_fps > 0.01
            ):
                declared_effective_mismatch.append(
                    {"name": name, "declared_source_fps": float(raw_fps), "effective_csv_fps": eff_fps}
                )
        if (
            isinstance(source_frames, (int, float))
            and source_frames > 1
            and eff_fps is not None
            and isinstance(out_frames, (int, float))
        ):
            expected = math.floor(((float(source_frames) - 1.0) / eff_fps) / 0.02) + 1
            if abs(expected - int(out_frames)) > 1:
                frame_formula_mismatch.append(
                    {
                        "name": name,
                        "output_frames": int(out_frames),
                        "computed_50hz_frames": expected,
                    }
                )
        clamp = item.get("joint_clamp_max_rad")
        if isinstance(clamp, (int, float)) and float(clamp) > 0:
            joint_clamped.append(name)
            joint_clamp_max = max(joint_clamp_max, float(clamp))
        correction = item.get("max_root_z_correction_m")
        if isinstance(correction, (int, float)) and float(correction) > 0.01:
            root_corrected.append(name)
            root_correction_max = max(root_correction_max, float(correction))

    long_clips = [n for n, f in zip(names, output_frames) if f > max_episode_steps]
    short_clips = [n for n, f in zip(names, output_frames) if f <= max_episode_steps]
    freeze_steps = sum(max(0, max_episode_steps - f) for f in output_frames if f <= max_episode_steps)
    config_files = list(motion_files or [])
    config_names = [Path(p).stem for p in config_files]
    config_only = sorted(set(config_names) - set(names))
    manifest_only = sorted(set(names) - set(config_names))
    duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)

    def _stats(values: list[float | int]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "min": None, "median": None, "max": None}
        ordered = sorted(values)
        return {
            "count": len(ordered),
            "min": ordered[0],
            "median": ordered[len(ordered) // 2],
            "max": ordered[-1],
        }

    return {
        "manifest": str(manifest_path),
        "num_clips": len(clips),
        "num_config_files": len(config_files),
        "config_only": config_only,
        "manifest_only": manifest_only,
        "duplicate_names": duplicate_names,
        "missing_fields": missing_fields,
        "missing_source_project_count": len(missing_project),
        "missing_source_project": missing_project,
        "source_projects": dict(source_projects.most_common()),
        "declared_source_fps": _stats(declared_fps),
        "effective_source_fps": _stats(effective_fps),
        "declared_vs_effective_fps_mismatch_count": len(declared_effective_mismatch),
        "declared_vs_effective_fps_mismatch": declared_effective_mismatch,
        "duration_s": _stats(durations),
        "output_frames": _stats(output_frames),
        "output_frames_formula_mismatch_count": len(frame_formula_mismatch),
        "output_frames_formula_mismatch": frame_formula_mismatch,
        "max_episode_steps": int(max_episode_steps),
        "long_clip_count": len(long_clips),
        "short_clip_count": len(short_clips),
        "short_clip_freeze_steps": int(freeze_steps),
        "long_clips_sample": long_clips[:20],
        "joint_clamped_count": len(joint_clamped),
        "joint_clamp_max_rad": joint_clamp_max,
        "root_corrected_count": len(root_corrected),
        "max_root_z_correction_m": root_correction_max,
    }
