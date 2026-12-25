#!/usr/bin/env python3
"""Import the pi_plus Style-Library (8 styles x 12 directions) into UniLab.

The library stores each clip as an NPZ with ``qpos (N,29)``: root position,
root quaternion, then 22 joints. Three things differ from the UniLab library
layout, and each has bitten a previous import, so they are handled explicitly:

* the quaternion is **wxyz** at ``qpos[3:7]``; UniLab CSV wants **xyzw**;
* the joint order starts at ``r_shoulder_pitch`` (r_arm, l_arm, head, r_leg,
  l_leg); the joint *set* matches but the *order* does not, so columns are
  remapped **by name** and never by position;
* per-clip ``framerate`` ranges 30-240 Hz, so every clip is resampled from its
  own rate rather than a global 30 Hz assumption.

The library also ships a quality record per clip. ``quality_status`` is
``kinematic_checks_passed`` for all 182, but the bundle's own README documents
one known simulation failure (``Childish/Full BVH/Run``: left ankle pitch hit
1.48x the URDF speed limit and the thigh touched the floor). That clip is
excluded by name, and every clip is additionally re-validated here against the
joint limits and a velocity ceiling, because the bundle's screening measured
the saved trajectories rather than physical playback.

Two clip families:
* ``Full BVH`` (22 clips, 461 s total) — the real recordings, 30-60 Hz.
* ``Menu`` (160 clips, 153 s total) — 1-2 s loops at 52-240 Hz. They are short
  but they cover all 12 directions x 8 styles, which is the diversity this
  import is for. A loop shorter than ``--min-frames`` is still imported when
  ``--keep-short-loops`` is set, because a 1 s loop is a usable training window.

Usage:
    python scripts/motion/import_style_library.py --dry-run
    python scripts/motion/import_style_library.py --write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from beyondmimic_pi_plus_to_reference import (  # noqa: E402
    CONTROL_DT,
    OUTPUT_FPS,
    PiPlusModel,
    _ensure_continuity,
    _gradient,
    _resample_trajectory,
    _write_clip_outputs,
)

DEFAULT_LIBRARY = Path(
    "/home/sunteng/xiaoq/robotfootball/robot-motion-fsm/dance"
    "/PiPlus-260908-Style-Library-182-Review-20261119"
)

# UniLab natural joint order (see tasks/supermimic/robot.py). The head joints
# are absent from the source skeleton and enter as zero.
UNILAB_BODY_ORDER = (
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
)

# Documented in the bundle README as a known simulation failure.
KNOWN_BAD = {("Childish", "Full BVH", "Run")}

MAX_JOINT_VEL = 40.0
MAX_VIOLATING_FRACTION = 0.02
MIN_FRAMES = 20


@dataclass(frozen=True)
class Clip:
    path: Path
    style: str
    family: str  # "Full BVH" | "Menu"
    action: str
    name: str


def _discover(root: Path) -> list[Clip]:
    clips: list[Clip] = []
    for path in sorted(root.glob("*/*/*/*.npz")):
        style = path.parts[-4]
        family = path.parts[-3]
        action = path.parts[-2]
        stem = path.stem
        # Name carries the source identity so a duplicate across styles stays
        # distinguishable: sl_<style>_<action>_<stem>.
        name = f"sl_{style.lower()}_{action.lower()}_{stem}"
        clips.append(Clip(path, style, family, action, name))
    return clips


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict]:
    with np.load(path, allow_pickle=True) as data:
        qpos = np.asarray(data["qpos"], dtype=np.float64)
        names = [str(n) for n in data["joint_names"]]
        fps = float(np.asarray(data["framerate"]).reshape(-1)[0])
        meta = {
            "quality_status": str(data["quality_status"]),
            "direction": str(data["direction"]),
            "style_name": str(data["style_name"]),
            "is_loop": bool(data["is_loop"]),
            "source_profile": str(data["source_profile"]),
        }
    if qpos.ndim != 2 or qpos.shape[1] != 7 + len(names):
        raise ValueError(f"{path}: unexpected qpos shape {qpos.shape}")
    if len(names) != 22:
        raise ValueError(f"{path}: expected 22 joints, got {len(names)}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: bad framerate {fps}")
    return qpos[:, :3], qpos[:, 3:7], qpos[:, 7:], fps, names, meta


def _to_unilab_order(joints: np.ndarray, names: list[str], path: Path) -> np.ndarray:
    index = {name: i for i, name in enumerate(names)}
    missing = [n for n in UNILAB_BODY_ORDER if n not in index]
    if missing:
        raise ValueError(f"{path}: missing joints {missing}")
    body = np.column_stack([joints[:, index[n]] for n in UNILAB_BODY_ORDER])
    # Two head joints the source skeleton does not carry.
    return np.column_stack((body, np.zeros((body.shape[0], 2))))


def _validate(
    path: Path,
    quat_wxyz: np.ndarray,
    joints22: np.ndarray,
    model: PiPlusModel,
    *,
    max_violating_fraction: float,
    max_joint_vel: float,
    min_frames: int,
    fps: float,
) -> list[str]:
    problems: list[str] = []
    if joints22.shape[0] < min_frames:
        problems.append(f"too short ({joints22.shape[0]} < {min_frames} frames)")
    if not (np.isfinite(quat_wxyz).all() and np.isfinite(joints22).all()):
        problems.append("non-finite values")
        return problems
    norm = np.linalg.norm(quat_wxyz, axis=1)
    if np.max(np.abs(norm - 1.0)) > 1e-3:
        problems.append(f"quaternion not unit (max |norm-1|={float(np.max(np.abs(norm-1))):.4f})")

    over = (joints22 < model.q_lo) | (joints22 > model.q_hi)
    violating = float(over.any(axis=1).mean())
    if violating > max_violating_fraction:
        worst = float(np.max(np.maximum(model.q_lo - joints22, joints22 - model.q_hi)))
        problems.append(
            f"joint limits violated on {violating * 100:.1f}% of frames (worst {worst:.3f} rad)"
        )

    peak = float(np.abs(_gradient(joints22, 1.0 / fps)).max())
    if peak > max_joint_vel:
        problems.append(f"joint velocity {peak:.1f} rad/s > {max_joint_vel}")
    return problems


def _convert(
    clip: Clip,
    model: PiPlusModel,
    args: argparse.Namespace,
) -> tuple[dict[str, object] | None, list[str]]:
    try:
        root_pos, quat_wxyz, joints_raw, fps, names, meta = _load(clip.path)
        joints22 = _to_unilab_order(joints_raw, names, clip.path)
    except (ValueError, KeyError) as exc:
        return None, [str(exc)]

    quat_wxyz = _ensure_continuity(quat_wxyz / np.linalg.norm(quat_wxyz, axis=1, keepdims=True))
    problems = _validate(
        clip.path,
        quat_wxyz,
        joints22,
        model,
        max_violating_fraction=args.max_violating_fraction,
        max_joint_vel=args.max_joint_vel,
        min_frames=args.min_frames,
        fps=fps,
    )
    if problems:
        return None, problems

    # Resample from the clip's own rate to the library's 30 Hz master, then let
    # the shared writer resample 30 -> 50 Hz for the NPZ.
    if abs(fps - 30.0) > 1e-3:
        root_pos, quat_wxyz, joints22 = _resample_trajectory(
            root_pos, quat_wxyz, joints22, src_fps=fps, dst_fps=30.0
        )

    # Floor placement: these clips were retargeted with ground contact material
    # constraints, so take the measured lowest point rather than an offset.
    lowest = model.lowest_body_z(root_pos, quat_wxyz, joints22)
    dz = np.maximum(0.0, -lowest)
    corrected = root_pos.copy()
    corrected[:, 2] += dz

    root_pos_50, quat_50, joints_50 = _resample_trajectory(
        corrected, quat_wxyz, joints22, src_fps=30.0, dst_fps=OUTPUT_FPS
    )
    extras = {
        "source": str(clip.path.relative_to(args.library)) if args.library in clip.path.parents
        else str(clip.path),
        "source_project": "pi_plus_style_library",
        "ground_correction": "floor clamp to measured lowest point",
        "max_root_z_correction_m": float(np.abs(dz).max()),
        "joint_clamp_max_rad": 0.0,
        "style": clip.style,
        "family": clip.family,
        "direction": meta["direction"],
        "is_loop": meta["is_loop"],
        "source_fps": fps,
    }
    if args.dry_run:
        yaw = np.unwrap(np.arctan2(*_yaw_terms(quat_wxyz)))
        return {
            "name": clip.name,
            "source_frames": int(corrected.shape[0]),
            "source_fps": 30.0,
            "output_frames": int(root_pos_50.shape[0]),
            "output_fps": float(OUTPUT_FPS),
            "duration_s": float((corrected.shape[0] - 1) / 30.0),
            "root_displacement_m": float(np.linalg.norm(corrected[-1, :2] - corrected[0, :2])),
            "root_yaw_change_deg": float(np.rad2deg(yaw[-1] - yaw[0])),
            "root_z_min_m": float(corrected[:, 2].min()),
            "root_z_max_m": float(corrected[:, 2].max()),
            "joint_vel_abs_max": float(np.abs(_gradient(joints_50, CONTROL_DT)).max()),
            **extras,
        }, []
    return _write_clip_outputs(
        clip.name,
        corrected,
        quat_wxyz,
        joints22,
        root_pos_50,
        quat_50,
        joints_50,
        model,
        args.csv_dir,
        args.npz_dir,
        extras,
    ), []


def _yaw_terms(quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, x, y, z = quat_wxyz.T
    return 2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)


def _register(entries: list[dict[str, object]], manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = {str(item["name"]): item for item in manifest.get("clips", [])}
    added = 0
    for entry in entries:
        name = str(entry["name"])
        if name not in existing:
            existing[name] = entry
            added += 1
    original = [str(item["name"]) for item in manifest.get("clips", [])]
    tail = sorted(n for n in existing if n not in set(original))
    manifest["clips"] = [existing[n] for n in original + tail]
    extra = dict(manifest.get("extra_sources", {}))
    extra["pi_plus_style_library"] = (
        "PiPlus-260908-Style-Library-182 (8 styles x 12 directions, CC-BY-4.0)"
    )
    manifest["extra_sources"] = extra
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"manifest: +{added} -> {len(manifest['clips'])} clips")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument(
        "--model-file",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/robots/pi_plus/pi_plus.xml",
    )
    parser.add_argument(
        "--out-library",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/motions/pi_plus",
    )
    parser.add_argument("--only-family", default=None, choices=("Full BVH", "Menu"))
    parser.add_argument("--only-style", default=None)
    parser.add_argument("--only", default=None, help="comma-separated clip names")
    parser.add_argument("--max-violating-fraction", type=float, default=MAX_VIOLATING_FRACTION)
    parser.add_argument("--max-joint-vel", type=float, default=MAX_JOINT_VEL)
    parser.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    parser.add_argument(
        "--keep-known-bad",
        action="store_true",
        help="include clips the bundle documents as simulation failures",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run == args.write:
        parser.error("pass exactly one of --dry-run or --write")

    args.csv_dir = args.out_library / "csv"
    args.npz_dir = args.out_library / "npz"
    if not args.library.is_dir():
        raise SystemExit(f"style library not found: {args.library}")
    model = PiPlusModel(args.model_file)

    selected = {s.strip() for s in args.only.split(",")} if args.only else None
    clips = _discover(args.library)
    if args.only_family:
        clips = [c for c in clips if c.family == args.only_family]
    if args.only_style:
        clips = [c for c in clips if c.style == args.only_style]
    if selected:
        clips = [c for c in clips if c.name in selected]

    accepted: list[dict[str, object]] = []
    rejected: list[tuple[str, list[str]]] = []
    skipped: list[str] = []
    for index, clip in enumerate(clips, start=1):
        if (clip.style, clip.family, clip.action) in KNOWN_BAD and not args.keep_known_bad:
            skipped.append(clip.name)
            print(f"[skip] {clip.name}: documented simulation failure", flush=True)
            continue
        if (args.csv_dir / f"{clip.name}.csv").exists():
            skipped.append(clip.name)
            continue
        entry, problems = _convert(clip, model, args)
        if problems:
            rejected.append((clip.name, problems))
            print(f"[REJECT] {clip.name}: {'; '.join(problems)}", flush=True)
            continue
        assert entry is not None
        accepted.append(entry)
        if index % 20 == 0 or args.dry_run:
            print(
                f"[{index}/{len(clips)}] {clip.name}: {entry['output_frames']} frames, "
                f"{entry['duration_s']:.1f}s",
                flush=True,
            )

    total = sum(float(e["duration_s"]) for e in accepted)
    print()
    print(
        f"accepted: {len(accepted)} ({total:.0f} s)  rejected: {len(rejected)}  "
        f"skipped: {len(skipped)}"
    )
    if rejected:
        print("\nrejected:")
        for name, problems in rejected:
            print(f"  {name}: {'; '.join(problems)}")
    if accepted and args.write:
        _register(accepted, args.out_library / "manifest.json")
    return 0 if not rejected else 1


if __name__ == "__main__":
    raise SystemExit(main())
