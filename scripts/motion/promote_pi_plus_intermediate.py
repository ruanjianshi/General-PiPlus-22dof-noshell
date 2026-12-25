#!/usr/bin/env python3
"""Promote 20-joint pi_plus intermediate motions to the standard 22-joint library layout.

Some local pi_plus motions exist only as 20-joint, 24-body intermediates: the two
head joints and the two head bodies are missing because the source pipeline
(Isaac Lab articulation order) does not carry head motion. SuperMimic's
``MotionLib`` and the ``npz/<clip>.npz`` schema both expect 22 joints and 26
world-inclusive bodies, so such files cannot be dropped into the library as-is.

This script takes those intermediates, appends ``head_yaw_joint`` /
``head_pitch_joint`` at 0, re-run forward kinematics on the pi_plus MJCF to
produce the 26-body arrays, and writes both library outputs:

* ``csv/<clip>.csv`` — 30 Hz, 29 columns (root pos xyz + quat xyzw + 22 joints)
* ``npz/<clip>.npz`` — 50 Hz UniLab MotionLoader schema

Joint values are asserted to already lie inside the MJCF limits; this is a
layout promotion, not a retarget, so a limit violation is an error rather than
something to clamp away.

Usage:
    uv run scripts/motion/promote_pi_plus_intermediate.py --dry-run
    uv run scripts/motion/promote_pi_plus_intermediate.py --write
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from beyondmimic_pi_plus_to_reference import (
    CONTROL_DT,
    OUTPUT_FPS,
    OUTPUT_JOINT_ORDER,
    SOURCE_FPS,
    PiPlusModel,
    _gradient,
    _resample_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "src" / "unilab" / "assets" / "motions" / "pi_plus"
DEFAULT_MODEL_FILE = REPO_ROOT / "src" / "unilab" / "assets" / "robots" / "pi_plus" / "pi_plus.xml"

# Intermediate file -> output clip name. Each entry documents where the motion
# came from so the manifest can carry provenance.
SOURCES = {
    # Verified postures: getup_prone/supine end standing; the fall window is the
    # full stand -> prone -> stand cycle, not a fall-only clip.
    "prone.npz": ("bm_getup_prone", "fallAndGetUp2_subject2 window [6290,6476]: prone -> stand"),
    "supine.npz": ("bm_getup_supine", "fallAndGetUp2_subject2 window [1975,2281]: supine -> stand"),
    "fall.npz": ("bm_fall_and_recover", "fallAndGetUp2_subject2 window [1740,2281]: stand -> prone -> stand"),
}

BASE_JOINTS = 20
HEAD_JOINTS = OUTPUT_JOINT_ORDER[BASE_JOINTS:]


def _load_intermediate(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    joint_names = [str(name) for name in data["joint_names"]]
    if len(joint_names) != BASE_JOINTS:
        raise ValueError(f"{path.name}: expected {BASE_JOINTS} joint names, got {len(joint_names)}")
    if any(name in HEAD_JOINTS for name in joint_names):
        raise ValueError(f"{path.name}: intermediate already carries head joints")

    # Reorder from the stored (Isaac Lab) order into the natural UniLab order.
    order = [joint_names.index(name) for name in OUTPUT_JOINT_ORDER[:BASE_JOINTS]]
    joints = np.asarray(data["joint_pos"], dtype=np.float64)[:, order]

    body_pos = np.asarray(data["body_pos_w"], dtype=np.float64)
    if body_pos.shape[1] != 24:
        raise ValueError(f"{path.name}: expected 24 bodies, got {body_pos.shape[1]}")

    root_pos = body_pos[:, 1, :]
    root_quat_wxyz = np.asarray(data["body_quat_w"], dtype=np.float64)[:, 1, :]
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    return root_pos, root_quat_wxyz, joints, joint_names


def _assert_within_limits(
    name: str, joints: np.ndarray, model: PiPlusModel, tolerance: float = 1e-3
) -> None:
    full = np.zeros((joints.shape[0], len(OUTPUT_JOINT_ORDER)))
    full[:, :BASE_JOINTS] = joints
    low = model.q_lo[None, :]
    high = model.q_hi[None, :]
    bad = (full < low - tolerance) | (full > high + tolerance)
    if bad.any():
        frame, joint = np.argwhere(bad)[0]
        raise ValueError(
            f"{name}: joint {OUTPUT_JOINT_ORDER[joint]} = {full[frame, joint]:.4f} rad is outside "
            f"[{model.q_lo[joint]:.3f}, {model.q_hi[joint]:.3f}] at frame {frame}"
        )


def _build_outputs(path: Path, model: PiPlusModel) -> dict[str, object]:
    if path.name not in SOURCES:
        raise KeyError(f"no output clip name registered for {path.name}")
    clip_name, note = SOURCES[path.name]

    root_pos, root_quat, joints, _ = _load_intermediate(path)
    _assert_within_limits(path.name, joints, model)

    # Head joints stay at zero, matching the existing bm_* clips.
    joints_22 = np.zeros((joints.shape[0], len(OUTPUT_JOINT_ORDER)))
    joints_22[:, :BASE_JOINTS] = joints

    source_fps = float(np.asarray(np.load(path, allow_pickle=True)["fps"]).reshape(-1)[0])
    if math.isclose(source_fps, OUTPUT_FPS):
        # Already 50 Hz (the local intermediates are): keep the frames verbatim so
        # nothing is interpolated away.
        root_pos_50, root_quat_50, joints_50 = root_pos, root_quat, joints_22
    elif math.isclose(source_fps, SOURCE_FPS):
        root_pos_50, root_quat_50, joints_50 = _resample_trajectory(
            root_pos, root_quat, joints_22, src_fps=SOURCE_FPS, dst_fps=OUTPUT_FPS
        )
    else:
        raise ValueError(f"{path.name}: unsupported source fps {source_fps}")
    joint_vel_50 = _gradient(joints_50, CONTROL_DT)
    body_pos, body_quat, body_lin_vel, body_ang_vel = model.body_arrays(
        root_pos_50, root_quat_50, joints_50
    )
    return {
        "name": clip_name,
        "note": note,
        "source_fps": source_fps,
        "root_pos_30": root_pos,
        "root_quat_30": root_quat,
        "joints_30": joints_22,
        "joints_50": joints_50,
        "joint_vel_50": joint_vel_50,
        "body_pos": body_pos,
        "body_quat": body_quat,
        "body_lin_vel": body_lin_vel,
        "body_ang_vel": body_ang_vel,
    }


def _write(outputs: dict[str, object], out_dir: Path) -> dict[str, object]:
    clip_name = str(outputs["name"])
    source_fps = float(outputs["source_fps"])
    csv_dir = out_dir / "csv"
    npz_dir = out_dir / "npz"
    csv_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    root_pos_30 = np.asarray(outputs["root_pos_30"])
    root_quat_30 = np.asarray(outputs["root_quat_30"])
    joints_30 = np.asarray(outputs["joints_30"])
    quat_xyzw = root_quat_30[:, [1, 2, 3, 0]]
    np.savetxt(
        csv_dir / f"{clip_name}.csv",
        np.column_stack((root_pos_30, quat_xyzw, joints_30)),
        delimiter=",",
        fmt="%.9g",
    )
    np.savez_compressed(
        npz_dir / f"{clip_name}.npz",
        fps=np.array([OUTPUT_FPS], dtype=np.int32),
        joint_pos=np.asarray(outputs["joints_50"], dtype=np.float32),
        joint_vel=np.asarray(outputs["joint_vel_50"], dtype=np.float32),
        body_pos_w=np.asarray(outputs["body_pos"], dtype=np.float32),
        body_quat_w=np.asarray(outputs["body_quat"], dtype=np.float32),
        body_lin_vel_w=np.asarray(outputs["body_lin_vel"], dtype=np.float32),
        body_ang_vel_w=np.asarray(outputs["body_ang_vel"], dtype=np.float32),
    )

    yaw = np.unwrap(
        np.arctan2(
            2.0 * (root_quat_30[:, 0] * root_quat_30[:, 3] + root_quat_30[:, 1] * root_quat_30[:, 2]),
            1.0 - 2.0 * (root_quat_30[:, 2] ** 2 + root_quat_30[:, 3] ** 2),
        )
    )
    return {
        "name": clip_name,
        "csv": f"csv/{clip_name}.csv",
        "npz": f"npz/{clip_name}.npz",
        "source_frames": int(root_pos_30.shape[0]),
        "source_fps": source_fps,
        "output_frames": int(np.asarray(outputs["joints_50"]).shape[0]),
        "output_fps": float(OUTPUT_FPS),
        "duration_s": float((root_pos_30.shape[0] - 1) / source_fps),
        "root_displacement_m": float(
            np.linalg.norm(root_pos_30[-1, :2] - root_pos_30[0, :2])
        ),
        "root_yaw_change_deg": float(np.rad2deg(yaw[-1] - yaw[0])),
        "root_z_min_m": float(root_pos_30[:, 2].min()),
        "root_z_max_m": float(root_pos_30[:, 2].max()),
        "joint_vel_abs_max": float(np.abs(np.asarray(outputs["joint_vel_50"])).max()),
        "source_project": "local_pi_plus_intermediate",
        "source": str(outputs["note"]),
        "ground_correction": "none (source already in pi_plus world frame)",
        "joint_clamp_max_rad": 0.0,
    }


def _update_manifest(out_dir: Path, entries: list[dict[str, object]]) -> None:
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = [clip for clip in manifest["clips"] if clip["name"] not in {e["name"] for e in entries}]
    clips.extend(entries)
    clips.sort(key=lambda clip: clip["name"])
    manifest["clips"] = clips
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--write", action="store_true", help="write outputs and update manifest")
    parser.add_argument("--dry-run", action="store_true", help="validate only")
    parser.add_argument("--clips", nargs="*", default=None, help="subset of intermediate filenames")
    args = parser.parse_args(argv)
    if not args.write and not args.dry_run:
        parser.error("pass --dry-run to validate or --write to produce the library files")

    model = PiPlusModel(args.model_file.expanduser().resolve())
    targets = [
        path
        for path in sorted(args.dir.glob("*.npz"))
        if path.name in SOURCES and (args.clips is None or path.name in args.clips)
    ]
    if not targets:
        raise FileNotFoundError(f"no promotable intermediates in {args.dir}")

    entries = []
    for path in targets:
        outputs = _build_outputs(path, model)
        summary = {
            "clip": outputs["name"],
            "source": path.name,
            "frames_30": int(np.asarray(outputs["joints_30"]).shape[0]),
            "frames_50": int(np.asarray(outputs["joints_50"]).shape[0]),
            "joints": int(np.asarray(outputs["joints_30"]).shape[1]),
            "bodies": int(np.asarray(outputs["body_pos"]).shape[1]),
        }
        print(json.dumps(summary, ensure_ascii=False))
        if args.write:
            entries.append(_write(outputs, args.dir))

    if args.write:
        _update_manifest(args.dir, entries)
        print(f"wrote {len(entries)} clip(s) and updated manifest")
    else:
        print(f"dry-run OK for {len(targets)} clip(s); nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
