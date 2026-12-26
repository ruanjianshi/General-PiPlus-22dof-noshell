#!/usr/bin/env python3
"""Import the SuperMimic / BlinkMimic reference motions into the UniLab library.

Two sibling bundles from the pi_plus deployment repo store already-retargeted
pi_plus trajectories as NPZs with six arrays: ``root_p (N,3)``,
``root_R (N,3,3)``, ``root_v``, ``root_w``, ``q (N,22)``, ``qd (N,22)`` at
50 Hz. No retargeting happens here -- the joints are already pi_plus joint
angles, so this is a format import, not a kinematics conversion.

* ``supermimic_original_ar01_014000`` -- 82 clips: 41 ``original__*`` and 41
  ``mirror__*``. The original set overlaps the 77 ``lafan1_*`` clips we already
  ship (40 of 41), but ours are truncated at 1001 frames while these are the
  full recordings (``walk1_subject1`` is 13066 frames = 261 s). The mirrors are
  genuinely new: ``root_p`` is exactly y-negated (max diff 0.0) and the joints
  differ by up to 2.5 rad. Our ``lafan1_*`` clips also carry no ankle-roll or
  head motion at all; these do.
* ``blinkmimic71_headfix_064000`` -- 71 clips, all new: long kicks, goose
  steps, punches, fight adjustments. This is the high-responsiveness material
  the library was short of.

Three format traps, each verified against the bundle's own contract file:

* ``root_R`` is a **3x3 rotation matrix**, not a quaternion. It is converted to
  a wxyz quaternion and the roundtrip is asserted below 1e-5.
* the joint order is ``r_arm, l_arm, head, r_leg, l_leg`` -- the **same set**
  as UniLab but a different order, so columns are remapped **by name**. The
  order is not guessed: ``supermimic_contract.json`` lists it, and the contract
  anchors ``first_frame_joint_pos`` for every clip. When a contract is present,
  every clip is checked against its anchor and refused on mismatch.
* the mirror clips are named ``mirror__<same>`` as the originals, so a naive
  stem-derived name would collide. The name keeps the family prefix.

Reject-do-not-clamp, in line with the other importers: a clip that breaks a
joint limit on more than ``--max-violating-fraction`` of frames, spikes past
``--max-joint-vel``, fails the contract anchor, or contains non-finite values
is reported and skipped rather than repaired.

Usage:
    python scripts/motion/import_supermimic_motions.py --dry-run
    python scripts/motion/import_supermimic_motions.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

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

SOURCE_ROOT = Path("/home/sunteng/xiaoq/robotfootball/robot-motion-fsm/policy")

# Declared by supermimic_contract.json / blinkmimic_contract.json; both agree.
SOURCE_JOINT_ORDER = (
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
)

# UniLab natural joint order (tasks/supermimic/robot.py).
UNILAB_JOINT_ORDER = (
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
    "head_yaw_joint",
    "head_pitch_joint",
)

SOURCE_FPS = 50.0
MAX_JOINT_VEL = 40.0
MAX_VIOLATING_FRACTION = 0.02
MIN_FRAMES = 40
CONTRACT_ANCHOR_TOL = 1e-3

# The head joints are the one place our URDF and the source disagree, and it is
# our URDF that is stale. ``pi_plus.xml`` takes ``head_pitch`` from GMR's
# simplified ``pi_24dof_1215.xml`` (-0.34 .. 1.57). The robot's own description
# package gives two ranges that both contain it -- ``..._260908.xml`` says
# -1.05 .. 0.994, its URDF/CSV says -1.2217 .. 1.5708 -- and the source bundles
# clamp head_pitch to +-0.70, which is inside both. Every one of the 153 source
# clips stays within +-0.700, so the -0.34 lower bound alone was rejecting 79
# otherwise-perfect clips. The override below is the intersection of the robot
# description's two ranges, which is the conservative choice; joint 0
# (head_yaw) is identical everywhere (-1.39 .. 1.39) and is still validated.
HEAD_PITCH_RANGE = (-1.05, 0.994)
HEAD_JOINTS = ("head_yaw_joint", "head_pitch_joint")

# bundle directory -> (contract filename, output name prefix)
BUNDLES = {
    "supermimic_original_ar01_014000": ("supermimic_contract.json", "sm"),
    "blinkmimic71_headfix_064000": ("blinkmimic_contract.json", "bm"),
}


@dataclass(frozen=True)
class Clip:
    path: Path
    bundle: str
    prefix: str
    index_in_source: int
    name: str


def _discover(root: Path) -> list[Clip]:
    clips: list[Clip] = []
    for bundle, (_contract, prefix) in BUNDLES.items():
        motion_dir = root / bundle / "motions"
        if not motion_dir.is_dir():
            continue
        for path in sorted(motion_dir.glob("*.npz")):
            stem = path.stem
            # mirror__x / original__x differ only by prefix; keep it so the two
            # families never collide on name.
            if stem.startswith("mirror__"):
                family, inner = "mirror", stem[len("mirror__") :]
            elif stem.startswith("original__"):
                family, inner = "original", stem[len("original__") :]
            else:
                family, inner = None, stem
            name = f"{prefix}_{family}__{inner}" if family else f"{prefix}_{inner}"
            clips.append(Clip(path, bundle, prefix, len(clips), name))
    return clips


def _load_contract(root: Path, bundle: str, filename: str) -> dict | None:
    path = root / bundle / filename
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    declared = data.get("joint_names")
    if declared and tuple(declared) != SOURCE_JOINT_ORDER:
        raise SystemExit(
            f"{path}: declared joint order differs from the assumption in this importer; "
            "fix SOURCE_JOINT_ORDER before importing"
        )
    return data


def _index_map() -> list[int]:
    source = {name: i for i, name in enumerate(SOURCE_JOINT_ORDER)}
    return [source[name] for name in UNILAB_JOINT_ORDER]


def _mat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """3x3 rotation matrices (N,3,3) -> unit wxyz quaternions (N,4)."""
    tensor = torch.from_numpy(np.ascontiguousarray(r, dtype=np.float64))
    from unilab.tasks.supermimic.contracts.geometry import mat_to_quat

    quat = mat_to_quat(tensor).cpu().numpy()
    # mat_to_quat returns positive scalar part; keep continuity across frames.
    return _ensure_continuity(quat / np.linalg.norm(quat, axis=1, keepdims=True))


def _limits(model: PiPlusModel) -> tuple[np.ndarray, np.ndarray]:
    """Model limits with the head_pitch lower bound replaced by the robot's own."""
    q_lo = model.q_lo.copy()
    q_hi = model.q_hi.copy()
    if HEAD_JOINTS[1] in UNILAB_JOINT_ORDER:
        index = UNILAB_JOINT_ORDER.index(HEAD_JOINTS[1])
        q_lo[index], q_hi[index] = HEAD_PITCH_RANGE
    return q_lo, q_hi


def _validate(
    joints: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    *,
    max_violating_fraction: float,
    max_joint_vel: float,
    min_frames: int,
) -> list[str]:
    problems: list[str] = []
    if joints.shape[0] < min_frames:
        problems.append(f"too short ({joints.shape[0]} < {min_frames} frames)")
    if not np.isfinite(joints).all():
        problems.append("non-finite values")
        return problems
    over = (joints < q_lo) | (joints > q_hi)
    violating = float(over.any(axis=1).mean())
    if violating > max_violating_fraction:
        worst = float(np.max(np.maximum(q_lo - joints, joints - q_hi)))
        problems.append(
            f"joint limits violated on {violating * 100:.1f}% of frames (worst {worst:.3f} rad)"
        )
    peak = float(np.abs(_gradient(joints, 1.0 / SOURCE_FPS)).max())
    if peak > max_joint_vel:
        problems.append(f"joint velocity {peak:.1f} rad/s > {max_joint_vel}")
    return problems


def _convert(
    clip: Clip,
    model: PiPlusModel,
    index_map: list[int],
    contracts: dict[str, dict | None],
    args: argparse.Namespace,
) -> tuple[dict[str, object] | None, list[str]]:
    try:
        with np.load(clip.path) as data:
            root_p = np.asarray(data["root_p"], dtype=np.float64)
            root_R = np.asarray(data["root_R"], dtype=np.float64)
            joints_raw = np.asarray(data["q"], dtype=np.float64)
    except (OSError, KeyError, ValueError) as exc:
        return None, [str(exc)]

    if root_R.shape[1:] != (3, 3) or joints_raw.shape[1] != len(SOURCE_JOINT_ORDER):
        return None, [f"unexpected shapes root_R{root_R.shape} q{joints_raw.shape}"]
    if root_p.shape[0] != joints_raw.shape[0]:
        return None, [f"root_p {len(root_p)} != q {len(joints_raw)} frames"]

    problems: list[str] = []
    if not (np.isfinite(root_p).all() and np.isfinite(root_R).all()):
        return None, ["non-finite root values"]

    # Contract anchor: refuse a clip whose first frame disagrees with the
    # bundle's recorded first frame -- that would mean the joint order or the
    # file association is wrong.
    contract = contracts.get(clip.bundle)
    if contract:
        key = clip.path.stem
        entry = contract.get("motions", {}).get(key)
        anchor = entry.get("first_frame_joint_pos") if entry else None
        if anchor is not None:
            anchor_arr = np.asarray(anchor, dtype=np.float64)
            diff = float(np.abs(anchor_arr - joints_raw[0]).max())
            if diff > CONTRACT_ANCHOR_TOL:
                problems.append(f"contract anchor mismatch (max |d|={diff:.4f})")

    joints = joints_raw[:, index_map]
    q_lo, q_hi = _limits(model)
    problems += _validate(
        joints,
        q_lo,
        q_hi,
        max_violating_fraction=args.max_violating_fraction,
        max_joint_vel=args.max_joint_vel,
        min_frames=args.min_frames,
    )
    if problems:
        return None, problems

    quat = _mat_to_quat_wxyz(root_R)
    if args.check_roundtrip:
        from unilab.tasks.supermimic.contracts.geometry import quat_to_mat

        roundtrip = quat_to_mat(torch.from_numpy(quat)).cpu().numpy()
        err = float(np.abs(roundtrip - root_R).max())
        if err > 1e-5:
            return None, [f"rotation matrix roundtrip error {err:.2e}"]

    # Floor placement: measured lowest body point, never a blanket offset.
    lowest = model.lowest_body_z(root_p, quat, joints)
    dz = np.maximum(0.0, -lowest)
    corrected = root_p.copy()
    corrected[:, 2] += dz

    if abs(SOURCE_FPS - 30.0) > 1e-3:
        root_30, quat_30, joints_30 = _resample_trajectory(
            corrected, quat, joints, src_fps=SOURCE_FPS, dst_fps=30.0
        )
    else:
        root_30, quat_30, joints_30 = corrected, quat, joints

    root_50, quat_50, joints_50 = _resample_trajectory(
        root_30, quat_30, joints_30, src_fps=30.0, dst_fps=OUTPUT_FPS
    )
    extras = {
        "source": str(clip.path),
        "source_project": clip.bundle,
        "ground_correction": "floor clamp to measured lowest body point",
        "max_root_z_correction_m": float(dz.max()),
        "joint_clamp_max_rad": 0.0,
        "head_pitch_limit_override": list(HEAD_PITCH_RANGE),
        "source_fps": SOURCE_FPS,
        "source_root_rotation": "3x3 matrix converted to wxyz quaternion",
    }
    if args.dry_run:
        yaw = np.unwrap(np.arctan2(*_yaw_terms(quat)))
        return {
            "name": clip.name,
            "source_frames": int(corrected.shape[0]),
            "source_fps": 30.0,
            "output_frames": int(root_50.shape[0]),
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
        root_30,
        quat_30,
        joints_30,
        root_50,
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
    original = [str(item["name"]) for item in manifest.get("clips", [])]
    added = 0
    for entry in entries:
        name = str(entry["name"])
        if name not in existing:
            existing[name] = entry
            added += 1
    tail = sorted(n for n in existing if n not in set(original))
    manifest["clips"] = [existing[n] for n in original + tail]
    extra = dict(manifest.get("extra_sources", {}))
    extra["supermimic"] = (
        "Supermimic-AR01-014000 reference motions (41 original + 41 mirror, full length)"
    )
    extra["blinkmimic"] = "BlinkMimic-71 (long kicks, goose step, punches)"
    manifest["extra_sources"] = extra
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"manifest: +{added} -> {len(manifest['clips'])} clips")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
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
    parser.add_argument("--only-bundle", default=None, help="comma-separated bundle names")
    parser.add_argument("--only", default=None, help="comma-separated clip names")
    parser.add_argument("--max-violating-fraction", type=float, default=MAX_VIOLATING_FRACTION)
    parser.add_argument("--max-joint-vel", type=float, default=MAX_JOINT_VEL)
    parser.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    parser.add_argument(
        "--no-check-roundtrip",
        dest="check_roundtrip",
        action="store_false",
        help="skip the matrix->quaternion->matrix assertion (it is cheap; leave it on)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run == args.write:
        parser.error("pass exactly one of --dry-run or --write")

    args.csv_dir = args.out_library / "csv"
    args.npz_dir = args.out_library / "npz"
    if not args.source_root.is_dir():
        raise SystemExit(f"source root not found: {args.source_root}")
    model = PiPlusModel(args.model_file)
    index_map = _index_map()
    contracts = {
        bundle: _load_contract(args.source_root, bundle, filename)
        for bundle, (filename, _prefix) in BUNDLES.items()
    }

    selected_bundles = (
        {s.strip() for s in args.only_bundle.split(",")} if args.only_bundle else None
    )
    selected = {s.strip() for s in args.only.split(",")} if args.only else None
    clips = _discover(args.source_root)
    if selected_bundles:
        clips = [c for c in clips if c.bundle in selected_bundles]
    if selected:
        clips = [c for c in clips if c.name in selected]

    accepted: list[dict[str, object]] = []
    rejected: list[tuple[str, list[str]]] = []
    skipped: list[str] = []
    for index, clip in enumerate(clips, start=1):
        if (args.csv_dir / f"{clip.name}.csv").exists():
            skipped.append(clip.name)
            continue
        entry, problems = _convert(clip, model, index_map, contracts, args)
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
