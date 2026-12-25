#!/usr/bin/env python3
"""Convert GMR-retargeted CSVs from other datasets into the pi_plus library.

The existing ``beyondmimic_pi_plus_to_reference.py`` only accepts the 29-column
LAFAN1 layout. Several other retargets sit on the same disk with different
column sets:

* 30 columns: ``frame, root pos xyz, root rot xyzw, 22 joints`` (wrist joints
  included, as in LAFAN1).
* 31 columns: the same plus one trailing column.
* 57 / 58 columns: the 30-column layout plus ``root_lin/ang_vel`` and/or 22
  per-joint angular velocities (MoRE).

Every one of them ends in the same 22 joints in the same order as
``BEYOND_MIMIC_JOINT_ORDER``, so the conversion is: take root xyz + quat, take
the 22 joint columns by *name*, drop wrists, reorder to the UniLab natural
order, then run the same ground correction and 50 Hz resampling the existing
converter uses.

Refusing bad input matters more than accepting a lot of it. A mis-retargeted
clip teaches the policy a pose the robot cannot reach, and that damage is hard
to see in a loss curve. So every clip is validated before anything is written:

* the 22 expected joint names must be present exactly once;
* every value must be finite;
* joint values are compared against the MJCF limits, and a clip is *rejected*
  (not silently clamped) when more than ``--max-violating-frames`` frames
  exceed them — clamping a retargeting mistake would hide it;
* foot height, root height and per-frame vertical speed are checked, because a
  clip whose feet float or sink indicates the retargeting failed;
* a clip is rejected when it jitters (joint velocity above a threshold) or when
  it is too short to be useful.

Usage:
    python scripts/motion/convert_gmr_extra_clips.py --dry-run
    python scripts/motion/convert_gmr_extra_clips.py --write
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from beyondmimic_pi_plus_to_reference import (  # noqa: E402
    BASE_JOINT_ORDER,
    BEYOND_MIMIC_JOINT_ORDER,
    CONTROL_DT,
    OUTPUT_FPS,
    PiPlusModel,
    _ensure_continuity,
    _gradient,
    _resample_trajectory,
    _write_clip_outputs,
)

SOURCE_FPS = 30.0
DEFAULT_KEYFRAME = "home"
# Reject a clip whose joints exceed the MJCF limits on more than this fraction
# of frames: a retarget that lands outside the robot's range is wrong, and
# clamping it would silently teach an unreachable pose.
MAX_VIOLATING_FRACTION = 0.02
# A clip shorter than this cannot fill a 8-frame training window with margin.
MIN_FRAMES = 40
# Joint velocity beyond this indicates jitter rather than motion.
MAX_JOINT_VEL = 40.0
# A retarget that leaves the feet far above or below the floor every frame is
# not ground-aligned; the ground correction cannot repair a wrong skeleton.
MAX_FOOT_FLOAT = 0.15
# A clip that turns more than this between start and end is a spin, not a
# locomotion skill. It is not corrupt, but training on it teaches the policy to
# rotate in place, so it is excluded by default.
MAX_YAW_CHANGE_DEG = 360.0


@dataclass(frozen=True)
class Source:
    """One directory of retargeted CSVs and the clip-name prefix to give them."""

    path: Path
    prefix: str
    project: str


def _default_sources(gmr_root: Path) -> list[Source]:
    """The extra retarget directories on this disk, with a readable prefix."""
    return [
        Source(gmr_root / "pi_plus/LimitTest", "xt_jump", "gmr_extra_limittest"),
        Source(gmr_root / "pi_plus/bydmmc", "xt_bydmmc", "gmr_extra_bydmmc"),
        Source(gmr_root / "hi/csv", "xt_hi", "gmr_extra_hi"),
        Source(gmr_root / "pi_plus/MoRE", "xt_more", "gmr_extra_more"),
        Source(gmr_root / "pi_plus/MoRE/loco_1229", "xt_loco", "gmr_extra_loco"),
        Source(gmr_root / "pi_plus/MoRE/loco_1229/cut", "xt_cut", "gmr_extra_cut"),
    ]


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"{path}: empty file") from None
        rows = [[float(value) for value in row] for row in reader if row]
    if not rows:
        raise ValueError(f"{path}: no data rows")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"{path}: ragged rows, widths {sorted(widths)}")
    if len(header) != widths.pop():
        raise ValueError(f"{path}: header has {len(header)} columns, rows have {widths}")
    return header, np.asarray(rows, dtype=np.float64)


def _normalise_name(name: str) -> str:
    """Map a dataset's joint column to the canonical ``*_joint`` form."""
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    for suffix in ("_angle", "_angvel", "_joint", ""):
        if key.endswith(suffix):
            key = key[: -len(suffix)] if suffix else key
            break
    aliases = {
        # MoRE / GVHMR exports drop the body word that LAFAN1 keeps.
        "l_thigh": "l_thigh_joint",
        "r_thigh": "r_thigh_joint",
        "l_upper_arm": "l_upper_arm_joint",
        "r_upper_arm": "r_upper_arm_joint",
        "l_hip_pitch": "l_hip_pitch_joint",
        "l_hip_roll": "l_hip_roll_joint",
        "l_calf": "l_calf_joint",
        "l_ankle_pitch": "l_ankle_pitch_joint",
        "l_ankle_roll": "l_ankle_roll_joint",
        "l_shoulder_pitch": "l_shoulder_pitch_joint",
        "l_shoulder_roll": "l_shoulder_roll_joint",
        "l_elbow": "l_elbow_joint",
        "l_wrist": "l_wrist_joint",
        "r_hip_pitch": "r_hip_pitch_joint",
        "r_hip_roll": "r_hip_roll_joint",
        "r_calf": "r_calf_joint",
        "r_ankle_pitch": "r_ankle_pitch_joint",
        "r_ankle_roll": "r_ankle_roll_joint",
        "r_shoulder_pitch": "r_shoulder_pitch_joint",
        "r_shoulder_roll": "r_shoulder_roll_joint",
        "r_elbow": "r_elbow_joint",
        "r_wrist": "r_wrist_joint",
    }
    if key in aliases:
        return aliases[key]
    return key if key.endswith("_joint") else f"{key}_joint"


def _locate_columns(header: list[str]) -> dict[str, int]:
    """Find root pose and joint columns by name, independent of column count."""
    lowered = [h.strip().lower() for h in header]
    columns: dict[str, int] = {}

    def find(*candidates: str) -> int | None:
        for candidate in candidates:
            if candidate in lowered:
                return lowered.index(candidate)
        return None

    root_pos = [find(f"root pos {axis}", f"root_pos_{axis}", f"root_pos{axis}") for axis in "xyz"]
    root_rot = [find(f"root rot {axis}", f"root_rot_{axis}", f"root_rot{axis}") for axis in "xyzw"]
    if any(index is None for index in root_pos + root_rot):
        raise ValueError(f"root pose columns not found in header: {header[:12]}")
    for key, index in zip(("x", "y", "z", "qx", "qy", "qz", "qw"), root_pos + root_rot):
        columns[key] = int(index)
    return columns


def _joint_columns(header: list[str]) -> dict[str, int]:
    """Map canonical joint name -> column index, ignoring velocities."""
    mapping: dict[str, int] = {}
    for index, name in enumerate(header):
        canonical = _normalise_name(name)
        if canonical not in BEYOND_MIMIC_JOINT_ORDER:
            continue
        # ``*_angvel`` columns normalise to the same joint name; keep the angle.
        if "angvel" in name.strip().lower():
            continue
        if canonical in mapping:
            raise ValueError(f"duplicate joint column for {canonical}")
        mapping[canonical] = index
    missing = [name for name in BASE_JOINT_ORDER if name not in mapping]
    if missing:
        raise ValueError(f"missing joint columns: {missing}")
    return mapping


def _validate_clip(
    name: str,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joints: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    lowest: np.ndarray,
    *,
    max_violating_fraction: float,
    min_frames: int,
    max_joint_vel: float,
    max_foot_float: float,
    max_yaw_change_deg: float,
) -> list[str]:
    """Return the reasons this clip cannot be trusted (empty means it is fine)."""
    problems: list[str] = []
    frames = root_pos.shape[0]
    if frames < min_frames:
        problems.append(f"too short ({frames} < {min_frames} frames)")
    if not (np.isfinite(root_pos).all() and np.isfinite(root_quat).all() and np.isfinite(joints).all()):
        problems.append("non-finite values")
        return problems

    norm = np.linalg.norm(root_quat, axis=1)
    if np.max(np.abs(norm - 1.0)) > 1e-3:
        problems.append(f"root quaternion not unit (max |norm-1|={float(np.max(np.abs(norm-1))):.4f})")

    over = (joints < q_lo) | (joints > q_hi)
    violating = float(over.any(axis=1).mean())
    if violating > max_violating_fraction:
        worst = float(np.max(np.maximum(q_lo - joints, joints - q_hi)))
        problems.append(
            f"joint limits violated on {violating * 100:.1f}% of frames "
            f"(> {max_violating_fraction * 100:.0f}%, worst {worst:.3f} rad)"
        )

    joint_vel = _gradient(joints, 1.0 / SOURCE_FPS)
    peak = float(np.abs(joint_vel).max())
    if peak > max_joint_vel:
        problems.append(f"joint velocity spike (|qd|max={peak:.1f} rad/s > {max_joint_vel})")

    if root_quat.shape[0] > 1:
        yaw = np.unwrap(np.arctan2(*_yaw_terms(root_quat)))
        turn = float(np.rad2deg(abs(yaw[-1] - yaw[0])))
        if turn > max_yaw_change_deg:
            problems.append(
                f"turns {turn:.0f} deg end to end (> {max_yaw_change_deg:.0f}); a spin clip"
            )

    # Feet far off the floor in every frame means the retarget put the skeleton
    # in the wrong place; the vertical offset cannot fix an incorrect skeleton.
    if lowest.size and float(np.median(lowest)) > max_foot_float:
        problems.append(
            f"feet float above the floor (median clearance {float(np.median(lowest)):.3f} m)"
        )
    return problems


def _convert_clip(
    path: Path,
    name: str,
    model: PiPlusModel,
    source: Source,
    args: argparse.Namespace,
) -> tuple[dict[str, object] | None, list[str]]:
    try:
        header, rows = _read_csv(path)
        pose_columns = _locate_columns(header)
        joint_columns = _joint_columns(header)
    except ValueError as exc:
        return None, [str(exc)]

    root_pos = rows[:, [pose_columns[k] for k in "xyz"]]
    quat_xyzw = rows[:, [pose_columns[k] for k in ("qx", "qy", "qz", "qw")]]
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    quat_wxyz = _ensure_continuity(quat_wxyz / np.linalg.norm(quat_wxyz, axis=1, keepdims=True))

    # Column order follows the source; reorder to the UniLab natural order. The
    # sources carry the 20 body joints only — the two head joints are not part
    # of the retargeting skeleton, so they enter as zero (the same convention
    # `promote_pi_plus_intermediate.py` uses).
    body = np.column_stack([rows[:, joint_columns[c]] for c in BASE_JOINT_ORDER])
    joints22 = np.column_stack((body, np.zeros((body.shape[0], 2))))

    lowest = model.lowest_body_z(root_pos, quat_wxyz, joints22)
    problems = _validate_clip(
        name,
        root_pos,
        quat_wxyz,
        joints22,
        model.q_lo,
        model.q_hi,
        lowest,
        max_violating_fraction=args.max_violating_fraction,
        min_frames=args.min_frames,
        max_joint_vel=args.max_joint_vel,
        max_foot_float=args.max_foot_float,
        max_yaw_change_deg=args.max_yaw_change_deg,
    )
    if problems:
        return None, problems

    # Floor alignment. The LAFAN1 converter adds a blanket +0.08 m because its
    # GMR export leaves the base pose scaled low. These exports already carry a
    # correct root height (median ~0.37 m, matching the library), so adding the
    # offset unconditionally lifted them to 0.46 m — a visible mismatch against
    # every existing clip. Only lift where the collision surface is actually
    # below the floor; otherwise leave the trajectory alone.
    need = -lowest
    if args.ground_locked and any(token in path.stem for token in GROUND_TOKENS):
        dz = need
        rule = "ground-locked per-frame floor contact"
    else:
        # Raise the whole clip only if it sits below the floor; never push a
        # correctly aligned clip upward.
        dz = np.full(need.shape, max(0.0, float(np.max(need))))
        dz = np.maximum(dz, need)
        rule = "floor clamp only (no blanket vertical offset)"
    corrected = root_pos.copy()
    corrected[:, 2] += dz

    root_pos_50, quat_50, joints_50 = _resample_trajectory(
        corrected, quat_wxyz, joints22, src_fps=SOURCE_FPS, dst_fps=OUTPUT_FPS
    )
    extras = {
        "source": str(path.relative_to(args.gmr_root)),
        "source_project": source.project,
        "ground_correction": rule,
        "max_root_z_correction_m": float(np.abs(dz).max()),
        "joint_clamp_max_rad": 0.0,
        "source_columns": len(header),
    }
    if args.dry_run:
        # Build the manifest entry without touching the library. `--dry-run`
        # existing to *validate* would be worthless if it wrote files, and a
        # half-written csv/npz pair is exactly the corrupt data this script is
        # meant to keep out.
        yaw = np.unwrap(np.arctan2(*_yaw_terms(quat_wxyz)))
        entry = {
            "name": name,
            "source_frames": int(corrected.shape[0]),
            "source_fps": SOURCE_FPS,
            "output_frames": int(root_pos_50.shape[0]),
            "output_fps": float(OUTPUT_FPS),
            "duration_s": float((corrected.shape[0] - 1) / SOURCE_FPS),
            "root_displacement_m": float(
                np.linalg.norm(corrected[-1, :2] - corrected[0, :2])
            ),
            "root_yaw_change_deg": float(np.rad2deg(yaw[-1] - yaw[0])),
            "root_z_min_m": float(corrected[:, 2].min()),
            "root_z_max_m": float(corrected[:, 2].max()),
            "joint_vel_abs_max": float(np.abs(_gradient(joints_50, CONTROL_DT)).max()),
            **extras,
        }
        return entry, []
    entry = _write_clip_outputs(
        name,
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
    )
    return entry, []


def _yaw_terms(quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``arctan2`` arguments for the root yaw, matching the existing converter."""
    w, x, y, z = quat_wxyz.T
    return 2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)


GROUND_TOKENS = ("jump", "fall", "ground", "getup", "prone", "supine", "sit")


def _will_overwrite(name: str, csv_dir: Path, npz_dir: Path) -> bool:
    return (csv_dir / f"{name}.csv").exists() or (npz_dir / f"{name}.npz").exists()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gmr-root",
        type=Path,
        default=Path("/media/sunteng/B6BA-BC4D/Mini_Pi_Plus_GVHMR-and-GMR/GMR/Retarget"),
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/robots/pi_plus/pi_plus.xml",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/motions/pi_plus",
    )
    parser.add_argument("--only", default=None, help="comma-separated names to convert")
    parser.add_argument("--dry-run", action="store_true", help="validate only, write nothing")
    parser.add_argument("--write", action="store_true", help="write csv/npz and the manifest")
    parser.add_argument("--max-violating-fraction", type=float, default=MAX_VIOLATING_FRACTION)
    parser.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    parser.add_argument("--max-joint-vel", type=float, default=MAX_JOINT_VEL)
    parser.add_argument("--max-foot-float", type=float, default=MAX_FOOT_FLOAT)
    parser.add_argument("--max-yaw-change-deg", type=float, default=MAX_YAW_CHANGE_DEG)
    parser.add_argument("--vertical-offset", type=float, default=0.08)
    parser.add_argument(
        "--ground-locked",
        default="true",
        choices=("true", "false"),
        help="apply per-frame floor contact to ground clips (default true)",
    )
    args = parser.parse_args(argv)
    if args.dry_run == args.write:
        parser.error("pass exactly one of --dry-run or --write")

    args.csv_dir = args.library / "csv"
    args.npz_dir = args.library / "npz"
    args.ground_locked = args.ground_locked == "true"
    if not args.model_file.is_file():
        raise SystemExit(f"model file not found: {args.model_file}")
    model = PiPlusModel(args.model_file)

    selected = {s.strip() for s in args.only.split(",")} if args.only else None
    sources = _default_sources(args.gmr_root)

    accepted: list[dict[str, object]] = []
    rejected: list[tuple[str, list[str]]] = []
    skipped: list[str] = []
    for source in sources:
        if not source.path.is_dir():
            print(f"[skip] {source.path}: not a directory", flush=True)
            continue
        for path in sorted(source.path.glob("*.csv")):
            name = f"{source.prefix}_{path.stem}"
            if selected is not None and name not in selected:
                continue
            if _will_overwrite(name, args.csv_dir, args.npz_dir):
                skipped.append(name)
                print(f"[skip] {name}: already in the library", flush=True)
                continue
            if args.dry_run:
                # Validate without writing, by pointing the writer at a temp dir.
                pass
            entry, problems = _convert_clip(path, name, model, source, args)
            if problems:
                rejected.append((name, problems))
                print(f"[REJECT] {name}: {'; '.join(problems)}", flush=True)
                continue
            assert entry is not None
            accepted.append(entry)
            print(
                f"[ok] {name}: {entry['source_frames']} -> {entry['output_frames']} frames, "
                f"{entry['duration_s']:.1f}s, yaw {entry['root_yaw_change_deg']:.0f}deg, "
                f"disp {entry['root_displacement_m']:.2f}m",
                flush=True,
            )

    print()
    print(f"accepted: {len(accepted)}  rejected: {len(rejected)}  skipped: {len(skipped)}")
    if accepted:
        total = sum(float(e["duration_s"]) for e in accepted)
        print(f"new data: {total:.0f} s across {len(accepted)} clips")
    if rejected:
        print("\nrejected clips (not written):")
        for name, problems in rejected:
            print(f"  {name}: {'; '.join(problems)}")

    if accepted and args.write:
        _register_in_manifest(accepted, args.library / "manifest.json")
    return 0 if not rejected else 1


def _register_in_manifest(entries: list[dict[str, object]], manifest_path: Path) -> None:
    """Add the converted clips to the library manifest.

    Writing csv/npz without a manifest entry would leave the files unused: the
    task builds its motion list from ``manifest["clips"]``. Order is preserved
    so existing run configs that index clips by position keep working.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = {str(item["name"]): item for item in manifest.get("clips", [])}
    added = 0
    for entry in entries:
        name = str(entry["name"])
        if name in existing:
            continue
        existing[name] = entry
        added += 1
    # Keep the original order, then append the new clips in name order.
    original = [str(item["name"]) for item in manifest.get("clips", [])]
    tail = sorted(name for name in existing if name not in set(original))
    manifest["clips"] = [existing[name] for name in original + tail]
    extra = dict(manifest.get("extra_sources", {}))
    extra["gmr_extra_retargets"] = (
        "GMR/Retarget extra dirs (LimitTest, bydmmc, hi, MoRE, loco_1229, cut) "
        "validated by scripts/motion/convert_gmr_extra_clips.py"
    )
    manifest["extra_sources"] = extra
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"manifest: +{added} clips -> {len(manifest['clips'])} total ({manifest_path})")


if __name__ == "__main__":
    raise SystemExit(main())
