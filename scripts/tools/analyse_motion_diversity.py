#!/usr/bin/env python3
"""Measure the diversity of the pi_plus reference-motion library.

Two things this answers, per source group and per action family:

* **amplitude** -- per-joint standard deviation, plus the whole-body summary
  the previous diagnosis used (policy joint std / reference joint std was
  0.58-0.91, median ~70%). A library whose own amplitude is low cannot teach
  an actor to move far, so the distribution over clips is the first thing to
  look at.
* **coverage** -- which action families and directions exist, and how much
  wall-clock time each one contributes, since a family with 3 clips of 2 s
  cannot outweigh one with 40 clips.

It also reports the episode-window effect: an episode samples at most
``--max-episode-steps`` frames, so a 273 s clip contributes one 10 s window per
sampling and is not oversampled relative to a 2 s clip.

Usage:
    python scripts/tools/analyse_motion_diversity.py
    python scripts/tools/analyse_motion_diversity.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# UniLab natural order, matching tasks/supermimic/robot.py.
JOINT_NAMES = (
    "l_hip_pitch",
    "l_hip_roll",
    "l_thigh",
    "l_calf",
    "l_ankle_pitch",
    "l_ankle_roll",
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_upper_arm",
    "l_elbow",
    "r_hip_pitch",
    "r_hip_roll",
    "r_thigh",
    "r_calf",
    "r_ankle_pitch",
    "r_ankle_roll",
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_upper_arm",
    "r_elbow",
    "head_yaw",
    "head_pitch",
)

# Coarse action families, matched against the clip name. First match wins, so
# the order matters: "fallAndGetUp" must beat "walk" if a name contains both.
FAMILIES = (
    ("fall_getup", ("fallandgetup", "fall_and", "getup", "recover")),
    ("kick", ("kick", "shoot")),
    ("punch", ("punch", "box", "fight", "combat")),
    ("dance", ("dance", "gangam", "chicken")),
    ("run", ("run", "sprint", "jog")),
    ("walk", ("walk", "step", "goose")),
    ("jump", ("jump", "hop", "leap")),
    ("turn", ("turn", "spin", "rotate")),
    ("stand", ("stand", "idle", "ready")),
    ("sit", ("sit", "crouch", "kneel")),
    ("fall", ("fall", "push", "stumble")),
    ("aim", ("aim", "goal")),
    ("ground", ("ground", "obstacle", "climb")),
    ("other", ()),
)


def _group(entry: dict) -> str:
    """Source group, by the importer that produced the clip."""
    name = str(entry.get("name", ""))
    project = str(entry.get("source_project", ""))
    if project.startswith("supermimic"):
        return "supermimic"
    if project.startswith("blinkmimic"):
        return "blinkmimic"
    if project.startswith("pi_plus_style_library"):
        return "style_library"
    if name.startswith("lafan1_"):
        return "lafan1"
    if name.startswith("bm_"):
        return "beyondmimic_old"
    if name.startswith("xt_"):
        return "gmr_extra"
    if name.startswith("zh_"):
        return "zh"
    if name.startswith("sl_"):
        return "style_library"
    return "other"


def _family(entry: dict) -> str:
    name = str(entry.get("name", "")).lower()
    for family, needles in FAMILIES:
        if any(n in name for n in needles):
            return family
    return "other"


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/motions/pi_plus",
    )
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = json.loads((args.library / "manifest.json").read_text(encoding="utf-8"))
    clips = manifest["clips"]

    per_clip: list[dict[str, object]] = []
    joint_std_by_group: dict[str, list[np.ndarray]] = defaultdict(list)

    for entry in clips:
        name = str(entry["name"])
        npz_path = args.library / "npz" / f"{name}.npz"
        if not npz_path.is_file():
            print(f"[warn] missing {npz_path}", file=sys.stderr)
            continue
        with np.load(npz_path) as data:
            joints = np.asarray(data["joint_pos"], dtype=np.float64)
            vel = np.asarray(data["joint_vel"], dtype=np.float64)
        std = joints.std(axis=0)
        group = _group(entry)
        joint_std_by_group[group].append(std)
        per_clip.append(
            {
                "name": name,
                "group": group,
                "family": _family(entry),
                "frames": int(joints.shape[0]),
                "duration_s": float((joints.shape[0] - 1) / 50.0),
                "mean_joint_std": float(std.mean()),
                "max_joint_std": float(std.max()),
                "body_std": float(std[:20].mean()),
                "arm_std": float(std[[6, 7, 8, 9, 16, 17, 18, 19]].mean()),
                "leg_std": float(std[[0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]].mean()),
                "head_std": float(std[[20, 21]].mean()),
                "peak_joint_vel": float(np.abs(vel).max()),
                "mean_joint_vel": float(np.abs(vel).mean()),
            }
        )

    print(f"library: {args.library}")
    print(f"clips: {len(per_clip)}")
    total_frames = sum(int(c["frames"]) for c in per_clip)
    print(f"frames: {total_frames:,}  ({total_frames / 50 / 60:.1f} min at 50 Hz)")

    # ---- amplitude by source group -----------------------------------------
    print("\n=== amplitude by source group (per-joint std, rad) ===")
    print(f"{'group':18s} {'clips':>6s} {'mean':>7s} {'med':>7s} {'p90':>7s} "
          f"{'body':>7s} {'arm':>7s} {'leg':>7s} {'head':>7s}")
    group_rows = {}
    by_group: dict[str, list[dict]] = defaultdict(list)
    for c in per_clip:
        by_group[str(c["group"])].append(c)
    for group in sorted(by_group):
        rows = by_group[group]
        stds = np.stack(joint_std_by_group[group])
        mean_std = [r["mean_joint_std"] for r in rows]
        group_rows[group] = {
            "clips": len(rows),
            "duration_s": sum(float(r["duration_s"]) for r in rows),
            "mean_joint_std": _percentiles([float(x) for x in mean_std]),
            "per_joint_mean_std": {JOINT_NAMES[i]: float(stds[:, i].mean())
                                   for i in range(len(JOINT_NAMES))},
            "body_std": float(np.mean([r["body_std"] for r in rows])),
            "arm_std": float(np.mean([r["arm_std"] for r in rows])),
            "leg_std": float(np.mean([r["leg_std"] for r in rows])),
            "head_std": float(np.mean([r["head_std"] for r in rows])),
        }
        print(f"{group:18s} {len(rows):6d} {np.mean(mean_std):7.3f} "
              f"{np.median(mean_std):7.3f} {np.percentile(mean_std, 90):7.3f} "
              f"{group_rows[group]['body_std']:7.3f} {group_rows[group]['arm_std']:7.3f} "
              f"{group_rows[group]['leg_std']:7.3f} {group_rows[group]['head_std']:7.3f}")

    # ---- amplitude by action family ----------------------------------------
    print("\n=== amplitude by action family (all sources) ===")
    by_family: dict[str, list[dict]] = defaultdict(list)
    for c in per_clip:
        by_family[str(c["family"])].append(c)
    print(f"{'family':14s} {'clips':>6s} {'mins':>7s} {'mean_std':>9s} "
          f"{'peak_vel':>9s} {'mean_vel':>9s}")
    family_rows = {}
    for family in sorted(by_family, key=lambda f: -len(by_family[f])):
        rows = by_family[family]
        mins = sum(float(r["duration_s"]) for r in rows) / 60.0
        mean_std = float(np.mean([r["mean_joint_std"] for r in rows]))
        peak = float(np.mean([r["peak_joint_vel"] for r in rows]))
        mvel = float(np.mean([r["mean_joint_vel"] for r in rows]))
        family_rows[family] = {
            "clips": len(rows),
            "duration_s": mins * 60.0,
            "mean_joint_std": mean_std,
            "peak_joint_vel": peak,
            "mean_joint_vel": mvel,
            "names": [r["name"] for r in rows][:8],
        }
        print(f"{family:14s} {len(rows):6d} {mins:7.1f} {mean_std:9.3f} "
              f"{peak:9.1f} {mvel:9.3f}")

    # ---- per-joint coverage: which joints actually move --------------------
    print("\n=== joints that barely move (mean std < 0.05 rad, whole library) ===")
    all_std = np.stack([s for per_group in joint_std_by_group.values() for s in per_group])
    dead = [(JOINT_NAMES[i], float(all_std[:, i].mean()))
            for i in range(len(JOINT_NAMES)) if all_std[:, i].mean() < 0.05]
    if dead:
        for name, value in dead:
            print(f"  {name:20s} mean std {value:.4f}")
    else:
        print("  none")

    # ---- episode window effect --------------------------------------------
    long_clips = [c for c in per_clip if int(c["frames"]) > args.max_episode_steps]
    short_clips = [c for c in per_clip if int(c["frames"]) <= args.max_episode_steps]
    print(f"\n=== episode windows (max_episode_steps={args.max_episode_steps}) ===")
    print(f"  clips longer than one episode: {len(long_clips)} "
          f"({sum(float(c['duration_s']) for c in long_clips) / 60:.1f} min source)")
    print(f"  clips inside one episode:      {len(short_clips)} "
          f"({sum(float(c['duration_s']) for c in short_clips) / 60:.1f} min source)")
    usable = sum(min(int(c["frames"]), args.max_episode_steps) for c in per_clip) / 50 / 60
    print(f"  frames reachable per sampling pass: {usable:.1f} min")

    if args.json:
        report = {
            "library": str(args.library),
            "clips": len(per_clip),
            "frames": total_frames,
            "groups": group_rows,
            "families": family_rows,
            "dead_joints": dead,
            "per_clip": per_clip,
        }
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
