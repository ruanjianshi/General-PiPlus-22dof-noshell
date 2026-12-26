#!/usr/bin/env python3
"""Audit the PiPlus reference-motion manifest before training.

Run this after new motion clips are ingested. It reports manifest/config
consistency, effective CSV FPS (without trusting raw capture FPS), episode
coverage, and retargeting quality flags. It does not modify assets or docs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - optional when only manifest is checked
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unilab.tasks.UFO.motion_metadata import audit_motion_library


def _load_configured_motion_files(config_path: Path) -> list[str] | None:
    if yaml is None or not config_path.is_file():
        return None
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        files = payload["env"]["commands"]["motion"]["motion_files"]
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(files, list):
        return None
    return [str(item) for item in files]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "src/unilab/assets/motions/pi_plus/manifest.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "src/unilab/conf/ufo/task/pi_plus_ufo/base.yaml",
    )
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--json", action="store_true", help="Print the full JSON report")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero on preflight failures")
    args = parser.parse_args(argv)

    motion_files = _load_configured_motion_files(args.config)
    report: dict[str, Any] = audit_motion_library(
        args.manifest,
        motion_files=motion_files,
        max_episode_steps=args.max_episode_steps,
    )
    report["config"] = str(args.config) if motion_files is not None else None

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"manifest: {report['manifest']}")
        print(
            f"clips: {report['num_clips']} (configured: {report['num_config_files']}, "
            f"config_only: {len(report['config_only'])}, manifest_only: {len(report['manifest_only'])})"
        )
        print(
            f"duration_s: {report['duration_s']}  output_frames: {report['output_frames']}"
        )
        print(
            f"episode@{args.max_episode_steps}: long={report['long_clip_count']} "
            f"short={report['short_clip_count']} "
            f"short_freeze_steps={report['short_clip_freeze_steps']}"
        )
        print(
            "fps declared-vs-effective mismatches: "
            f"{report['declared_vs_effective_fps_mismatch_count']}"
        )
        print(
            "quality flags: "
            f"joint_clamped={report['joint_clamped_count']} "
            f"(max={report['joint_clamp_max_rad']:.4f} rad), "
            f"root_corrected={report['root_corrected_count']} "
            f"(max={report['max_root_z_correction_m']:.4f} m), "
            f"missing_source_project={report['missing_source_project_count']}"
        )
        if report["missing_fields"]:
            print(f"missing fields: { {k: len(v) for k, v in report['missing_fields'].items()} }")
        if report["duplicate_names"]:
            print(f"duplicate names: {report['duplicate_names'][:20]}")
        if report["config_only"] or report["manifest_only"]:
            print(f"config_only sample: {report['config_only'][:10]}")
            print(f"manifest_only sample: {report['manifest_only'][:10]}")
        if report["declared_vs_effective_fps_mismatch"]:
            print(
                "fps mismatch sample: "
                f"{report['declared_vs_effective_fps_mismatch'][:5]}"
            )

    failures: list[str] = []
    if report["duplicate_names"]:
        failures.append("duplicate clip names")
    if report["missing_fields"]:
        failures.append("missing required manifest fields")
    if motion_files is not None and (report["config_only"] or report["manifest_only"]):
        failures.append("config motion_files and manifest clips differ")
    if report["declared_vs_effective_fps_mismatch_count"] > 0:
        failures.append("declared source_fps differs from effective CSV fps")
    if report["output_frames_formula_mismatch_count"] > 0:
        failures.append("output_frames differs from effective-fps 50Hz conversion")
    if args.strict and failures:
        print("preflight failures: " + "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
