#!/usr/bin/env python3
"""Render videos of one checkpoint driven by different prompts.

Prompt control is the property that makes UFO useful: ``z`` (``project(B(s))``)
should select *which* motion the robot performs, not merely that it moves. A
single video cannot show that, so this script renders each prompt separately
with its clip name burned into the first frames, plus one side-by-side video
where the same policy, same weights and same starting state follow three
different prompts.

Usage:
    python scripts/tools/render_ufo_prompts.py --ckpt <path> \
        [--clips walk4,sprint1,dance1] [--steps 240] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def _pick_clips(motion, requested: list[str] | None, count: int) -> list[int]:
    """Resolve clip names (or evenly spaced indices) to clip ids."""
    names = list(motion.names)
    if requested:
        missing = [name for name in requested if name not in names]
        if missing:
            raise SystemExit(f"unknown clip(s): {missing}")
        return [names.index(name) for name in requested]
    total = len(names)
    return [int(i * total / count) for i in range(count)]


def _build_env_and_agent(ckpt: str, device: str, root: Path, num_envs: int):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from unilab.base.config_adapter import create_env
    from unilab.tasks.UFO.config_utils import build_env_override
    from unilab.tasks.UFO.trainer import load_ufo_agent
    from unilab.training import ensure_registries

    ensure_registries()
    agent, _payload = load_ufo_agent(ckpt, device=device)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ufo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_ufo/mujoco",
                f"algo.num_envs={num_envs}",
                f"training.device={device}",
            ],
        )
    override = build_env_override(cfg, eval_mode=True, learner_device=device)
    env = create_env(cfg, num_envs=num_envs, env_cfg_override=override)
    return env, agent


def _rollout(
    env,
    agent,
    expert,
    motion,
    clip_ids: list[int],
    steps: int,
    device: str,
    prompt: str = "tracking",
    reward_samples: int = 16,
):
    """Drive every world with its own prompt clip, returning physics states.

    World ``i`` follows ``clip_ids[i]``: its reset frame and its prompt both
    come from that clip, so a difference between worlds is a difference the
    prompt caused and nothing else.
    """
    from unilab.tasks.UFO.obs import HistoryBuffer, state_frame_vector

    command = env.command_manager.get_term("motion")
    num_envs = len(clip_ids)
    env_ids = torch.arange(num_envs, dtype=torch.int64, device=env.device)
    starts = torch.tensor([int(motion.clip_start[c]) for c in clip_ids], device=env.device)
    command._requested_frames = starts
    command._requested_env_ids = env_ids
    out = env.reset(env_ids)
    obs_map = out[0] if isinstance(out, tuple) else out.obs
    obs = obs_map["obs"].to(device)

    history = HistoryBuffer(num_envs, device)
    history.reset()
    history.push(state_frame_vector(obs_map["obs"].to(device), command.a_prev.clone()))

    # ``tracking`` re-encodes the clip frame each step, so ``z`` walks the whole
    # trajectory; ``goal`` encodes one frame once and holds it, which asks for a
    # single target state rather than a motion. Rendering both makes the
    # difference between the two prompt kinds visible.
    states = []
    goal_frames = torch.tensor(
        [int(motion.clip_end[c]) for c in clip_ids],
        device=device,
    )
    if prompt == "goal":
        goal_obs = {
            k: v.to(device) for k, v in expert.obs_at(goal_frames.cpu()).items()
        }
        fixed_z = agent.goal_z(goal_obs)
    elif prompt == "reward":
        # ``reward_z`` needs a *preference*, not a trajectory: it computes
        # ``project(sum_i r_i B(s_i))`` over states the caller scores. There is
        # no environment reward for "which motion do I want", so the score has
        # to come from outside. This uses "later frames of the clip are better"
        # — a deliberately simple preference that still makes each world's
        # prompt land on the end of its own clip.
        #
        # ``reward_z`` reduces over *all* rows it is given, so give it one
        # world at a time and concatenate; passing every world's frames at once
        # would average them into a single prompt.
        fixed_z = torch.cat(
            [
                agent.reward_z(
                    {
                        k: v.to(device)
                        for k, v in expert.obs_at(
                            torch.linspace(
                                int(motion.clip_start[c]),
                                int(motion.clip_end[c]),
                                reward_samples,
                            ).long()
                        ).items()
                    },
                    torch.linspace(0.0, 1.0, reward_samples, device=device),
                )
                for c in clip_ids
            ],
            dim=0,
        )
    for step in range(steps):
        frames = torch.tensor(
            [
                min(int(motion.clip_start[c]) + step, int(motion.clip_end[c]))
                for c in clip_ids
            ],
            device=device,
        )
        if prompt in ("goal", "reward"):
            z = fixed_z
        else:
            expert_obs = {k: v.to(device) for k, v in expert.obs_at(frames.cpu()).items()}
            z = agent.tracking_z(expert_obs)
        policy_obs = {
            "state": obs,
            "privileged_state": command.privileged_obs().to(device),
            "last_action": command.a_prev.to(device),
            "history_actor": history.current(),
        }
        action = agent.act(policy_obs, z, mean=True)
        stepped = env.step(action)
        stepped_map = stepped.obs if hasattr(stepped, "obs") else stepped[0]
        obs = stepped_map["obs"].to(device)
        history.push(state_frame_vector(stepped_map["obs"].to(device), command.a_prev.clone()))
        states.append(np.asarray(env.get_physics_state_snapshot(), dtype=np.float32).copy())
    return states


def _render(states, model_path, width: int, height: int) -> list[np.ndarray]:
    from unisim.visualization import render_many

    # The robot translates while it tracks, so a fixed look-at loses it. The
    # tracking camera follows the root height and keeps a human-scale distance;
    # `env_origins` are all zero here, so nothing else separates the worlds.
    return render_many.render_states_get_frames_tracking(
        states,
        model_path,
        width=width,
        height=height,
        tracking_env_idx=0,
        max_extra_envs=0,
        cam_distance=3.0,
        cam_elevation=-15.0,
        cam_azimuth=120.0,
    )


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    """Burn a label into the top-left corner (PIL is the only image dep here)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    # Outline first so the text stays readable over any background.
    for dx, dy in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
        draw.text((14 + dx, 14 + dy), text, fill=(0, 0, 0))
    draw.text((14, 14), text, fill=(255, 255, 255))
    return np.asarray(image)


def _write_video(frames: list[np.ndarray], path: Path, fps: int) -> bool:
    """Encode frames to MP4 via imageio; return False when unavailable."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--clips", default=None, help="comma-separated clip names")
    parser.add_argument("--num_clips", type=int, default=3, help="clips when --clips is omitted")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--prompt",
        default="tracking",
        choices=("tracking", "goal", "reward"),
        help="tracking re-encodes each frame; goal encodes one target frame once",
    )
    parser.add_argument(
        "--reward_samples",
        type=int,
        default=16,
        help="frames scored per clip when --prompt reward (later frames score higher)",
    )
    parser.add_argument("--out", default="render/ufo_prompts")
    args = parser.parse_args(argv)

    root = Path.cwd()
    requested = [c.strip() for c in args.clips.split(",")] if args.clips else None
    out_dir = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    from unilab.tasks.UFO.trainer import build_expert_dataset

    labels: list[str] = []
    columns: list[list[np.ndarray]] = []

    # One world per prompt, rendered separately. This task gives every world the
    # same ``env_origins`` (all zero), so several prompts in one rollout would
    # land on top of each other. Rendering one at a time also lets the camera
    # frame the robot closely enough to see the gait.
    count = len(requested) if requested else args.num_clips
    for index in range(count):
        env, agent = _build_env_and_agent(args.ckpt, args.device, root, num_envs=1)
        try:
            command = env.command_manager.get_term("motion")
            motion = command.motion
            if requested:
                clip_id = _pick_clips(motion, [requested[index]], 1)[0]
            else:
                clip_id = _pick_clips(motion, None, args.num_clips)[index]
            label = str(motion.names[clip_id])
            expert = build_expert_dataset(
                motion.to("cpu"),
                command.kin.to("cpu"),
                command.default_q[0].detach().to("cpu"),
            )
            states = _rollout(
                env,
                agent,
                expert,
                motion,
                [clip_id],
                args.steps,
                args.device,
                args.prompt,
                args.reward_samples,
            )
            with tempfile.TemporaryDirectory(prefix="ufo-render-models-") as tmp_dir:
                from unisim.backend.mujoco.playback import resolve_render_play_model_files

                model_files = resolve_render_play_model_files(env, num_envs=1, tmp_dir=tmp_dir)
                frames = _render(states, model_files, args.width, args.height)
        finally:
            env.close()
            env.backend.close()

        labels.append(label)
        columns.append(frames)
        path = out_dir / f"{index}_{label}.mp4"
        wrote = _write_video([_label(f, label) for f in frames], path, args.fps)
        print(f"{label}: {path} ({'ok' if wrote else 'imageio missing'})", flush=True)

    if len(columns) > 1:
        length = min(len(col) for col in columns)
        combined = [
            _label(np.concatenate([col[i] for col in columns], axis=1), " | ".join(labels))
            for i in range(length)
        ]
        combined_path = out_dir / "all_prompts_side_by_side.mp4"
        wrote = _write_video(combined, combined_path, args.fps)
        print(f"side-by-side: {combined_path} ({'ok' if wrote else 'imageio missing'})")

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": args.ckpt,
                "clips": labels,
                "steps": args.steps,
                "fps": args.fps,
                "prompt_kind": args.prompt,
                "note": "one rollout per prompt; same weights, same starting pose",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
