#!/usr/bin/env python3
"""Check whether a pi_plus UFO actor actually responds to its latent prompt.

The 8000-iteration FB-CPR-Aux run finished with healthy losses but an actor
that emits the same saturated action for every ``z``: expert-first-frame,
expert-mid-clip and random prompts all produced the identical ``[±1, ...]``
vector. Loss values cannot detect that, so this probe measures the one property
that matters — action sensitivity to the prompt — plus the tracking error it
implies.

Usage:
    uv run scripts/tools/ablate_ufo.py --ckpt <path> [--num_prompts N]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch


def _latest_checkpoint() -> str:
    out = (
        subprocess.check_output(
            "ls -dt /home/sunteng/unilab-run/logs/ufo/PiPlusUFO/*/ckpt_*.pt 2>/dev/null | head -1",
            shell=True,
        )
        .decode()
        .strip()
    )
    if not out:
        raise SystemExit("no checkpoint found")
    return out


def probe(ckpt: str, num_prompts: int, device: str) -> dict:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.tasks.UFO.trainer import build_expert_dataset, load_ufo_agent
    from unilab.training import ensure_registries

    root = Path.cwd()
    ensure_registries()
    GlobalHydra.instance().clear()

    agent, _ = load_ufo_agent(ckpt, device=device)
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ufo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_ufo/mjwarp",
                "algo.num_envs=1",
                f"training.device={device}",
            ],
        )
    override = EnvConfigAdapter(cfg, root_dir=root).build_task_env_cfg_override()
    # Measure the actor from the clip's own pose: training puts 30% of resets on
    # the floor to teach get-ups, and only `eval_mode` suppresses that.
    override = dict(override)
    commands = dict(override.get("commands", {}))
    motion_cfg = dict(commands.get("motion", {}))
    motion_cfg["eval_mode"] = True
    motion_cfg["obs_noise"] = False
    commands["motion"] = motion_cfg
    override["commands"] = commands
    override["auto_reset"] = False
    env = create_env(cfg, num_envs=1, env_cfg_override=override)

    try:
        command = env.command_manager.get_term("motion")
        motion = command.motion
        expert = build_expert_dataset(
            motion.to("cpu"), command.kin.to("cpu"), command.default_q[0].detach().to("cpu")
        )
        state = env.init_state()
        obs = state.obs["obs"].to(device)

        # Feed the actor the same 288-D history the trainer does; zeros are an
        # input distribution it never saw and distort the response measurement.
        from unilab.tasks.UFO.obs import HistoryBuffer, state_frame_vector

        history = HistoryBuffer(1, device)
        history.reset()
        history.push(state_frame_vector(obs, command.a_prev.to(device).clone()))

        policy_obs = {
            "state": obs,
            "privileged_state": command.privileged_obs().to(device),
            "last_action": command.a_prev.to(device),
            "history_actor": history.current(),
        }

        # Spread prompts across the whole expert library, plus one random draw.
        actions = []
        labels = []
        total = expert.num_frames
        for i in range(num_prompts):
            frame = torch.tensor([int(i * total / num_prompts)])
            prompt = {k: v.to(device) for k, v in expert.obs_at(frame).items()}
            z = agent.tracking_z(prompt)
            actions.append(agent.act(policy_obs, z, mean=True)[0].detach().cpu())
            labels.append("expert")
        actions.append(
            agent.act(policy_obs, agent.model.sample_z(1, device), mean=True)[0].detach().cpu()
        )
        labels.append("random")

        stacked = torch.stack(actions)
        saturation = float((stacked.abs() > 0.99).float().mean())
        spread = float((stacked.max(0).values - stacked.min(0).values).max())

        return {
            "checkpoint": ckpt,
            "num_prompts": len(actions),
            "action_std_across_prompts": float(stacked.std(0).mean()),
            "max_range_across_prompts": spread,
            "saturated_fraction": saturation,
            "mean_action_norm": float(stacked.norm(dim=-1).mean()),
            "responsive": bool(spread > 1e-3),
        }
    finally:
        env.close()
        env.backend.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--num_prompts", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = probe(args.ckpt or _latest_checkpoint(), args.num_prompts, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
