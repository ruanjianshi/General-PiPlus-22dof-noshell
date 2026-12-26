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


def _prompt_actions(agent, expert, policy_obs: dict, num_prompts: int, num_random: int):
    """Stack actor means for expert-library prompts plus random latent draws.

    Returns ``(num_prompts + num_random, num_states, action_dim)``. Expert frames
    are spread evenly over the whole library; the random draws come from the
    model's own ``z`` distribution. Every prompt is evaluated at every state, so
    the per-state prompt sensitivity is measurable instead of confounded with
    how much the *states* differ.
    """
    import torch

    device = policy_obs["state"].device
    num_states = policy_obs["state"].shape[0]
    actions = []
    total = expert.num_frames
    for index in range(num_prompts):
        frame = torch.tensor([int(index * total / num_prompts)])
        prompt = {key: value.to(device) for key, value in expert.obs_at(frame).items()}
        latent = agent.tracking_z(prompt).expand(num_states, -1)
        actions.append(agent.act(policy_obs, latent, mean=True).detach().cpu())
    for _ in range(num_random):
        latent = agent.model.sample_z(1, device).expand(num_states, -1)
        actions.append(agent.act(policy_obs, latent, mean=True).detach().cpu())
    return torch.stack(actions)


def probe(
    ckpt: str,
    num_prompts: int,
    device: str,
    *,
    num_states: int = 8,
    num_random: int = 4,
    warmup_steps: int = 20,
    seed: int = 0,
) -> dict:
    """Measure how strongly the actor's mean action depends on the prompt ``z``.

    A single reset state is not a usable instrument here. ``lie_down_prob=0.3``
    makes a third of UFO resets drop the robot lying down, and at those states
    the trained actor collapses to one saturated action for every prompt — a
    property of the state, not of the checkpoint. The old probe reset one world
    once and read that verdict, so the same checkpoint alternated between
    ``responsive=true`` and ``responsive=false`` across runs.

    This version evaluates several states (at reset and after the policy has
    driven them forward), reports the per-state prompt sensitivity, and bases
    ``responsive`` on the median state instead of a single draw.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.tasks.UFO.obs import HistoryBuffer, state_frame_vector
    from unilab.tasks.UFO.trainer import build_expert_dataset, load_ufo_agent
    from unilab.training import ensure_registries

    torch.manual_seed(seed)
    root = Path.cwd()
    ensure_registries()
    GlobalHydra.instance().clear()

    agent, _ = load_ufo_agent(ckpt, device=device)
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ufo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_ufo/mjwarp",
                f"algo.num_envs={num_states}",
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
    env = create_env(cfg, num_envs=num_states, env_cfg_override=override)

    def policy_inputs(obs, history):
        return {
            "state": obs,
            "privileged_state": command.privileged_obs().to(device),
            "last_action": command.a_prev.to(device),
            "history_actor": history.current(),
        }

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
        history = HistoryBuffer(num_states, device)
        history.reset()
        history.push(state_frame_vector(obs, command.a_prev.to(device).clone()))

        stages: dict[str, dict] = {}

        def record(stage: str) -> None:
            stacked = _prompt_actions(
                agent, expert, policy_inputs(obs, history), num_prompts, num_random
            )
            # (prompts, states, actions): the prompt axis is the signal, the
            # state axis is a nuisance variable that must not be averaged into
            # the verdict.
            per_state_std = stacked.std(dim=0).mean(dim=-1)
            stages[stage] = {
                "per_state_std": [float(value) for value in per_state_std],
                "median_std": float(per_state_std.median()),
                "max_range": float(
                    (stacked.max(dim=0).values - stacked.min(dim=0).values).mean(dim=-1).max()
                ),
                "saturated_fraction": float((stacked.abs() > 0.99).float().mean()),
                "mean_action_norm": float(stacked.norm(dim=-1).mean()),
                "responsive_states": float((per_state_std > 1e-3).float().mean()),
            }

        record("at_reset")

        # Also measure at states the policy itself reaches: that is the
        # distribution tracking inference actually runs in.
        if warmup_steps > 0:
            frames = torch.randint(0, expert.num_frames, (num_states,))
            for _ in range(warmup_steps):
                prompt = {key: value.to(device) for key, value in expert.obs_at(frames).items()}
                action = agent.act(policy_inputs(obs, history), agent.tracking_z(prompt), mean=True)
                stepped = env.step(action.to(device=env.device, dtype=torch.float32))
                obs = stepped.obs["obs"].to(device)
                history.push(state_frame_vector(obs, command.a_prev.to(device).clone()))
                if bool((stepped.terminated | stepped.truncated).any()):
                    pending = (stepped.terminated | stepped.truncated).nonzero().flatten()
                    reset_obs, _ = env.reset(pending)
                    obs[pending] = reset_obs["obs"].to(device)[pending]
                    history.reset(pending)
            record("after_policy_rollout")

        medians = [stage["median_std"] for stage in stages.values()]
        pooled_median = sorted(medians)[len(medians) // 2]
        return {
            "checkpoint": ckpt,
            "num_prompts": num_prompts + num_random,
            "num_states": num_states,
            # Headline numbers use the median state so one dead world cannot
            # decide the verdict for the whole checkpoint.
            "action_std_across_prompts": pooled_median,
            "max_range_across_prompts": max(stage["max_range"] for stage in stages.values()),
            "saturated_fraction": sum(stage["saturated_fraction"] for stage in stages.values())
            / len(stages),
            "mean_action_norm": sum(stage["mean_action_norm"] for stage in stages.values())
            / len(stages),
            "responsive": bool(pooled_median > 1e-3),
            "stages": stages,
        }
    finally:
        env.close()
        env.backend.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--num_prompts", type=int, default=8)
    parser.add_argument("--num_states", type=int, default=8)
    parser.add_argument("--num_random", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = probe(
        args.ckpt or _latest_checkpoint(),
        args.num_prompts,
        args.device,
        num_states=args.num_states,
        num_random=args.num_random,
        warmup_steps=args.warmup_steps,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
