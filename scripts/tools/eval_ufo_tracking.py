#!/usr/bin/env python3
"""Evaluate a pi_plus UFO checkpoint on action quality, not loss values.

``unilab.tasks.UFO.evaluate`` only reports checkpoint metadata; it runs no
rollouts. Loss curves cannot tell whether the policy actually tracks the
reference motions — SuperMimic taught that lesson twice. This script closes the
gap: it drives the trained policy in the real environment with expert tracking
prompts and measures how closely the resulting robot state follows the
reference clip.

Protocol per clip:
  * reset the world at frame 0 of the clip,
  * every control step, rebuild ``z = project(B(s_expert))`` from the expert
    dataset and step the policy for ``max_steps`` steps,
  * accumulate root position error, root orientation error, and joint
    position error against the reference frame.

Output: per-clip and aggregate metrics as JSON.

Usage:
    uv run scripts/tools/eval_ufo_tracking.py --ckpt <path> [--clips N] [--steps N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT_BODY = "base_link"


def _clip_frame_indices(motion, clip_id: int, num: int) -> torch.Tensor:
    """First ``num`` frame indices of one clip, clamped to its end."""
    start = int(motion.clip_start[clip_id])
    end = int(motion.clip_end[clip_id])
    frames = torch.arange(start, min(start + num, end + 1), dtype=torch.int64)
    return frames


def _reference_head_ids(command) -> tuple[int, ...]:
    """Body indices to use for the head-posture check (empty if unknown)."""
    names = tuple(command.body_names)
    for candidate in ("head_pitch_link", "head_yaw_link"):
        if candidate in names:
            return (names.index(candidate),)
    return ()


def evaluate_clip(
    env, agent, expert, motion, clip_id: int, steps: int, device, *, zero_policy: bool = False
) -> dict:
    """Roll the policy through one clip and return tracking errors.

    Errors are measured on the policy-facing 50-D ``obs`` vector, which is the
    real simulation state: dof_pos (22), dof_vel (22), gravity (3), base_ang_vel
    (3). ``obs`` carries ``dof_pos`` as an offset from the default pose, so it is
    shifted back before comparing with the absolute reference.

    ``zero_policy`` replaces the actor with a zero action — the "does nothing"
    baseline. A checkpoint that scores worse than this baseline has not learned
    to track at all.

    Device contract: the backend may pin the world to a device other than the
    policy device (``--backend mjwarp --device cpu`` keeps the simulation on
    CUDA). Every tensor read out of the env is therefore converted to the
    policy ``device`` before it meets policy-side tensors, and the action is
    converted back to ``env.device`` before ``env.step``.
    """
    command = env.command_manager.get_term("motion")
    clip_start = int(motion.clip_start[clip_id])
    clip_end = int(motion.clip_end[clip_id])
    horizon = min(steps, clip_end - clip_start + 1)

    # Place the single world at the clip's first frame through the same hook the
    # command's own reset path uses.
    env_ids = torch.zeros(1, dtype=torch.int64, device=env.device)
    command._requested_frames = torch.tensor([clip_start], dtype=torch.int64, device=env.device)
    command._requested_env_ids = env_ids
    # ``env.reset`` returns ``(obs_dict, info)``; the step loop only needs the
    # first observation, so normalise both reset shapes into an obs mapping.
    reset_out = env.reset(env_ids)
    if isinstance(reset_out, tuple):
        obs_dict = reset_out[0]
    else:
        obs_dict = reset_out.obs
    current_obs = obs_dict["obs"].to(device)

    # The actor consumes ``history_actor`` (4 previous frames, 288 values). Feed
    # it zeros and the policy sees an input distribution it never trained on, so
    # replay the real history exactly as the trainer does.
    from unilab.tasks.UFO.obs import HistoryBuffer, state_frame_vector

    history = HistoryBuffer(1, device)
    history.reset()
    history.push(state_frame_vector(current_obs, command.a_prev.to(device).clone()))

    num_joints = command.default_q.shape[-1]
    # ``obs`` carries ``dof_pos = joint_pos - default_pose``, not absolute joint
    # angles (see ``tasks/UFO/obs.py:state_components``). ``ref_state`` returns
    # absolute angles, so the observation has to be shifted back before the two
    # are comparable.
    default_pose = command._default_pose().to(device)
    joint_err, gravity_err, vel_err, scale_err = [], [], [], []
    fell = False
    completed = 0

    # Posture quality. Tracking error alone cannot tell a good rollout from one
    # that reaches the reference by walking on its toes, craning its neck or
    # face-planting, so these are measured separately.
    ref_head_ids = _reference_head_ids(command)
    posture = {
        # Foot pitch: a sole flat on the ground has the foot link's local +z
        # aligned with world +z. Sustained departure means toe/heel standing.
        "foot_pitch": [],
        # Head pitch relative to upright: the "wry neck" failure.
        "head_pitch": [],
        # Root height and tilt: "falls after two steps" shows up here first.
        "root_height": [],
        "root_tilt": [],
        # How many steps the run stayed up at all.
        "upright_steps": 0,
    }
    torso_heights = []

    for _ in range(horizon):
        # The reference frame the environment itself is tracking this step.
        frame = command.f.clone()
        expert_obs = {key: value.to(device) for key, value in expert.obs_at(frame.cpu()).items()}
        z = agent.tracking_z(expert_obs)

        policy_obs = {
            "state": current_obs,
            "privileged_state": command.privileged_obs().to(device),
            "last_action": command.a_prev.to(device),
            "history_actor": history.current(),
        }
        action = (
            torch.zeros(1, num_joints, device=device)
            if zero_policy
            else agent.act(policy_obs, z, mean=True)
        )
        stepped = env.step(action.to(device=env.device, dtype=torch.float32))
        stepped_obs = stepped.obs if hasattr(stepped, "obs") else stepped[0]
        completed += 1
        # A finished world is left pending by ``auto_reset=False``; the loop must
        # stop here and let ``evaluate_clip`` reset it before the next step.
        terminated = bool(stepped.terminated[0])
        truncated = bool(stepped.truncated[0])
        history.push(
            state_frame_vector(stepped_obs["obs"].to(device), command.a_prev.to(device).clone())
        )

        # Compare the stepped simulator state with the reference at the same frame.
        obs = stepped_obs["obs"][0].to(device)
        current_obs = stepped_obs["obs"].to(device)
        ref_p, ref_R, _, _, ref_q, ref_qd = motion.ref_state(frame.to(motion.device))
        sim_q = obs[:num_joints] + default_pose
        sim_grav = obs[2 * num_joints : 2 * num_joints + 3]
        sim_vel = obs[num_joints : 2 * num_joints]
        ref_q_device = ref_q[0].to(device)
        # Reference gravity in the base frame: the world "up" axis rotated in.
        ref_grav = ref_R[0].transpose(-1, -2)[:, 2] * -1.0
        joint_err.append(float(((sim_q - ref_q_device) ** 2).mean()))
        gravity_err.append(float(((sim_grav - ref_grav.to(device)) ** 2).sum()))
        vel_err.append(float(((sim_vel - ref_qd[0].to(device)) ** 2).mean()))
        # Normaliser: the error a robot that never moves — holding its default
        # pose — would show against this same reference. Dividing by the raw
        # reference square instead would mostly measure how far the default pose
        # sits from zero, not how well the policy tracks.
        scale_err.append(float(((default_pose - ref_q_device) ** 2).mean()))

        # ---- posture quality, from full-body forward kinematics ----
        p_s, R_s, v_s, w_s, q_s, qd_s = command.state()
        body_p, body_R, _, _ = command.kin.forward(
            p_s, R_s, v_s, w_s, q_s, qd_s, all_bodies=True
        )
        foot_ids = list(command.foot_ids)
        # A foot flat on the ground has its local +z aligned with world +z; the
        # angle away from that is the toe/heel-standing angle.
        foot_up = body_R[0, foot_ids, 2, 2]
        posture["foot_pitch"].append(float(foot_up.mean()))
        root_tilt = float(R_s[0, 2, 2])
        posture["root_tilt"].append(root_tilt)
        posture["root_height"].append(float(p_s[0, 2]))
        if ref_head_ids:
            head_up = body_R[0, list(ref_head_ids), 2, 2]
            posture["head_pitch"].append(float(head_up.mean()))
        if float(p_s[0, 2]) > 0.20 and root_tilt > 0.5:
            posture["upright_steps"] += 1
        torso_heights.append(float(body_p[0, :, 2].min()))

        if terminated or truncated:
            # The task terminates on a fall and truncates at the clip end, and
            # ``auto_reset`` is off, so a finished world must not be stepped
            # again. End this clip's rollout and record how it ended.
            fell = terminated
            break

    mean_joint = sum(joint_err) / len(joint_err)
    mean_scale = sum(scale_err) / len(scale_err)

    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else float("nan")

    # Frequency of "wrong posture" frames. A short reference clip may legitimately
    # crouch or lie down, so these are rates rather than absolute verdicts, and
    # the aggregate report compares them against the same clip's reference.
    foot_pitch = _mean(posture["foot_pitch"])
    head_pitch = _mean(posture["head_pitch"])

    # ``auto_reset=False``: a world that ended during this clip stays pending,
    # and the Manager refuses the next ``step()`` ("environments [N] must be
    # reset before step()"). Retire that episode here so the next clip starts
    # from a clean env instead of inheriting this clip's pending mask.
    done_ids = torch.zeros(1, dtype=torch.int64, device=env.device)
    env.reset(done_ids)
    return {
        "clip": motion.names[clip_id],
        "frames": int(horizon),
        "frames_completed": completed,
        # A fall ends the episode, so a short ``frames_completed`` is itself a
        # signal: the policy could not stay up for the requested horizon.
        "fell": fell,
        "joint_pos_mse": mean_joint,
        # 1.0 ≈ a robot that never moves; 0.0 = perfect tracking.
        "joint_pos_normalised": mean_joint / mean_scale if mean_scale > 0 else float("nan"),
        "joint_vel_mse": sum(vel_err) / len(vel_err),
        "gravity_mse": sum(gravity_err) / len(gravity_err),
        # ---- posture quality ----
        # Mean local +z alignment of the two feet with world +z. 1.0 = soles
        # flat; values well below 1 mean standing on toes or heels.
        "foot_flat": foot_pitch,
        # Same for the head link: low values are a craned or drooping neck.
        "head_upright": head_pitch,
        "mean_root_height": _mean(posture["root_height"]),
        "mean_root_tilt": _mean(posture["root_tilt"]),
        # Fraction of steps that were both at standing height and roughly upright.
        "upright_fraction": posture["upright_steps"] / max(1, completed),
        "min_body_height": min(torso_heights) if torso_heights else float("nan"),
    }


# Thresholds for the "is this a usable model" gate. They are deliberately
# loose -- the point is to reject the failure modes that have actually shipped
# (tiptoeing, wry neck, falling after a few steps, never getting up), not to
# demand a perfect tracker.
FALL_FRACTION_MAX = 0.25
UPRIGHT_FRACTION_MIN = 0.60
FOOT_FLAT_MIN = 0.75
HEAD_UPRIGHT_MIN = 0.50


def _quality_gate(results: list[dict]) -> dict:
    """Turn per-clip measurements into named pass/fail reasons."""
    if not results:
        return {"passed": False, "reasons": ["no clips evaluated"]}
    n = len(results)
    fell = sum(1 for r in results if r["fell"]) / n
    upright = sum(r["upright_fraction"] for r in results) / n
    foot_flat = sum(r["foot_flat"] for r in results) / n
    head_upright = sum(r["head_upright"] for r in results) / n

    reasons: list[str] = []
    if fell > FALL_FRACTION_MAX:
        reasons.append(f"falls on {fell * 100:.0f}% of clips (max {FALL_FRACTION_MAX * 100:.0f}%)")
    if upright < UPRIGHT_FRACTION_MIN:
        reasons.append(
            f"upright on only {upright * 100:.0f}% of steps "
            f"(min {UPRIGHT_FRACTION_MIN * 100:.0f}%)"
        )
    if foot_flat < FOOT_FLAT_MIN:
        reasons.append(
            f"soles not flat ({foot_flat:.2f}, min {FOOT_FLAT_MIN}) -- toe/heel standing"
        )
    if head_upright < HEAD_UPRIGHT_MIN:
        reasons.append(
            f"head not upright ({head_upright:.2f}, min {HEAD_UPRIGHT_MIN}) -- wry neck"
        )
    return {
        "passed": not reasons,
        "fell_fraction": fell,
        "upright_fraction": upright,
        "foot_flat": foot_flat,
        "head_upright": head_upright,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--backend", default="mjwarp")
    parser.add_argument(
        "--num_clips",
        type=int,
        default=12,
        help="evaluate this many clips spread across the library",
    )
    parser.add_argument("--steps", type=int, default=200, help="steps per clip")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--with-zero-baseline",
        action="store_true",
        help="also evaluate a zero-action policy, so the checkpoint's score has a floor",
    )
    parser.add_argument(
        "--require-quality-gate",
        action="store_true",
        help="exit with status 2 when the posture gate fails (for training loops)",
    )
    args = parser.parse_args(argv)

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.tasks.UFO.trainer import build_expert_dataset, load_ufo_agent
    from unilab.training import ensure_registries

    root = Path.cwd()
    ensure_registries()
    device = torch.device(args.device)

    agent, _payload = load_ufo_agent(args.ckpt, device=device)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(root / "src/unilab/conf/ufo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                f"task=pi_plus_ufo/{args.backend}",
                "algo.num_envs=1",
                "training.device=" + args.device,
            ],
        )
    override = EnvConfigAdapter(cfg, root_dir=root).build_task_env_cfg_override()
    # Evaluation rollouts must start from the clip's own pose. Training drops
    # 30% of resets to `lie_down_root_z` (0.15 m, rotated -90 deg) to teach
    # get-ups, and `UFOCommand.reset` only skips that when `eval_mode` is set.
    # Leaving it on made a third of the clips begin on the floor, so a policy
    # that tracked perfectly still reported a fall on those.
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

        total = motion.num_clips if hasattr(motion, "num_clips") else len(motion.names)
        picks = [int(i * total / args.num_clips) for i in range(args.num_clips)]

        def run(zero: bool) -> list[dict]:
            out = []
            for clip_id in picks:
                result = evaluate_clip(
                    env, agent, expert, motion, clip_id, args.steps, device, zero_policy=zero
                )
                out.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            return out

        results = run(zero=False)
        summary = {
            "checkpoint": args.ckpt,
            "clips_evaluated": len(results),
            "steps_per_clip": args.steps,
            "clips_that_fell": sum(1 for r in results if r["fell"]),
            "mean_frames_completed": sum(r["frames_completed"] for r in results) / len(results),
            "mean_joint_pos_mse": sum(r["joint_pos_mse"] for r in results) / len(results),
            "mean_joint_pos_normalised": sum(r["joint_pos_normalised"] for r in results)
            / len(results),
            "mean_joint_vel_mse": sum(r["joint_vel_mse"] for r in results) / len(results),
            "mean_gravity_mse": sum(r["gravity_mse"] for r in results) / len(results),
            "mean_foot_flat": sum(r["foot_flat"] for r in results) / len(results),
            "mean_head_upright": sum(r["head_upright"] for r in results) / len(results),
            "mean_upright_fraction": sum(r["upright_fraction"] for r in results) / len(results),
            "quality_gate": _quality_gate(results),
            "per_clip": results,
        }
        if args.with_zero_baseline:
            zero_results = run(zero=True)
            summary["zero_baseline"] = {
                "mean_joint_pos_mse": sum(r["joint_pos_mse"] for r in zero_results)
                / len(zero_results),
                "mean_joint_pos_normalised": sum(r["joint_pos_normalised"] for r in zero_results)
                / len(zero_results),
                "mean_gravity_mse": sum(r["gravity_mse"] for r in zero_results) / len(zero_results),
                "clips_that_fell": sum(1 for r in zero_results if r["fell"]),
            }
            summary["beats_zero_baseline"] = (
                summary["mean_joint_pos_mse"] < summary["zero_baseline"]["mean_joint_pos_mse"]
            )
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        print(text)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        gate = summary["quality_gate"]
        if args.require_quality_gate and not gate["passed"]:
            print("\nQUALITY GATE FAILED: " + "; ".join(gate["reasons"]), flush=True)
            raise SystemExit(2)
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
