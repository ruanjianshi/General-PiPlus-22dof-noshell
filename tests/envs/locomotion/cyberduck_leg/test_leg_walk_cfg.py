"""Contract tests for the CyberDuck Leg walking (velocity) Manager-Based task.

``cyberduck_leg_walk_flat`` ports the official MicroDuck walking recipe onto the
footed ``cyberduck-leg`` contract. It inherits the stand task's owner YAML and
overrides only what a gait needs, so the risks these tests guard are all
*merge* risks: Hydra deep-merges mappings, and a partial override can silently
keep an inherited value or double-count a reward by adding a synonym term.

The pinned design points are the upstream `microduck_velocity_env_cfg.py`
values: tracking 2.0/2.0 with sqrt(0.1)/sqrt(0.5) kernels, upright 2.0 at
sqrt(0.05), the `std_walking` posture tolerances, the air-time window, the
fixed command ranges, and the two step-based curricula.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
LEG_ASSETS = ROOT_DIR / "src/unilab/assets/robots/cyberduck-leg/assets"

_TASK = "CyberDuckLegWalkFlat"
_POLICY_WIDTH = 61  # upstream unified layout
_CRITIC_WIDTH = 76  # 61 + base_lin_vel(3) + four privileged foot terms(12)
_LEG_JOINTS = (
    "l_hip_yaw_joint",
    "l_hip_roll_joint",
    "l_hip_pitch_joint",
    "l_calf_joint",
    "l_ankle_joint",
    "r_hip_yaw_joint",
    "r_hip_roll_joint",
    "r_hip_pitch_joint",
    "r_calf_joint",
    "r_ankle_joint",
)

needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="requires the MuJoCo extra"
)
needs_assets = pytest.mark.skipif(not LEG_ASSETS.is_dir(), reason="requires the local leg meshes")


def _compose(overrides: list[str] | None = None) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides or ["task=cyberduck_leg_walk_flat/mujoco"])


def test_owner_yaml_declares_the_mujoco_walk_task() -> None:
    cfg = _compose()

    assert cfg.training.task_name == _TASK
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.env.scene.model_file == "src/unilab/assets/robots/cyberduck-leg/scene_flat.xml"


def test_velocity_tracking_is_not_double_counted() -> None:
    """The walk YAML must override the inherited tracking terms, not add aliases."""
    cfg = _compose()

    names = set(cfg.reward)
    assert "tracking_lin_vel" in names
    assert "tracking_ang_vel" in names
    for alias in ("track_lin_vel", "track_ang_vel"):
        assert alias not in names, f"{alias} duplicates {alias.replace('track_', 'tracking_')}"

    lin = cfg.reward.tracking_lin_vel
    ang = cfg.reward.tracking_ang_vel
    assert lin.weight == pytest.approx(2.0)
    assert ang.weight == pytest.approx(2.0)
    assert lin.params.std == pytest.approx(0.1**0.5)
    assert ang.params.std == pytest.approx(0.5**0.5)


def test_upstream_gait_rewards_are_present_with_upstream_weights() -> None:
    cfg = _compose()

    assert cfg.reward.upright.weight == pytest.approx(2.0)
    assert cfg.reward.upright.params.std == pytest.approx(0.05**0.5)
    assert cfg.reward.feet_air_time.weight == pytest.approx(3.0)
    assert cfg.reward.feet_air_time.params.threshold_min == pytest.approx(0.125)
    assert cfg.reward.feet_air_time.params.threshold_max == pytest.approx(0.300)
    # -1.0 was "too restrictive for this robot's pivot-heavy turning".
    assert cfg.reward.foot_slip.weight == pytest.approx(-0.1)
    assert cfg.reward.foot_clearance.params.target_height == pytest.approx(0.02)
    assert cfg.reward.foot_swing_height.params.target_height == pytest.approx(0.02)
    assert cfg.reward.body_ang_vel.weight == pytest.approx(-0.05)


def test_posture_uses_the_upstream_std_walking_tolerances() -> None:
    """`std_standing` would forbid the joint excursion a gait needs."""
    cfg = _compose()

    posture = cfg.reward.posture
    assert posture.weight == pytest.approx(1.0)
    std = posture.params.std
    assert std["l_hip_yaw_joint|r_hip_yaw_joint"] == pytest.approx(0.3)
    assert std["l_hip_roll_joint|r_hip_roll_joint"] == pytest.approx(0.05)
    assert std["l_hip_pitch_joint|r_hip_pitch_joint"] == pytest.approx(0.4)
    assert std["l_calf_joint|r_calf_joint"] == pytest.approx(0.4)
    assert std["l_ankle_joint|r_ankle_joint"] == pytest.approx(0.25)


def test_posture_std_covers_exactly_the_selected_joints() -> None:
    """Every selected joint must match one pattern; extra patterns must match one joint."""
    import re

    cfg = _compose()
    selected = list(cfg.reward.posture.params.asset_cfg.joint_names)
    patterns = list(cfg.reward.posture.params.std)

    for joint in selected:
        matches = [p for p in patterns if re.fullmatch(p, joint)]
        assert len(matches) == 1, f"{joint} matched {matches}"

    for pattern in patterns:
        assert any(re.fullmatch(pattern, joint) for joint in selected), (
            f"pattern {pattern!r} selects no joint"
        )


def test_command_ranges_are_fixed_at_the_upstream_values() -> None:
    cfg = _compose()

    ranges = cfg.env.commands.twist.ranges
    assert list(ranges.lin_vel_x) == pytest.approx([-0.4, 0.4])
    assert list(ranges.lin_vel_y) == pytest.approx([-0.3, 0.3])
    assert list(ranges.ang_vel_z) == pytest.approx([-1.0, 1.0])


def test_curricula_ramp_by_training_step() -> None:
    cfg = _compose()

    action_rate = cfg.env.curriculum.action_rate_weight
    assert action_rate.params.reward_name == "action_rate"
    assert action_rate.params.stages[0]["weight"] == pytest.approx(-0.1)
    assert action_rate.params.stages[-1]["weight"] == pytest.approx(-1.0)

    standing = cfg.env.curriculum.standing_envs
    # `rel_standing_envs` is a field on the command term config, so it sits at
    # the stage top level; pointing this at a nonexistent event raises at build.
    assert standing.params.command_name == "twist"
    stages = standing.params.stages
    assert stages[0]["rel_standing_envs"] == pytest.approx(0.02)
    assert stages[-1]["rel_standing_envs"] == pytest.approx(0.25)


def test_push_is_interval_based_and_capped_below_walk_speed() -> None:
    cfg = _compose()

    push = cfg.env.events.push_robot
    assert push.mode == "interval"
    assert list(push.interval_range_s) == pytest.approx([3.0, 6.0])
    assert list(push.params.velocity_range.x) == pytest.approx([-0.3, 0.3])


def test_foot_friction_targets_the_leg_sole_pads() -> None:
    cfg = _compose()

    assert list(cfg.env.events.foot_friction.params.asset_cfg.geom_names) == [
        "l_foot_geom",
        "r_foot_geom",
    ]
    assert not [name for name in cfg.env.events if "roller" in name]


def test_critic_carries_the_upstream_privileged_foot_terms() -> None:
    """Upstream's velocity critic keeps mjlab's four foot terms; this must too."""
    cfg = _compose()

    terms = cfg.env.observations.critic.terms
    for name in ("foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"):
        assert name in terms, f"critic is missing privileged term {name!r}"

    # The actor must NOT grow: 61-D is the deployment contract.
    assert set(cfg.env.observations.policy.terms) == {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command_twist",
        "command_head_pose",
        "command_body_pose",
    }

    # Foot terms read the leg soles; no roller group names may leak in.
    for name in ("foot_air_time", "foot_contact", "foot_contact_forces"):
        groups = [list(g) for g in terms[name].params["sensor_groups"]]
        assert len(groups) == 2, f"{name} must bind one group per foot"
        assert not [s for g in groups for s in g if "roller" in s]


@needs_mujoco
@needs_assets
def test_gait_contact_sensors_exist_in_the_scene_xml() -> None:
    """`feet_air_time`/`foot_slip` bind these names, so they must be declared."""
    import mujoco

    cfg = _compose()
    model = mujoco.MjModel.from_xml_path(str(ROOT_DIR / cfg.env.scene.model_file))
    declared = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(model.nsensor)
    }

    for term_name in ("feet_air_time", "foot_slip", "foot_swing_height"):
        groups = cfg.reward[term_name].params.sensor_groups
        for group in groups:
            for sensor in group:
                assert sensor in declared, f"{term_name} binds undeclared sensor {sensor!r}"


@needs_mujoco
@needs_assets
@pytest.mark.slow
def test_runtime_env_matches_the_leg_contract() -> None:
    pytest.importorskip("torch")
    import torch

    from unilab.base import registry
    from unilab.base.config_adapter import EnvConfigAdapter
    from unilab.base.registry import ensure_registries

    ensure_registries()
    cfg = _compose()
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (14,)
        assert env.obs_groups_spec == {"obs": _POLICY_WIDTH, "critic": _CRITIC_WIDTH}

        obs, _ = env.reset()
        assert obs["obs"].shape == (2, _POLICY_WIDTH)
        assert torch.isfinite(obs["obs"]).all()

        # ``step`` returns a TorchEnvState, whose ``obs`` is the dict of tensors.
        state = env.step(torch.zeros(2, 14, dtype=torch.float32, device=env.device))
        assert state.obs["obs"].shape == (2, _POLICY_WIDTH)
        assert state.obs["critic"].shape == (2, _CRITIC_WIDTH)
        assert torch.isfinite(state.obs["obs"]).all()
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()
