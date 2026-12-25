"""Contract tests for the CyberDuck Leg stand Manager-Based task.

``cyberduck-leg`` is the footed variant of the CyberDuck family: the same torso,
head and 5-DoF leg chain as ``cyberduck-wheel``, but each ankle is a position
servo driving a flat sole pad instead of a velocity servo driving belt-coupled
rollers. Its contract therefore differs from the wheeled one:

* action 14 = **14 joint positions** (the two ankles are position servos), not
  12 positions + 2 wheel velocities;
* observation 61 / critic 64, because the ankle *angle* is bounded and carries
  real state, unlike a rolling wheel.

These tests pin that contract plus the crouched HOME pose the task resets to.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.registry import ensure_registries

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
LEG_ASSETS = ROOT_DIR / "src/unilab/assets/robots/cyberduck-leg/assets"

_TASK = "CyberDuckLegStandFlat"
_ACTION_WIDTH = 14  # every leg joint incl. the ankle is a position servo
_POLICY_WIDTH = 61  # 3 + 3 + 14 + 14 + 14 + twist 3 + head 4 + body 6
_CRITIC_WIDTH = 64  # policy + base linear velocity

LEG_JOINT_NAMES = (
    "l_hip_yaw_joint",
    "l_hip_roll_joint",
    "l_hip_pitch_joint",
    "l_calf_joint",
    "l_ankle_joint",
    "neck_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "head_roll_joint",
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


def _compose(overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=overrides)


def test_owner_yaml_declares_the_mujoco_leg_task() -> None:
    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])

    assert cfg.training.task_name == _TASK
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.env.scene.model_file == "src/unilab/assets/robots/cyberduck-leg/scene_flat.xml"
    assert cfg.env.scene.default_keyframe_name == "home"


def test_registry_and_yaml_agree() -> None:
    """The registry never advertises a task the config tree cannot build."""
    ensure_registries()
    registered = registry.list_registered_envs()
    assert _TASK in registered
    assert registered[_TASK]["available_backends"] == ["mujoco"]

    from unilab.tasks.locomotion.cyberduck_leg import CYBERDUCK_LEG_SKILL_TASKS
    from unilab.tasks.locomotion.cyberduck_wheel import CYBERDUCK_WHEEL_SKILL_TASKS

    assert _TASK in CYBERDUCK_LEG_SKILL_TASKS
    assert not set(CYBERDUCK_LEG_SKILL_TASKS) & set(CYBERDUCK_WHEEL_SKILL_TASKS), (
        "the two variants must not share registry names"
    )


def test_action_is_fourteen_position_joints_including_the_ankles() -> None:
    """No wheel-velocity channel: this robot has no rollers."""
    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])

    actions = cfg.env.actions
    assert set(actions) == {"joint_pos"}, (
        f"only a position action is expected, got {sorted(actions)}"
    )

    joint_pos = actions.joint_pos
    assert list(joint_pos.actuator_names) == list(LEG_JOINT_NAMES)
    assert joint_pos.scale == pytest.approx(0.5)
    assert joint_pos.preserve_order is True
    assert joint_pos.delay_min_lag == 8
    assert joint_pos.delay_max_lag == 15


def test_observation_keeps_the_ankle_angles() -> None:
    """A foot joint's angle is bounded, so it is part of the 14-D joint_pos term."""
    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])

    for group in ("policy", "critic"):
        observed = list(
            getattr(cfg.env.observations, group).terms.joint_pos.params.asset_cfg.joint_names
        )
        assert observed == list(LEG_JOINT_NAMES)
        assert sum(name.endswith("ankle_joint") for name in observed) == 2


def test_roller_specific_randomization_is_gone() -> None:
    """The wheeled task randomizes roller friction and wheel damping; this one must not."""
    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])

    assert "roller_friction" not in cfg.env.events
    geom_names = list(cfg.env.scene.entities.robot.geom_names)
    assert geom_names == ["l_foot_geom", "r_foot_geom"]
    assert not [name for name in geom_names if "roller" in name]


def test_home_height_matches_the_crouched_keyframe() -> None:
    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])

    assert cfg.reward.base_height.params.target_height == pytest.approx(0.2051)


@needs_mujoco
@needs_assets
def test_home_keyframe_settles_on_both_foot_pads() -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(ROOT_DIR / cfg_model_file()))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for _ in range(750):  # 1.5 s
        mujoco.mj_step(model, data)

    floor = model.geom("floor").id
    touched = set()
    for contact in data.contact[: data.ncon]:
        if floor not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        touched.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))
    assert touched == {"l_foot_geom", "r_foot_geom"}
    assert data.qpos[2] == pytest.approx(0.2051, abs=0.003)


def cfg_model_file() -> str:
    return "src/unilab/assets/robots/cyberduck-leg/scene_flat.xml"


@needs_mujoco
@needs_assets
@pytest.mark.slow
def test_runtime_env_matches_the_leg_contract() -> None:
    pytest.importorskip("torch")
    ensure_registries()

    cfg = _compose(["task=cyberduck_leg_stand_flat/mujoco"])
    override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env = registry.make(_TASK, num_envs=2, sim_backend="mujoco", env_cfg_override=override)
    try:
        assert env.action_space.shape == (_ACTION_WIDTH,)
        assert env.obs_groups_spec == {"obs": _POLICY_WIDTH, "critic": _CRITIC_WIDTH}

        obs, _ = env.reset()
        assert obs["obs"].shape == (2, _POLICY_WIDTH)
        assert obs["critic"].shape == (2, _CRITIC_WIDTH)
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()
