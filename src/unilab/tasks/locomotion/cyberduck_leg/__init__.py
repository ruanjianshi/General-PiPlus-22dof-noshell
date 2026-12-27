"""Manager-Based CyberDuck Leg task registrations.

The footed CyberDuck variant (asset ``robots/cyberduck-leg``): same torso, head
and 5-DoF leg chain as ``cyberduck-wheel``, but every ankle is a position servo
driving a flat sole pad instead of a velocity servo driving belt-coupled roller
wheels. There are no roller joints, no timing belt and no wheel-velocity channel.

Its contract is **not** interchangeable with the wheeled one:

* action 14 = 14 joint positions (the two ankles are position servos);
* policy observation 61 — the ankle *angle* is observed because a foot joint is
  bounded, unlike a rolling wheel;
* critic observation is per task: 64 for ``CyberDuckLegStandFlat``
  (61 + ``base_lin_vel``), 76 for ``CyberDuckLegWalkFlat`` (61 + ``base_lin_vel``
  + upstream mjlab's four privileged foot terms, critic-only).

Contract documented in ``conf/ppo/task/cyberduck_leg_stand_flat/base.yaml`` and
``conf/ppo/task/cyberduck_leg_walk_flat/base.yaml``.
"""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

# Manager terms shared with the wheeled variant. They carry no roller/wheel
# assumption — a pose command with the mask-preserving reset boundary, a
# per-env IMU mounting-error rotation, and joint friction/damping
# randomization — so the leg owner YAMLs bind them directly instead of
# duplicating ~200 lines. Re-exported here so the shared surface is explicit and
# the leg package does not silently depend on `cyberduck_wheel` internals.
from unilab.tasks.locomotion.cyberduck_wheel.manager_terms import (  # noqa: E402
    CyberDuckImuMisaligned,
    CyberDuckJointFriction,
    CyberDuckPoseCommand,
    CyberDuckPoseCommandCfg,
)

# Only tasks with an owner YAML under conf/ppo/task/cyberduck_leg_* are
# registered, so the registry never advertises a task the config tree cannot
# build.
CYBERDUCK_LEG_SKILL_TASKS = (
    "CyberDuckLegStandFlat",
    "CyberDuckLegWalkFlat",
)

for _task_name in CYBERDUCK_LEG_SKILL_TASKS:
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="mujoco")

# Footed-only terms live in this package's own module (currently none: the leg
# tasks reuse the shared terms above plus the variant-agnostic `gait_terms`
# and `common.manager_terms`). Add them here when a footed-only term appears.

__all__ = [
    "CYBERDUCK_LEG_SKILL_TASKS",
    "CyberDuckImuMisaligned",
    "CyberDuckJointFriction",
    "CyberDuckPoseCommand",
    "CyberDuckPoseCommandCfg",
]
