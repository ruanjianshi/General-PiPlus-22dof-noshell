"""Manager-Based CyberDuck Wheel task registrations.

The wheeled CyberDuck variant (asset ``robots/cyberduck-wheel``): 15 servos, and
each ankle is a velocity servo driving two belt-coupled roller wheels through a
47:36 timing belt, so the roller joints are passive and stay outside the policy
contract.

Contract: action 14 = 12 joint positions + 2 wheel velocities; policy
observation 59 / critic 62. Documented in
``conf/ppo/task/cyberduck_wheel_stand_flat/base.yaml``.

The footed sibling lives in its own package, ``unilab.tasks.locomotion.cyberduck_leg``;
the two contracts are not interchangeable.
"""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

# Only tasks with an owner YAML under conf/ppo/task/cyberduck_wheel_* are
# registered, so the registry never advertises a task the config tree cannot
# build.
CYBERDUCK_WHEEL_SKILL_TASKS = (
    "CyberDuckWheelStandFlat",
    "CyberDuckWheelDriveFlat",
    "CyberDuckWheelSideStepFlat",
    "CyberDuckWheelStandUpFlat",
    "CyberDuckWheelRollFlat",
)

for _task_name in CYBERDUCK_WHEEL_SKILL_TASKS:
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="mujoco")

__all__ = ["CYBERDUCK_WHEEL_SKILL_TASKS"]
