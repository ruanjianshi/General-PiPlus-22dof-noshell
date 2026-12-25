"""Manager-Based CyberDuck task registrations.

CyberDuck is the lab's re-development of the open MicroDuck duck biped. It ships
as two variants that share the torso, head and 5-DoF leg topology but differ in
the end effector (assets: ``robots/cyberduck-wheel`` and ``robots/cyberduck-leg``).

Every task registered here runs on the **wheeled** variant: 15 servos (4 per leg
+ 4 head + mouth), each ankle driving two belt-coupled roller wheels. They share
one observation/action contract so policies can be hot-swapped between tasks; the
contract is documented in ``conf/ppo/task/cyberduck_wheel_stand_flat/base.yaml``.

The legged variant is asset-only for now — no task registered — and its contract
differs (14 position actions including the ankle, 61/64 observations). Its
suggested contract is documented in ``docs/cyberduck/cyberduck_tasks_zh.md`` §13.4.
"""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

# Only tasks with an owner YAML under conf/ppo/task/cyberduck_* are registered;
# the planned recovery / roll / omni skills join this tuple together with their
# config, so the registry never advertises a task the config tree cannot build.
CYBERDUCK_SKILL_TASKS = (
    "CyberDuckWheelStandFlat",
    "CyberDuckWheelDriveFlat",
    "CyberDuckWheelSideStepFlat",
    "CyberDuckWheelStandUpFlat",
    "CyberDuckWheelRollFlat",
)

for _task_name in CYBERDUCK_SKILL_TASKS:
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_manager_based_rl_env, sim_backend="mujoco")

__all__ = ["CYBERDUCK_SKILL_TASKS"]
