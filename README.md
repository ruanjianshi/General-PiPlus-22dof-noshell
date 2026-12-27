# UniLab Workspace

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

This repository is a robot-learning research workspace built on **UniLab 1.6.6**.
It keeps UniLab's contract-driven, manager-based RL runtime and adds the local
robot tasks, assets, algorithms, deployment packages, tests, and documentation
used in this project:

- **CyberDuck** duck-biped family: `cyberduck-wheel` locomotion / skill tasks
  (stand, drive, side-step, stand-up, forward roll) with PPO training and ONNX
  deployment packages, plus the asset-only `cyberduck-leg` footed variant;
- **HighTorque Mini Pi Plus (pi_plus)** 22-DOF humanoid asset and 447-clip
  reference-motion library;
- **SuperMimic** (`PiPlusSuperMimic`) world-model-guided imitation training,
  evaluation, and rendering;
- **UFO** (`PiPlusUFO`) multi-design behavior foundation model port:
  FB-CPR-Aux, TeCH, I-BFM LOGO, and P-BFM components.

All local deployment packages include preview videos under `deploy/`.

## Repository contents

| Path | Contents |
|---|---|
| `src/unilab/` | UniLab runtime, RL stack, Manager-based task implementations |
| `src/unilab/tasks/locomotion/cyberduck_wheel/` | CyberDuck task terms, roll/reference/symmetry helpers |
| `src/unilab/tasks/supermimic/` | Vendored SuperMimic models, learner, evaluation, and rendering |
| `src/unilab/tasks/UFO/` | UFO shared core and `algorithms/{fb_cpr_aux,tech,ibfm,pbfm}.py` |
| `src/unilab/assets/robots/` | CyberDuck (`cyberduck-wheel`, `cyberduck-leg`) and pi_plus robot XML/URDF assets (large meshes are local, gitignored) |
| `src/unilab/assets/motions/` | Reference motions: 447-clip `pi_plus` manifest plus `cyberduck-wheel` roulade clips (bulk data is local, gitignored) |
| `src/unilab/conf/ppo/task/cyberduck_*` | CyberDuck Hydra task configs |
| `src/unilab/conf/supermimic/` | SuperMimic algorithm and `pi_plus_supermimic` task configs |
| `src/unilab/conf/ufo/` | UFO algorithm and `pi_plus_ufo` task configs |
| `src/unilab/scripts/` | `train_supermimic.py`, `train_ufo.py`, and base UniLab entrypoints |
| `scripts/` | Motion conversion and CyberDuck warmstart tools |
| `deploy/` | CyberDuck deployment packages by variant (`cyberduck-wheel/`, `cyberduck-leg/`), each with contracts and preview videos |
| `docs/` | Topical Markdown docs (`guides/`, `pi_plus/`, `cyberduck/`, `research/`) and Sphinx site |
| `tests/` | Task, environment, asset, and boundary tests |

## Tasks and model additions

### CyberDuck

CyberDuck is the lab's duck biped platform, re-developed from the open
MicroDuck. Two variants share the torso, head and 5-DoF leg topology but have
separate assets and separate policy contracts:

| Variant | Asset | End effector |
|---|---|---|
| `cyberduck-wheel` | `src/unilab/assets/robots/cyberduck-wheel/` | belt-coupled ankle roller wheels (velocity servo) |
| `cyberduck-leg` | `src/unilab/assets/robots/cyberduck-leg/` | wedge foot pad (position servo) |

Registered tasks, by variant:

- **`cyberduck-wheel`**: `CyberDuckWheelStandFlat`, `CyberDuckWheelDriveFlat`,
  `CyberDuckWheelSideStepFlat`, `CyberDuckWheelStandUpFlat`,
  `CyberDuckWheelRollFlat`
- **`cyberduck-leg`**: `CyberDuckLegStandFlat`, `CyberDuckLegWalkFlat`

`cyberduck-leg` (footed) now has two registered tasks:

- `CyberDuckLegStandFlat` — hold the crouched footed stance
- `CyberDuckLegWalkFlat` — velocity-command walking

Its contract differs from the wheeled one (61/64 observations, 14 position
actions including the ankles), so checkpoints are not interchangeable between
variants; see §13.4 of the doc below.

Training uses PPO through the standard UniLab CLI (for example
`uv run train --algo ppo --task cyberduck_wheel_roll_flat --sim mujoco`). The
task contract, reward design, training history, and rollout limits are
documented in [docs/cyberduck/cyberduck_tasks_zh.md](docs/cyberduck/cyberduck_tasks_zh.md)
and the per-task training records under [docs/cyberduck/](docs/cyberduck/).

### pi_plus + SuperMimic

`pi_plus` is a 22-DOF HighTorque Mini Pi Plus humanoid (20 limb joints plus
head yaw/pitch, wrists fixed). The reference-motion library contains 447 clips (433.6 min): 35 AMP, 77 GMR
LAFAN1, 5 BeyondMimic source clips, 82 full-length SuperMimic recordings (+82
mirrors), 52 BlinkMimic kick/punch clips, a 181-clip style library, and locally
retargeted extras.

- Asset and conversion details: [docs/pi_plus/pi_plus_asset_zh.md](docs/pi_plus/pi_plus_asset_zh.md)
- SuperMimic task, training/eval, rendering: [docs/pi_plus/supermimic_pi_plus_zh.md](docs/pi_plus/supermimic_pi_plus_zh.md)

```bash
# Smoke training on CPU
uv run train --algo supermimic --task pi_plus_supermimic --sim mujoco \
  training.device=cpu algo.num_envs=2 algo.iterations=1 \
  algo.buffer_steps=64 algo.utd=1.0 algo.horizon=4 algo.z_dim=8 \
  "algo.wm_hidden=[32,32,32]" "algo.policy_hidden=[32,32,32]" \
  "algo.critic_hidden=[16,16]" algo.wm_window=2 algo.wm_batches=1 \
  algo.wm_batch=32 algo.pi_batch=32 algo.critic_epochs=1 \
  algo.critic_minibatches=1 algo.amp=none algo.compile=false \
  algo.critic_update=eager algo.wm_graph=false algo.policy_graph=false \
  algo.optimizer_graph=false algo.collect_graph=false \
  algo.stats_on_device=false algo.log_backend=none \
  env.commands.motion.compile=false

# Evaluate the latest run on all clips
uv run eval --algo supermimic --task pi_plus_supermimic --sim mujoco --load-run -1
```

### UFO multi-design port

`PiPlusUFO` uses the same pi_plus environment/observation/expert-data stack
with selectable designs via `algo.algorithm`:

| Value | Design | Status |
|---|---|---|
| `fb` (`fb_cpr_aux`) | UFO FB-CPR-Aux baseline (shared critic default) | Trainable / tracking, goal, reward inference |
| `tech` | TeCH temporal-distance representation with dual pretraining | Trainable / tracking and goal inference |
| `ibfm` | I-BFM LOGO hindsight actor objective | Trainable on pi_plus; object-interaction env extension hook |
| `pbfm` | P-BFM depth actor and ERI/heading/velocity components | Components ported; full training requires a depth-enabled task |

```bash
# FB-CPR-Aux
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=fb algo.num_envs=1024 training.device=cuda

# TeCH
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=tech algo.num_envs=1024 training.device=cuda

# I-BFM LOGO
uv run python -m unilab.scripts.train_ufo task=pi_plus_ufo/mujoco \
  algo.algorithm=ibfm algo.num_envs=1024 training.device=cuda
```

See [docs/pi_plus/ufo_pi_plus_zh.md](docs/pi_plus/ufo_pi_plus_zh.md) for the
observation/action contract, algorithm details, checkpoint loading, and
limitations.

## Deployment previews

Deployment packages are grouped by robot variant under `deploy/`:
`deploy/cyberduck-wheel/` (all delivered skills) and, reserved for the footed
variant, `deploy/cyberduck-leg/` (none yet). Each package contains the exported
policy (`policy.onnx`, weights, runner, `contract.json`, `README.md`) and a
`preview.mp4` showing the behavior:

- Forward roll (`deploy/cyberduck-wheel/`): `cyberduck_roll_policy_v1`, `cyberduck_roll_ppo_single`,
  `cyberduck_roll_ppo_v1/v2/v3`, `cyberduck_roll_v1`–`v6` (recommended: `v6`)
- Side-step (`deploy/cyberduck-wheel/`): `cyberduck_side_step_v1`–`v6` (recommended: `v6`, with front and
  3/4 views)
- Stand-up (`deploy/cyberduck-wheel/`): `cyberduck_standup_v1` (four fall orientations)

Full index with direct video links: [deploy/README.md](deploy/README.md).
Note that nominal MuJoCo validation is not hardware validation; read each
package's `README.md` and `contract.json` before deployment.

## Documentation

Local topical documentation is organized under:

- [docs/guides/](docs/guides/) — RL technical guide, Torch/MuJoCo interface, reward audit, FlashSAC DP, RL Panel requirements
- [docs/pi_plus/](docs/pi_plus/) — pi_plus asset, SuperMimic, UFO
- [docs/cyberduck/](docs/cyberduck/) — CyberDuck task overview, roll/side-step/stand-up training records, issue analyses
- [docs/research/](docs/research/) — RoboParty Lab / UFO analysis

The complete index is [docs/README.md](docs/README.md). The upstream UniLab
Sphinx site remains under [docs/sphinx/](docs/sphinx/).

## Tests

```bash
# UFO pi_plus task and algorithms
uv run python -m pytest tests/tasks/test_ufo_pi_plus.py -q

# SuperMimic pi_plus task
uv run python -m pytest tests/tasks/test_supermimic_pi_plus.py -q

# CyberDuck task config and runtime tests
uv run python -m pytest tests/envs/locomotion/cyberduck_wheel/ -q
```

Some tests require local robot assets and converted motion files; they skip
when those assets are not staged. See the pi_plus and CyberDuck docs for asset
provenance.

## Notes and limitations

- Robot meshes under `assets/` and pi_plus CSV/NPZ motions are intentionally
  excluded from Git due to size; keep them staged locally for training and
  evaluation.
- Local macOS training has been validated with CPU/MPS for small smoke runs; the
  full SuperMimic/UFO experiments are intended for CUDA machines.
- P-BFM end-to-end training requires a task providing `depth_image` and ERI
  command observations; I-BFM object interaction requires a task with
  object/contact observations.
- The core UniLab runtime is Apache-2.0. Ported BFM-Zero / UFO / I-BFM / P-BFM
  material follows upstream CC BY-NC 4.0 terms and is included for research and
  non-commercial use; refer to the individual documentation and upstream
  licenses.

## Upstream

This workspace builds on [UniLab](https://github.com/unilabsim/UniLab)
(Apache-2.0; see [LICENSE](LICENSE)), with contributions from the local
CyberDuck, SuperMimic, and UFO research work. Upstream documentation:
<https://unilabsim.github.io/UniLab-doc/>.
