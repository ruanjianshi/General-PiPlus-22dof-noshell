# SuperMimic 架构移植（pi_plus 任务）

本文记录把 Motphys 的
[Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)（Apache-2.0，0.2.0）
移植进 UniLab、并适配到本地 **Mini Pi Plus（pi_plus）** 机器人与参考动作库的结果。

## 1. 目录结构

```text
src/unilab/tasks/supermimic/
├── __init__.py            # 原 unisupermimic 库公开 API（惰性导出）
├── config.py              # SuperMimicConfig、RunConfig
├── inference.py           # 观测历史与推理 actor
├── runtime.py             # CapturedUpdate / RunningNorm / 探索噪声等
├── contracts/             # StateCodec、FloatingBaseCodec、MdpBase、记录 schema
├── models/                # WorldModel、Policy、JointTokenPolicy、Critic、MuonAdam
├── training/              # SuperMimicLearner、replay、CUDA graphs、logger
├── robot.py               # pi_plus 关节/跟踪 body/碰撞 geom/增益与 action scale
├── kinematics.py          # PiPlusKinematics：含固定连杆（腕）的可微 FK
├── motion.py              # MotionLib：29 列 pi_plus CSV（22 关节，30→50 Hz）动作库
├── mdp.py                 # 可微 MDP 头（观测 72 维、目标 59×K、上下文 26 维）
├── manager_terms.py       # SuperMimicCommand / Action / 事件 / 奖励 / 终止 term
├── env.py                 # SuperMimicManagerBasedRlEnv + make_supermimic_env
├── architectures.py       # mlp / joint 策略架构注册表
├── sim2sim.py             # 策略 I/O 契约快照与跨后端校验
├── asset_paths.py         # pi_plus MJCF / 场景路径解析
├── config_utils.py        # 共享 env override / 动作库计数 / conf 路径
├── evaluate.py            # 确定性全库评估、checkpoint 监视、viser 播放会话
├── render.py              # 参考 ghost + 策略对照 MP4 渲染
└── registry.py            # 注册任务 PiPlusSuperMimic

src/unilab/scripts/train_supermimic.py      # Hydra 训练入口（CLI 自动发现）
src/unilab/conf/supermimic/
├── config.yaml                             # 算法/训练配置
└── task/pi_plus_supermimic/
    ├── base.yaml                           # 场景、观测、动作、奖励、终止与 447 段动作列表
    ├── mujoco.yaml                         # 本机已验证
    ├── mjwarp.yaml                         # GPU 后端配置（含 autoreset_cuda_graph）
    └── motrix.yaml                         # 配置占位（未在本机验证）
```

原有 `unisupermimic` 库无任何 UniLab 依赖，移植时仅把包名改为
`unilab.tasks.supermimic`；G1 参考任务（`unisupermimic_g1` 的
`env.py / mdp.py / manager_terms.py / motion.py / kinematics.py / robot.py /
architectures.py / sim2sim.py`）被改写为 pi_plus 版本。

## 2. 相对 G1 参考任务的适配

| 项目 | G1（上游） | pi_plus（本移植） |
|---|---|---|
| 关节数 | 29 | **22**（左腿 6 + 左臂 4 + 右腿 6 + 右臂 4 + `head_yaw`/`head_pitch`；腕固定） |
| State 维度 | 71 | **57** = 13 + 2×22 |
| 观测 `obs_dim` | 93 | **72** = gravity 3 + angvel 3 + q 22 + qd 22 + a_prev 22 |
| 目标每帧 `GOAL_FRAME_DIM` | 73 | **59** = posΔ3 + rot6d 6 + v_local 3 + w_local 3 + q 22 + qd 22（窗口 10 帧 = 590） |
| 上下文 `XI_DIM` | 33 | **26** = 摩擦缩放 1 + 关节偏置 22 + 基座 CoM 偏置 3 |
| 跟踪 body | 14 个 G1 link | 15 个：`base_link`、左右 `hip_roll/calf/ankle_roll`、左右 `shoulder_roll/elbow/wrist`、`head_yaw_link/head_pitch_link` |
| 碰撞 geom | `*_collision*` | pi_plus.xml 的 35 个命名碰撞 geom（`base_geom_0..4`、`head_*_geom`、`*_geom*`） |
| 物理资产 | `supermimic.xml` / `scene_supermimic.xml` | 复用已移植的 `assets/robots/pi_plus/{pi_plus.xml,scene_flat.xml}` |
| 默认姿态 | keyframe `stand` | keyframe `home`（AMP 训练初态，`default_q` 来自该 keyframe） |
| 仿真步长 | sim_dt 0.005 | **sim_dt 0.002**（ctrl_dt 仍为 0.02，10 substeps） |
| action scale | `0.25·effort/kp(armature)` | `0.25 × effort / kp`：腿 0.0625、踝 0.0833、臂 0.1667（kp 80/60/30，effort 20 Nm），头 0.25×3/10 = **0.075**（kp 10, effort 3 Nm） |
| 运动库 | 40 段 LAFAN1 CSV（36 列） | **447 段** pi_plus CSV（29 列，22 关节含头部 0/0），来自 `assets/motions/pi_plus/csv`（LAFAN1 77 + 旧 AMP/BeyondMimic 35 + 风格库 181 + supermimic 82 + blinkmimic 52 + 其余 20；见第 3.1 节） |

运动学实现修正：`PiPlusKinematics` 与 G1 版的关键区别是包含**无关节的固定
body**（`l_wrist_link` / `r_wrist_link` 焊在肘部），否则跟踪 body 中的手腕会缺失；
已与 MuJoCo FK 逐项校验（位置/旋转误差 ~1e-7，角速度 ~1e-7）。

MDP 奖励/终止公式与上游一致：跟踪项（body 位置/姿态/线速度/角速度 + 0.5×root
位置/姿态）+ action rate − 2×soft joint limit，乘以 `CONTROL_DT=0.02`；
`w_amp`、`w_speed` 默认 0（与上游默认配置相同）；终止为 root 高度误差 >0.25 m
或倾斜 `|Rzz差|>0.8`，另有 500 步超时与 clip 末帧终止。

## 3. 训练

依赖已同步（本机需执行过一次 `uv sync --extra mujoco` 安装 MuJoCo 4.1 与
mjbatch；`uv` 的 `.venv` 若受 Anaconda `.pth` 规则影响，可在命令前加
`PYTHONPATH=src`）：

```bash
# 单卡 GPU（Linux CUDA）默认配方：mjwarp，4096 envs，8000 iterations
uv run train --algo supermimic --task pi_plus_supermimic --sim mjwarp

# CPU 后端训练（mjwarp 需要 CUDA）
uv run train --algo supermimic --task pi_plus_supermimic --sim mujoco

# 小规模冒烟（本机已验证 1 轮 CPU 训练）
uv run train --algo supermimic --task pi_plus_supermimic --sim mujoco \
  training.device=cpu algo.num_envs=2 algo.iterations=1 \
  algo.buffer_steps=64 algo.utd=1.0 algo.horizon=4 algo.z_dim=8 \
  "algo.wm_hidden=[32,32,32]" "algo.policy_hidden=[32,32,32]" "algo.critic_hidden=[16,16]" \
  algo.wm_window=2 algo.wm_batches=1 algo.wm_batch=32 algo.pi_batch=32 \
  algo.critic_epochs=1 algo.critic_minibatches=1 algo.amp=none algo.compile=false \
  algo.critic_update=eager algo.wm_graph=false algo.policy_graph=false \
  algo.optimizer_graph=false algo.collect_graph=false algo.stats_on_device=false \
  algo.log_backend=none env.commands.motion.compile=false
```

- 训练产物（`last.pt`、`ckpt_*.pt`、`run_config.json`、`train_log.csv`、`args.json`）
  写到 `training.log_root`（默认 `logs`）下的 `<task_name>/<时间戳>_<backend>/`
  目录。
- `training.device: null` 为新增显式覆盖项（`cpu` / `cuda:0` / `mps`）；
  未设置时沿用 `get_default_device()`。注意本机 Apple MPS 上自定义 Muon
  优化器会触发 `Placeholder storage has not been allocated on MPS device`，
  macOS 冒烟请用 `training.device=cpu`；Linux CUDA 不受影响。
- 动作/观测维度契约：`obs_dim=72`、`action_dim=22`、`goal_dim=590`
  （`goal_frames=10`）、`history_length=10`、`context_dim=26`。可在
  `config.yaml` 与 `task/pi_plus_supermimic/base.yaml` 中覆盖；
  `algo.gamma` 必须与 `env.commands.motion.gamma` 相同（0.99）。
- 动作目标：`target = default_q(home) + xi关节偏置 + action_scale ⊙ action`（22 维：20 肢体 + head_yaw/head_pitch；头部参考目标在动作库中为 0，受 tracking 奖励约束保持参考姿态）。
- 课程/重置：按 1 秒 bin 的回报 EMA 自适应采样起始帧（`bin_G` /
  `bin_w_avg`），reset 时随机化 root 位姿/速度（可 `reset_noise` 关闭）、
  关节偏置、摩擦缩放（0.3–1.2）与基座 CoM 偏置；完整支持上游的 exams 钩子
  （`enable_supermimic_exams` 等）。
- 策略架构 `algo.policy_type=mlp|joint`（`joint` 为 Joint Attention 策略，
  需 `env.commands.motion.goal_frames` 存在；本移植未单独跑 joint 训练，仅保留
  架构注册与形状推断）。

### 3.1 447 段动作库的现实（b7c5fef 之后）

`base.yaml` 的 `motion_files` 现在与 `assets/motions/pi_plus/manifest.json`
逐项一致，共 **447 段**（1,300,754 个 50 Hz 帧 ≈ 433.6 分钟，26,255 个 1 秒 bin）。
分组（按 `manifest.json` 的 `source_project` 判定，与 UFO 的
`motion_metadata.motion_source_group` 同源）：

| 组 | 段数 | bin 数 | 起始 bin 占比 | 每关节幅度均值（rad） |
|---|---:|---:|---:|---:|
| supermimic（`sm_original__*` + `sm_mirror__*`） | 82 | 17,660 | 67.3% | 0.299 |
| blinkmimic（踢/打/鹅步） | 52 | 4,867 | 18.5% | 0.217 |
| lafan1 | 77 | 2,618 | 10.0% | 0.277 |
| style_library（`sl_*`，8 风格 × 12 方向） | 181 | 700 | 2.7% | 0.072 |
| 其余（other / zh / beyondmimic_old / gmr_extra） | 55 | 410 | 1.6% | 0.13–0.22 |

**逐 clip 源帧率（已接线）。** `MotionLib` 把每段动作从源帧率重采样到 50 Hz。
manifest 里 444 段是 30 Hz，3 段是 50 Hz：

| clip | 源帧数 | 真实时长 | 修复前（按 30 Hz） | 修复后 |
|---|---:|---:|---:|---:|
| `bm_fall_and_recover` | 641 | 12.8 s | 1,067 帧 / 21.3 s | 641 帧 / 12.8 s |
| `bm_getup_prone` | 286 | 5.7 s | 476 帧 / 9.5 s | 286 帧 / 5.7 s |
| `bm_getup_supine` | 406 | 8.1 s | 676 帧 / 13.5 s | 406 帧 / 8.1 s |

`bm_fall_and_recover` 是 manifest 中第二长的片段，所以这 3 段被拉长 1.67 倍
会实实在在污染起身类奖励。修复前它们贡献 87 个 bin（占 0.33%）且速度只有
真实值的 0.60 倍；修复后 28 个 bin（0.11%）。`src_fps: 30.0` 仍是 manifest
无语料时的兜底值。

解析直接复用 UFO 的 stdlib-only 叶子
`unilab.tasks.UFO.motion_metadata.motion_source_fps_map`（一次跨任务包 import；
UFO 侧已有 5 个模块反向依赖 supermimic，故不新增环）。这是已知债务：
该 helper 应迁到 `tasks/` 层的中立模块，本次未做。

**bin 级采样权重：不加。** UFO 的 181 段风格库在那边占 40.5% episode 并被降权
到 0.26，原因是 UFO **按 clip 均匀**采样——风格库段多即占量。SuperMimic 的
机制不同：它按 **1 秒 bin** 采样（`start_bin_probabilities` /
`sample_start_frames`），bin 数正比于时长而非段数。风格库 181 段平均只有
3.9 个 bin（161/181 段 ≤ 2 bin，全库最短），所以它只占 **2.67%** 起始 bin，
反而是**全库占比最低**的组；高幅度 supermimic/lafan1 合计占 77%。

按实际步数加权（起始 bin 一直跑到 clip_end 或 500 步上限）时风格库升到
1.62%，仍远低于其 40.5% 的 clip 占比。低幅度污染也没有出现：
采样加权幅度 **0.283 rad**，`amp<0.08` 的 episode 起点只占 **0.82%**
（UFO 那边被降权前是 40.5%）。再叠加 `0.26` 的 bin 权重只会把风格库压到
0.71% start share、把采样加权幅度从 0.2827 抬到 0.2847（+0.7%），代价却是
8 种走路/跑步风格几乎消失。因此**保持 bin-uniform 采样不变**，也没有引入
`clip_weight_by_group` 的等价物。若以后实验确实需要压低风格库，正确的落点是
`start_bin_probabilities` 的返回上乘一个 per-bin 权重，而不是抄 UFO 的
per-clip 机制。


## 4. 验证、评估与渲染

### 4.1 确定性全库评估（CLI `eval`）

`uv run eval --algo supermimic ...` 会被 UniLab CLI 路由到 `train_supermimic.py`
（`training.play_only=true`），入口再调用 `unilab.tasks.supermimic.evaluate`：
每个 clip 从第一帧开始跑完整片段（无观测/动作噪声），按
`norm_return = 每 clip 回报 / (clip_len-1)*MAX_STEP_REWARD` 汇总，并报告失败 clip。

```bash
# 评估最近一次 run（需要 PYTHONPATH=src 时保留前缀）
uv run eval --algo supermimic --task pi_plus_supermimic --sim mujoco --load-run -1

# 评估指定 run 目录（脚本同样支持直接指定 checkpoint）
uv run eval --algo supermimic --task pi_plus_supermimic --sim mujoco --load-run 2026-12-20_20-53-45_mujoco

# 只评估单个 checkpoint（不经 CLI）
PYTHONPATH=src uv run --no-sync python -m unilab.tasks.supermimic.evaluate \
  --ckpt <run>/ckpt_000001.pt --backend mujoco --num_envs 2 --device cpu --policy_device cpu
```

`make_eval_env` 会从 run 的 `run_config.json` 恢复动作库和任务契约，并做
sim2sim 契约校验；`--device` / 配置 `training.device` 可显式指定 CPU/CUDA。

### 4.2 参考 ghost 对照视频（`render.py`）

`python -m unilab.tasks.supermimic.render` 在 MuJoCo 场景中把策略姿态（实体）与
参考动作（蓝色半透明 ghost，可选 `--global-ghost` 保留参考全局位移）叠加渲染为
MP4（imageio + ffmpeg + Pillow）：

```bash
PYTHONPATH=src uv run --no-sync python -m unilab.tasks.supermimic.render \
  --ckpt <run>/ckpt_000001.pt --backend mujoco --device cpu \
  --clip walk --seconds 4 --fps 25 --output runs/walk_comparison.mp4
```

pi_plus 适配：`comparison_xml` 自动从 `scene_flat.xml` 的 `<include>` 找到
`pi_plus.xml`，复制 `base_link` 根子树并把所有 body/joint/geom 重命名为
`ref_*`、去掉碰撞、改成半透明蓝色；qpos 左右两半按 `model.nq // 2` 切分
（pi_plus 单机 27 维：7 根位姿 + 20 关节），相机参数可选
`--camera-distance` / `--lookat-height`（默认 1.8 / 0.38）。

### 4.3 浏览器播放（viser）

`evaluate.py` 的 `SuperMimicPlaybackSession` 实现 UniLab 1.6.6 的
`PlaybackSession` 协议（`reset` / `advance` / `physics_state` / `info`），
通过 `--viser` 启动浏览器批量回放（需要 `mujoco` 后端与 `viser` 包）：

```bash
PYTHONPATH=src uv run --no-sync python -m unilab.tasks.supermimic.evaluate \
  --ckpt <run>/ckpt_000001.pt --backend mujoco --device cpu --viser \
  --viser_port 8080 --viser_max_envs 16
```

### 4.4 本机实测

参考动作已扩充为 447 段（分组与占比见第 3.1 节），含跌倒起身 `lafan1_fallAndGetUp*` / `lafan1_ground*` / `bm_*getup*`、跳跃 `lafan1_jumps*`、舞蹈 `*dance*`、功夫 `bm_kungfu`、踢球 `bm_*kick*`、blinkmimic 踢打与风格库 8 风格 × 12 方向；转换与地面修正细节见 `docs/pi_plus/pi_plus_asset_zh.md` 第 6 节。

在 `.venv`（Python 3.13 / mujoco 4.1 / mjbatch 0.3.5）与 CPU 上：

- 单轮训练 + 评估：`tests/tasks/test_supermimic_pi_plus.py` 6 项全部通过
  （含 learner 训练 1 轮后调用 `evaluate` 返回 `norm_return` 与
  `per_clip={walk, stand}`，以及 `render_comparison` 生成 MP4）；
- CLI `eval` 对 1 轮 smoke checkpoint 评估成功（117 段动作库时的结果，
  `norm_return=0.5780`，4 个失败 clip 为 `zh_new_*`；447 段库尚未重跑评估）；
- render 生成 `walk` 片段对照 MP4（15 帧 @480x320 实测通过）；
- viser 会话 `reset/advance/physics_state` 接口实测通过（未在本机启动浏览器）。

## 5. 已验证项与未移植范围

已验证（CPU / MuJoCo 4.1，`.venv`）：

- `tests/tasks/test_supermimic_pi_plus.py`：6 项通过（常量与 MJCF 一致、CLI
  路由、MDP 形状与奖励/终止有限、env 发布 `supermimic_state`/`supermimic`
  记录、learner 1 轮 CPU 训练生成检查点并调用 `evaluate`、参考 ghost
  对照视频渲染）。
- CLI：`train --algo supermimic --task pi_plus_supermimic --sim mujoco --cfg job`
  正常组合配置；实际 1 轮 CPU 训练（447 段运动库全量加载，26,255 bin）
  通过并写出 `ckpt_000001.pt`。
- 环境初始化与 step：`s`(2,57)、`xi`(2,26)、`a_prev`(2,22)、`f`、
  `ep_step` 及 transition 的 `s/s1/a/r/done/term/...` 形状正确，动作目标与
  `home` 姿态一致。

未移植（后续按需补齐）：

- `data/boneseed.py`（BONES-SEED 120fps → 50Hz 数据管线）与
  `tools/prepare_*` 资产工具；pi_plus 目前直接使用
  `assets/motions/pi_plus/csv` 的 447 段参考动作（见第 3.1 节）。
- `unilab.tasks.UFO.motion_metadata` 仍是 pi_plus manifest 解析的所有者；
  SuperMimic 为逐 clip 源帧率直接 import 该 stdlib-only 叶子。该 helper 应
  迁到 `tasks/` 层的中立模块（已知债务，本次未做）。
- `motrix` / `mjwarp` 配置仅按上游结构生成，本机未验证；mjwarp 需 Linux CUDA。
- `env.commands.motion.compile` 在本移植默认 `false`（上游默认 true）；
  torch.compile 的 step-path 函数在 CUDA Linux 上可改为 `true`。
- viser 仅验证会话接口，未在本机启动浏览器服务。

## 6. 训练结果与问题记录

- 2048-env 约 10 小时长训的最终评估结果、失败片段和待排查问题见 [supermimic_10h_eval_issues_zh.md](supermimic_10h_eval_issues_zh.md)。
