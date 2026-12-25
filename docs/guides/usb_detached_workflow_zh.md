# U 盘工作流：训练解耦与双机开发

项目放在 exFAT U 盘上，在 **macOS** 与 **Linux** 两台机器间共享（Linux 挂载点
`/media/sunteng/B6BA-BC4D/UniLab`，macOS 通常为 `/Volumes/<卷名>/UniLab`）。直接在这个目录跑训练有两个问题：

1. **U 盘被拔掉/松动，训练立刻中断**。`unilab` 是 editable 安装（`unilab.pth` 指向
   `<U盘>/src`），任务配置里的资产路径又是相对当前目录的（`src/unilab/assets/...`），
   所以进程运行中随时可能再读 U 盘上的源码、XML、mesh 和动作 CSV。
2. **exFAT 建不了 `.venv`**。它不支持符号链接，`uv sync` 会直接失败。

解决方式：把**代码镜像**到本地盘，在镜像里跑训练，产物先写本地，训练结束后再归档回
U 盘对应位置。脚本：`scripts/tools/usb_detached_run.sh`。

## 目录职责

| 位置 | 角色 |
| --- | --- |
| `<U盘>/UniLab` | **事实源**：代码、配置、资产、`logs/` 的最终归档处 |
| `~/unilab-run`（Linux） | **运行镜像**：`src/`、`tests/`、`scripts/` 与配置，训练期间从这里加载 |
| `~/unilab-run-mac`（macOS） | 同上，但路径按主机分开，两台机器的镜像互不覆盖 |
| `<run_root>/venv` | 虚拟环境，针对镜像安装（不是 U 盘），每台机器各一份 |
| `<run_root>/logs/` | 训练产物暂存区 |

镜像内容约 600 MB（`src/` 含 152 MB 机器人资产与 105 MB 动作库），不含 `.git/`、
`deploy/`、`docs/`。

## 常用命令

```bash
cd /media/sunteng/B6BA-BC4D/UniLab

# 1) 首次或代码有改动后：同步镜像 + 环境（约 1-2 分钟）
./scripts/tools/usb_detached_run.sh prepare

# 2) 验证解耦是否成立：把 U 盘挂载点遮蔽后跑 1 迭代
./scripts/tools/usb_detached_run.sh verify

# 3) 训练（参数与 uv run train 完全一致）
./scripts/tools/usb_detached_run.sh train --algo supermimic \
  --task pi_plus_supermimic --sim mujoco algo.num_envs=1024 training.device=cuda

# 长训放后台，然后可以拔盘带走
./scripts/tools/usb_detached_run.sh train-bg --algo ppo \
  --task cyberduck_wheel_roll_flat --sim mujoco

# 4) 查看状态 / 日志
./scripts/tools/usb_detached_run.sh status
tail -f ~/unilab-run/train-bg.log

# 5) 训练结束后：产物归档回 U 盘 logs/（保持 <task>/<run>/ 原布局）
./scripts/tools/usb_detached_run.sh collect
# 归档后清空镜像产物
./scripts/tools/usb_detached_run.sh collect --prune
```

`eval`、`exec` 同理，用于评估和跑任意脚本：

```bash
./scripts/tools/usb_detached_run.sh eval --algo supermimic \
  --task pi_plus_supermimic --sim mujoco --load-run -1
./scripts/tools/usb_detached_run.sh exec python scripts/analyze_offpolicy_trace.py ...
```

## 工作机制与限制

- **为什么必须镜像代码而不是只重定向日志**：editable 安装让 `unilab` 直接指向 U 盘
  源码目录，`prepare` 会断言 `unilab.__file__` 落在镜像内，否则拒绝继续。
- **代码不会自动同步**。改了 U 盘上的代码后要重新 `prepare`；有训练在跑时 `prepare`
  会被锁挡住，避免在进程底下换代码。
- **拔盘后的边界**：
  - 正在跑的训练不受影响（已实测：遮蔽 U 盘路径后 1 迭代训练正常完成）。
  - 你本人的 shell 若 cwd 停在 U 盘目录，拔盘后 cd/ls 会报错，`cd ~` 即可。
  - 训练结束后必须 `collect`，否则产物只在 `~/unilab-run/logs/`，不在 U 盘。
- **大日志**：本仓库 `logs/` 已有 9.7 GB（`logs/rsl_rl_ppo` 单项 8.2 GB）。`collect`
  会整目录同步回 U 盘；空间紧张时先手动清理旧 run，或只 `rsync` 目标 run 子目录。
- **镜像里的 GPU 环境**是完整 CUDA 构建（torch cu130），与 U 盘上的环境独立。

## 对话记录（Claude Code）的携带

**对话记录默认不在 U 盘上**。Claude Code 把 transcript 存在本机：

```
~/.claude/projects/<项目路径slug>/<session-id>.jsonl
```

本项目对应 `~/.claude/projects/-media-sunteng-B6BA-BC4D/`。换机器续对话需要把这份
transcript 带过去，脚本：`scripts/tools/session_sync.sh`。

```bash
./scripts/tools/session_sync.sh push --yes   # 备份到 <U盘>/UniLab/.claude-sessions/
./scripts/tools/session_sync.sh pull --yes   # 在新机器上恢复
./scripts/tools/session_sync.sh list         # 查看已备份会话

# 之后用显式 id 续接，不依赖当前目录
claude --resume <session-id>
```

> **安全警告（重要）**：transcript 是完整对话记录，包括其中出现过的凭证。
> 本仓库的 `~/.claude/settings.json` 把 `ANTHROPIC_AUTH_TOKEN` 放在 `env` 里，该值
> 一旦被打印到对话中，就会随 transcript 一起落盘。推送前请确认对话里没有暴露密钥；
> 若已暴露，**先轮换该 token**，再考虑同步。
>
> `push` / `pull` 不带 `--yes` 会拒绝执行，就是为此。

### 会话结束时自动推送

项目级 `.claude/settings.json` 配置了 `SessionEnd` hook，会话结束（`/clear`、退出、
logout）时自动执行一次推送，无需手动 `push`：

```json
{
  "hooks": {
    "SessionEnd": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"$CLAUDE_PROJECT_DIR\"/scripts/tools/session_sync.sh push --yes >/dev/null 2>&1 || true",
            "timeout": 120
          }
        ]
      }
    ]
  }
}
```

说明：

- 只在**会话结束**触发一次，不是每轮回复触发，避免频繁写 U 盘。
- 失败不影响会话（`|| true`）；U 盘未插入时会静默跳过，下次插入后需手动 `push`。
- 该 hook 让推送变成无人值守，因此上面「明文 token」的风险是**长期有效**的：只要
  项目在这台机器上打开过，每次会话结束都会把 transcript 写到 U 盘。
- `.claude/` 与 `.claude-sessions/` 均已加入 `.gitignore`，不会被误提交。

## 双机开发（macOS + Linux）

两台机器共用同一块 U 盘，但**运行时完全隔离**：各自的镜像和 venv 都在本机。
脚本：`scripts/tools/usb_switch_host.sh`。

### 首次在任一台机器上

```bash
cd /<挂载点>/UniLab
./scripts/tools/usb_switch_host.sh init      # 修 git 权限语义 + 建本机 run root
./scripts/tools/usb_detached_run.sh prepare  # 同步镜像 + 建本机 venv
./scripts/tools/usb_switch_host.sh doctor    # 检查当前环境
```

`init` 做的最重要一件事是 `core.fileMode=false`。exFAT 没有 POSIX 权限位，
开启 fileMode 时 git 会把**全部 1254 个文件**报成模式变更；关掉后只剩真实改动
（实测 1254 → 15）。macOS 上还会设 `core.ignorecase=true`。

### 日常切换

```bash
# 装好 U 盘后
./scripts/tools/usb_switch_host.sh init && ./scripts/tools/usb_detached_run.sh prepare

# 拔盘前
./scripts/tools/usb_switch_host.sh park     # 检查无训练在跑、清 .DS_Store、sync

# 训练结束、带走产物
./scripts/tools/usb_detached_run.sh collect
```

### 两台机器的能力差异

| | macOS | Linux (+NVIDIA) |
|---|---|---|
| 训练镜像 / venv | `~/unilab-run-mac` | `~/unilab-run` |
| GPU 后端 | MPS / CPU | CUDA |
| SuperMimic 完整训练 | ❌ Muon 在 MPS 上不可用（`Placeholder storage has not been allocated`） | ✅ |
| SuperMimic 冒烟 | ✅ 必须加 `training.device=cpu` | ✅ |
| PPO / CyberDuck | ✅ CPU 可跑小配置 | ✅ |
| MuJoCo 交互渲染 | 需 `mjpython` | 直接运行 |

macOS 上跑 SuperMimic 冒烟的正确姿势：

```bash
./scripts/tools/usb_detached_run.sh train --algo supermimic \
  --task pi_plus_supermimic --sim mujoco training.device=cpu \
  algo.num_envs=2 algo.iterations=1 algo.amp=none algo.compile=false \
  algo.critic_update=eager algo.wm_graph=false algo.policy_graph=false \
  algo.optimizer_graph=false algo.collect_graph=false \
  algo.stats_on_device=false algo.log_backend=no_print \
  env.commands.motion.compile=false
```

### 交接清单

| 步骤 | 拔盘前（当前机器） | 插盘后（另一台机器） |
|---|---|---|
| 训练进程 | 已结束（`park` 会检查） | — |
| 产物 | `collect` 归档回 U 盘 | — |
| 镜像 | — | `prepare`（代码有改动时必做） |
| 对话 | `SessionEnd` hook 自动推送 | `session_sync.sh pull --yes` |
| git | `park` | `init` |

### 注意

- **`collect` 是手动步骤**。hook 只负责对话记录，不负责训练产物。
- **镜像不会自动跟随 U 盘代码**。在另一台机器改完代码、拿回来之后，必须重新
  `prepare`，否则训练用的还是旧代码。
- **资产必须在 U 盘上**。`MotionLib` 在 resume 时会重新读取 `csv/` 里的动作文件
  （`manager_terms.py:332` 每次构造都加载），所以「拔盘后从别的副本 resume」会失败。
- 环境变量可覆盖：`UNILAB_USB_ROOT`、`UNILAB_RUN_ROOT`、`UNILAB_VENV`、
  `UNILAB_PYTHON`、`UNILAB_EXTRAS`。
