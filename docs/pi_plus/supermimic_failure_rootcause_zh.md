# SuperMimic 失败片段根因分析（对照上游）

分析对象：`logs/supermimic/PiPlusSuperMimic/2026-12-21_12-46-46_optimized_big_2048_mujoco/`
（M4 16GB，2048 env，12000 iter，`norm_return=0.549`，117 段中 14 段失败）

## 1. 结论

**主因不是网络太小，也不是训练量不足，而是上游的成功机制没有启用。**

三条独立证据：

| 候选原因 | 证据 | 判定 |
|---|---|---|
| 网络配置不够 | WM 从 256→512→1024 三次放大，`norm_return` 只从 ~0.53 到 0.549 | ❌ 不是主因 |
| 训练量不够 | 61.5M sim steps；7000→12000 步仅 +0.003 | ❌ 已饱和 |
| 任务设计（上游机制缺失） | **6 个上游机制全部关闭，一条都没开过** | ✅ **主因** |

## 2. 最关键的发现：上游机制全部关闭

检查全部 6 个历史 run 的 `args.json`，`exam_frac` 与 `fail_penalty` **始终为 0**：

```
2026-12-20_23-27-05_mujoco      exam_frac=0.0 fail_pen=0.0 wm=[256,256,256]
2026-12-21_01-06-35_..._partial exam_frac=0.0 fail_pen=0.0 wm=[256,256,256]
2026-12-21_01-16-31_mujoco      exam_frac=0.0 fail_pen=0.0 wm=[256,256,256]
2026-12-21_12-19-49_optimized   exam_frac=0.0 fail_pen=0.0 wm=[512,512,512]
2026-12-21_12-27-23_optimized   exam_frac=0.0 fail_pen=0.0 wm=[512,512,512]
2026-12-21_12-46-46_optimized   exam_frac=0.0 fail_pen=0.0 wm=[1024,1024,1024]
```

而上游 SuperMimic（BlinkMimic2）的核心设计正是这两项：

### `exam_frac`（考试机制）

`src/unilab/tasks/supermimic/manager_terms.py` 第 610 行 `configure_exam_margin`：
把最后 `exam_frac × num_envs` 个环境划为"考场"，从第 `exam_start_iter` 步开始，
这些环境**从片段首帧起跑完整片段、不允许提前终止**，用 EMA 策略采集。
专门用来暴露"看起来活着但跟不上"的策略。

### `exam_margin`（frontier 练习）

`manager_terms.py:122` `sample_frontier_frames`：
按每个片段的 EMA 失败率重选考场片段，并把 `frontier_frac` 比例的练习起点
放在**失败帧前 50 帧到片段末尾**——直接对着失败点练。

### `fail_penalty`（失败惩罚）

`training/kernels.py:117`：`actor_rewards = rewards - fail_penalty * dones`。
对 imagined 轨迹里的提前终止直接扣分。BlinkMimic2 用 3.0。

**这三项合起来构成"针对弱片段自适应加权"的闭环。全关掉之后，策略只能靠
均匀采样推进，弱片段永远得不到额外关注。**

## 3. 数据佐证：失败片段确实有系统性特征

### 采样公式先天偏向简单片段

`manager_terms.py:87`：

```python
return 0.5 / bin_G.numel() + 0.4 * soft + 0.1 * bin_w_avg / bin_w_avg.sum()
```

**50% 概率均匀随机**（不管难易），40% 按回报 EMA 加权，10% 按历史权重。
弱片段的 start bin 回报低，`soft` 权重虽高，但被 50% 均匀项稀释。

### 失败率与片段特征强相关

按关节速度分档（`joint_vel_abs_max`）：

| 档位 | 失败率 |
|---|---:|
| 低 <20 rad/s | **2.3%** (1/43) |
| 中 20–30 | 18.4% (7/38) |
| 高 30–40 | 20.8% (5/24) |
| 极高 >40 | 8.3% (1/12) |

按时长分档：

| 档位 | 失败率 |
|---|---:|
| 短 <20s | **0.0%** (0/38) |
| 中 20–40s | 16.7% (13/78) |
| 长 >40s | 100% (1/1) |

按位移（跑动类）：

| 档位 | 失败率 |
|---|---:|
| 原地 <0.5m | 14.7% (5/34) |
| 中 0.5–2m | 6.2% (4/65) |
| **远 >2m** | **27.8%** (5/18) |

失败片段集中在：**高动态、长时长、大位移**。这正是"均匀采样 + 无失败惩罚"
最容易忽略的区域。

## 4. 网络放大不是解药（实测）

M4 上的三次放大记录：

| wm_hidden | norm_return |
|---|---:|
| [256,256,256] | ~0.53（早期配置） |
| [512,512,512] | 0.542 |
| [1024,1024,1024] | **0.549** |

WM 参数量从 ~0.4M 涨到 2.27M（5.7×），收益只有 +0.02。
**瓶颈在数据分布，不在表达容量。**

本地实测的上游宽网络（2048×3，8.74M 参数）在本机 mjwarp 上可正常运行，
4096 env × 10 iter 约 10.8 秒，显存 15GB 打满但不 OOM。

## 5. 上游成功经验的完整清单

当前配置已对齐的部分（已核对 `config.yaml`）：

| 参数 | 值 | 状态 |
|---|---|---|
| `num_envs` | 4096 | ✅ |
| `iterations` | 8000 | ✅ |
| `utd` | 0.4 | ✅ |
| `horizon` | 32 | ✅ |
| `z_dim` | 32 | ✅ |
| `wm_hidden` | [2048,2048,2048] | ✅ 已改 |
| `policy_hidden` | [2048,1024,512,256] | ✅ |
| `wm_window` / `wm_batches` | 8 / 5 | ✅ |
| `wm_batch` / `pi_batch` | 2048 / 2048 | ✅ |
| `lr` / `pi_opt` / `wm_opt` | 4e-4 / muon / muon | ✅ |
| `pi_ema` | 0.995 | ✅ |
| `critic_epochs` / `minibatches` | 5 / 4 | ✅ |
| `amp` / `compile` | bf16 / true | ✅ |

**仍缺的部分（必须显式开启）**：

| 参数 | 上游值 | 当前 | 作用 |
|---|---|---|---|
| `exam_frac` | 0.5 | **0.0** | 划出考场环境专攻完整片段 |
| `exam_margin` | true | **false** | 按失败率重选考场 + frontier 练习 |
| `fail_penalty` | 3.0 | **0.0** | imagined 失败扣分 |
| `frontier_frac` | 0.5 | 0.5 | frontier 起点比例（已对） |
| `fail_ema` | 0.7 | 0.7 | 失败率 EMA（已对） |
| `exam_start_iter` | 4000 | 4000 | 考场启动步（已对） |

## 6. 训练指令

### 方案 1：完整上游配方（推荐，先跑这个）

```bash
cd /media/sunteng/B6BA-BC4D/UniLab

./scripts/tools/usb_detached_run.sh train-bg --algo supermimic \
  --task pi_plus_supermimic --sim mjwarp \
  algo.exam_frac=0.5 \
  algo.exam_margin=true \
  algo.fail_penalty=3.0 \
  algo.exam_start_iter=4000 \
  algo.frontier_frac=0.5 \
  algo.fail_ema=0.7
```

预期：8000 iter 约 1.6 小时（本机 4096 env 实测 722 ms/iter）。

### 方案 2：分步对照（诊断用）

先只开 `fail_penalty`，验证它是否改善 `ep_ret_norm`：

```bash
./scripts/tools/usb_detached_run.sh train-bg --algo supermimic \
  --task pi_plus_supermimic --sim mjwarp \
  algo.fail_penalty=3.0 \
  training.log_dir=logs/supermimic/PiPlusSuperMimic/exp_failpen
```

### 方案 3：周期评估（配合上面任一个）

训练时每 2000 步已有 checkpoint（`ckpt_every=2000`）。跑完后批量评估：

```bash
# 逐个 checkpoint 评估，找出综合最优
for ck in 2000 4000 6000 8000; do
  ./scripts/tools/usb_detached_run.sh eval --algo supermimic \
    --task pi_plus_supermimic --sim mjwarp --load-run -1 \
    algo.checkpoint=$ck training.log_dir=<run_dir>
done
```

## 7. 需要盯住的指标

训练开始后重点看这三个：

| 指标 | 含义 | 期望 |
|---|---|---|
| `ep_ret_norm` | 单 episode 归一化回报 | **应保持正值**；若转负说明策略在"活着"而非"跟上" |
| `term_frac` | 提前终止比例 | 开 exam 后应回升（考场不允许提前终止被排除统计） |
| `imag_survival` | imagination 存活率 | 已 0.98，过高说明想象太乐观，`fail_penalty` 会压制它 |

`sim_rew` 停在 0.50 是**正常的**（它是全环境每步均值，被大量简单步稀释），
不要用它判断好坏。

## 8. 风险与注意

1. **`exam_frac=0.5` 会用掉一半环境做考场**，有效练习环境减半。若显存或精度
   出问题，先降到 0.25。
2. **`fail_penalty=3.0` 可能过强**，导致策略过度保守（`imag_survival` 骤降）。
   若 `ep_ret_norm` 变成大幅负值，先降到 1.0。
3. 本机 mjwarp 在 4096 env 下 `nconmax/njmax` 已调到 48/200（`mjwarp.yaml`
   已改），**不要改回 96/400，会 OOM**。
4. 训练前必须 `./scripts/tools/usb_detached_run.sh prepare`，确保镜像与 U 盘代码一致。
5. **考场行数与片段数**：`exam_frac × num_envs` 可以大于动作库的片段数
   （当前 120 段）。4096 env × `exam_frac=0.5` 即 2048 个考场行，远多于
   120 个片段，这是正常配置；margin 模式会按失败率优先级循环选取片段，
   而不是报错。该情况此前会直接抛
   `SuperMimic exam row count ... exceeds the clip count`（见第 9 节）。

## 9. 已修复：margin 考场行数超过片段数时崩溃（2026-12-25）

**症状**：按本文档第 6 节「方案 1：完整上游配方」执行

```bash
algo.exam_frac=0.5 algo.exam_margin=true algo.fail_penalty=3.0 ...
```

在 4096 env 上训练无法启动，第一个 iteration 就抛
`ValueError: SuperMimic exam row count 2048 exceeds the clip count 120`。
也就是说，本文档推荐的两项核心机制组合起来根本跑不起来。

**根因**：`manager_terms.py` 的 `_write_exam_clip_table` 用
`torch.topk(margin, k=num_rows, ...)` 一次性选出考场片段，并显式拒绝
`num_rows > num_clips`。这个约束只在旧的小动作库（片段数 ≥ 考场行数）
下才成立；动作库扩到 120 段而 `exam_frac=0.5` × 4096 env 之后必然越界。
非 margin 的轮转路径（`_exam_start_frames` 的 cursor 分支）本来就能处理
考场行数多于片段数，所以只有 margin 模式受影响。

**修复**：改为按 margin 优先级稳定排序后循环取前 `num_rows` 个——
考场行数 ≤ 片段数时与旧行为逐位一致（每片段至多一个考场），超出时
优先级列表回绕重复。回归测试见 `tests/tasks/test_supermimic_exams.py`。
