# UFO pi_plus 训练失败诊断与消融

记录 pi_plus UFO FB-CPR-Aux 第一次完整训练（8000 迭代）失败的原因、诊断方法
和消融验证结果。

> **2026-12-23 更正 — 根本原因是环境 bug，不是超参。**
>
> `UFOCommand` 没有声明 `tensor_body_names`，Manager 因此不编译场景读计划
> （`scene.read_plan is None`），`UFOCommand.state()` 一路回退到
> `motion.ref_state(self.f)`。后果是：策略观测、privileged observation、
> 判别器输入、aux 奖励**全部来自参考轨迹本身**，仿真状态从未进入训练回路。
>
> 实证：把 0 号关节强推到 +1 保持 25 步，真实仿真 `|sim−ref|` 涨到 0.995 rad，
> 而 `state()` 报告的差值恒为 0.0000。
>
> 这直接解释了本文档下面记录的所有"怪现象"——`disc_loss` 塌陷、`Q_discriminator`
> 一路下滑到 -282、actor 对 `z` 零响应：判别器看到的专家样本和策略样本完全
> 相同，它在拟合一个处处相等的目标，所以必然塌；`reg_coeff=0.2` 的消融只是在
> 补偿这个 bug，结论作废。
>
> 修复：`UFOCommand` 增加 `tensor_body_names` 与 `bind_read_phase()`，与
> SuperMimic 的做法一致；回归测试见
> `tests/tasks/test_ufo_pi_plus.py::test_ufo_state_reads_simulation_not_reference`。
>
> 下文保留为诊断方法的记录（探针确实有效，正是它们暴露了矛盾信号），但**病因
> 结论以本节为准**。

## 1. 现象：损失健康但策略失效

Run `2026-12-23_11-14-08_mjwarp`，4096 env × 8000 迭代，5.0 小时：

| 指标 | 起始 | 结束 | 表面判读 |
|---|---:|---:|---|
| `fb_loss` | 35079 | -12241 | ✅ 收敛 |
| `disc_loss` | 0.544 | 0.044 | ✅ 下降 |
| `Q_fb` | 8.67 | 39.7 | ✅ 上升 |
| `Q_discriminator` | -5.97 | **-282.4** | ⚠️ 持续下滑 |
| `actor_loss` | 6.86 | 4098 | ⚠️ 增长 600× |

`fb_loss` 分量（summary.json 实测）：`fb_offdiag=572.8`、`fb_diag=-423.6`、
`100×orth_loss=-12390`。表示学习部分确实收敛了。

## 2. 真正的问题：动作饱和

UFO 自带的 `unilab/tasks/UFO/evaluate.py` **只读取 checkpoint 元数据，不做任何
rollout**，因此损失曲线是唯一可见信号。为此写了两个探针：

- `scripts/tools/ablate_ufo.py` — 检测 actor 是否响应 latent prompt `z`
- `scripts/tools/eval_ufo_tracking.py` — 在真实环境里测量跟踪误差

诊断结果：

```
用 8 个不同专家 prompt + 1 个随机 prompt 驱动同一个 actor：
action_std_across_prompts = 0.0
max_range_across_prompts  = 0.0
saturated_fraction        = 1.0
responsive                = false
```

**actor 对 `z` 零响应，全部动作顶在 ±1。**

### 病因链

`networks.py:225`：

```python
mu = torch.tanh(self.policy(embedding))
```

输出层没有小初始化。`actor_loss`（`fb_cpr_aux.py:700-706`）：

```python
actor_loss = -q_discriminator.mean() * reg_coeff * weight \
             - q_aux.mean() * reg_coeff_aux * weight \
             - q_fb.mean()
```

其中 `weight = |q_fb|.mean()`（`scale_reg=True`）。按结束值代入：
`q_disc=-282`、`q_fb=39.7`、`reg_coeff=0.05` → discriminator 项约 561，
占总损失的 93%。

优化过程把预激活值推到 tanh 的平坦区 → 梯度趋零 → actor 失去调整能力 →
对 `z` 无响应。**`reg_coeff` 太弱，discriminator 项主导但方向是「避免被判别」
而非「像专家」。**

## 3. 指标缺陷（重要）

评估脚本本身有过三个缺陷，都会产生**看起来合理但完全错误**的数字。按发现顺序：

### 3.1 未区分度：原始 MSE 主要反映参考动作幅度

| 状态 | joint_pos_mse |
|---|---:|
| 零动作（完全不动的机器人） | 0.1917 |
| 训练 8000 迭代的策略 | 0.1935 |

原始 MSE 主要反映参考动作自身的幅度，与策略无关。

### 3.2 单位错配：`dof_pos` 是偏移量，不是绝对角度

`tasks/UFO/obs.py:state_components` 返回 `"dof_pos": joint_pos - default_q`，
是**相对默认位姿的偏移**；而 `motion.ref_state()` 返回**绝对**关节角。
直接相减等于拿偏移量和绝对角比，误差恒等于 `|default_q|`，与策略无关。

正确做法：`sim_q = obs[:22] + default_pose`，归一化分母用"冻结在默认位姿
的机器人"的误差 `mean((default_pose - ref_q)**2)`，这样 **1.0 精确等于"不动"**。
实测零动作基线 = 0.983，验证了这个自洽性。

### 3.3 输入分布错配：`history_actor` 被喂成全零

actor 的输入是 `ACTOR_KEYS = ("state", "last_action", "history_actor")`，
其中 `history_actor` 是 288 维的 4 帧历史。评估脚本原先硬编码
`torch.zeros(1, 288)`，这是训练中从未出现的输入分布，会让策略输出完全失真：

| 输入 | `joint_pos_normalised` | `joint_vel_mse` | `gravity_mse` | 结论 |
|---|---:|---:|---:|---|
| 全零历史 | 1.44 | 30.1 | 1.43 | **比不动还差** ❌ |
| 真实历史 | **0.64** | **7.0** | **0.64** | 优于基线 ✅ |

**因此**：任何"训练后比不动更差"的分结论，必须先排除这个输入错配。
`eval_ufo_tracking.py` 和 `ablate_ufo.py` 现已用 `HistoryBuffer` 复现真实历史，
评估脚本新增 `--with-zero-baseline` 直接给出零动作下限。

## 4. 消融验证（**已作废**，见文首更正）

> 本节所有数字都是在 `read_plan` 缺失的环境下测的，因此**不能用于选超参**。
> 当时"`reg_coeff` 调大打破饱和"的结论只是掩盖了判别器输入退化的症状。
> 保留原文仅作方法论参考。

各 1500 迭代、1024 env，用 `ablate_ufo.py` 判定：

| 配置 | `action_std` | `saturated_fraction` | `responsive` |
|---|---:|---:|---|
| 基线（`reg_coeff=0.05`, `stddev_clip=0.3`）8000 iter | 0.000 | 1.000 | ❌ |
| A：`reg_coeff=0.2` | 0.560 | 0.662 | ✅ |
| B：`reg_coeff=0.2` + `stddev_clip=1.0` | **0.700** | **0.449** | ✅ |

1500 迭代时 `joint_pos_normalised = 0.594`，即「比不动作好 40%，但离有效跟踪
还差一半」——迭代数不足，需要完整 8000 迭代。

## 5. 复现与判据

**修复后先用上游默认超参跑基线**（`reg_coeff=0.05`、`stddev_clip=0.3`），
不要沿用第 4 节在污染环境里调出来的值：

```bash
# 训练（修复 read_plan 之后）
./scripts/tools/usb_detached_run.sh train --algo ufo --task pi_plus_ufo --sim mjwarp

# 判断 actor 是否响应 z（快，约 30 秒）
./scripts/tools/usb_detached_run.sh exec python scripts/tools/ablate_ufo.py --ckpt <path>

# 判断跟踪质量（较慢）
./scripts/tools/usb_detached_run.sh exec python scripts/tools/eval_ufo_tracking.py \
  --ckpt <path> --backend mjwarp --num_clips 6 --steps 80 --with-zero-baseline
```

**验收判据**：

| 指标 | 门槛 |
|---|---|
| `responsive` | 必须 `true` |
| `saturated_fraction` | < 0.5 |
| `beats_zero_baseline` | 必须 `true`（否则等于没学会） |
| `joint_pos_normalised` | < 0.3 才算有效跟踪 |

## 6. 修复后的完整训练结果（2026-12-23 → 24）

Run `2026-12-23_22-49-27_mjwarp`，4096 env × 8000 迭代，7.5 小时，3276 万步，
**全部上游默认超参**（`reg_coeff=0.05`、`stddev_clip=0.3`），只修了 `read_plan`。

### 6.1 损失曲线正常

| iter | `fb_loss` | `disc_loss` | `Q_fb` | `Q_discriminator` | `Q_aux` |
|---:|---:|---:|---:|---:|---:|
| 1000 | -8770 | 0.064 | 642 | -168 | -69 |
| 4000 | -12018 | 0.052 | 980 | -229 | -54 |
| 8000 | -12322 | 0.040 | 1294 | **-259** | -47 |

`Q_discriminator` 从 -168 到 -259，**不再是旧版的 -282 单向塌陷**；
`disc_expert_loss=0.0156` 与 `disc_train_loss=0.0169` 数值接近，
说明判别器终于无法轻易区分专家与策略 —— 这是它该有的状态。

### 6.2 响应性稳定

| ckpt | `action_std` | `saturated_fraction` | `responsive` |
|---:|---:|---:|---|
| 2000 | 0.278 | 0.101 | ✅ |
| 4000 | 0.224 | 0.232 | ✅ |
| 6000 | 0.129 | 0.131 | ✅ |
| 8000 | 0.188 | **0.086** | ✅ |

### 6.3 跟踪质量：单调改善，6/8 片段成功

| ckpt | `norm` | 零动作 | 重力误差 | 速度误差 |
|---:|---:|---:|---:|---:|
| 2000 | 0.889 | 1.042 | 0.661 | 6.43 |
| 4000 | 0.411 | 0.982 | 0.579 | 2.14 |
| 6000 | 0.354 | 1.012 | 0.485 | 2.71 |
| **8000** | **0.351** | 1.033 | **0.384** | **1.60** |

8000 迭代逐片段结果（重力误差 < 0.2 视为保持直立）：

| clip | `norm` | 重力误差 | 判读 |
|---|---:|---:|---|
| `bm_dance1_subject2` | 0.107 | 0.018 | 优秀 |
| `lafan1_fightAndSports1_subject1` | 0.137 | 0.006 | 优秀 |
| `lafan1_dance1_subject3` | 0.162 | 0.011 | 优秀 |
| `runfast_60s` | 0.200 | 0.014 | 优秀 |
| `lafan1_walk1_subject5` | 0.202 | 0.008 | 优秀 |
| `zh_new_zouxiangqian` | 0.412 | 0.020 | 良好 |
| `lafan1_obstacles1_subject2` | 0.625 | 1.598 | 摔倒 |
| `lafan1_obstacles6_subject5` | 0.966 | 1.395 | 摔倒 |

**5/8 片段同时满足 `norm < 0.3` 与直立**（达标片段均值 `norm = 0.162`）。
失败的只有两个 `obstacles`（跳跃/钻障碍）片段。

### 6.4 仍然存在的问题

- **无摔倒终止**：UFO 配置只有 `timeout`，策略摔倒后剩余步数仍进缓冲区。
  `obstacles` 类片段摔倒很可能与此相关。配置注释声称"上游 `terminate_*` 全关"
  在仓库中**找不到任何依据**（无上游 checkout、无 ADR、git 历史只有一个 port 提交），
  应视为未经核实的移植假设。
- 参考相对终止可直接实现（`UFOCommand` 已有 `root_p`/`root_R`/`self.f`）：
  SuperMimic 用 `|ref_p[2]-p[2]| > 0.25` 与 `|ref_R[2,2]-R[2,2]| > 0.8`。
  **注意** `lie_down_init=0.3` 会把 30% 的 reset 强制放在 z=0.15，必须用
  参考相对判据，否则会误杀这些世界。
- 项目自身规范（`docs/guides/reward_design_audit_zh.md`）要求"不能摔倒"由终止
  实现而非软惩罚，UFO 当前配置与此不一致。

## 7. 摔倒终止：试了，证明有害，已回滚（2026-12-24 → 25）

**结论先行：给 UFO 加摔倒终止会让训练明显变差。不要再加。**

### 7.1 动机

原配置只有 `timeout`。SuperMimic 有 `supermimic_termination`（参考相对高度/
倾角）与 `clip_end`，且项目规范要求"不能摔倒"由终止实现。看起来是移植遗漏。

### 7.2 实现

| 终止 | 判据 | `time_out` |
|---|---|---|
| `fallen` | `|ref_p[2]-p[2]| > 0.25` 或 `|ref_R[2,2]-R[2,2]| > 0.8`，且已连续跟踪 5 帧 | false |
| `clip_end` | `f >= clip_end[f]` | true |

grace 门控是必要的：`lie_down_init` 那 30% 的世界一 reset 就躺着，实测高度偏差
0.21 m（未超 0.25 阈值）、但倾角因 -90° 旋转必然超标。门控让"先证明跟得上，
再判定脱离"成立，8 个全躺世界跑 60 步未被误杀。

### 7.3 结果：显著变差

同样 8000 迭代、同样其余配置，用修好的探针（10 clip、100 步、带零动作基线）：

| 配置 | `norm` | 零动作基线 | `beats_zero` | 饱和率@8000 |
|---|---:|---:|---|---:|
| 无终止（baseline） | **0.482** | 1.078 | ✅ | 0.086 |
| 有终止 | **1.553** | 1.103 | ❌ | 0.874 |

跑到 21600 迭代后完全饱和（`responsive=false`、`saturated_fraction=1.000`）。

### 7.4 根因：episode 被切碎

| 配置 | 平均 episode | 中位数 | <50 步占比 | <20 步占比 |
|---|---:|---:|---:|---:|
| 无终止 | 500 | 500 | 0% | 0% |
| 两个终止 | 184.6 | 34 | 68.1% | 25.7% |

最短只有 **2 步**。这直接破坏 UFO 的时序结构：

- `seq_length=8`、`history_length=4` —— 2 步的 episode 里历史窗口几乎全是
  reset 后的零值；
- FB-CPR 判别器对比"策略轨迹片段 vs 专家轨迹片段"，2 步的片段没有信息量。

### 7.5 反思

"缺终止"原本是**从 SuperMimic 类推**得出的判断，没有实验支撑。真正该做的是
先做受控对比，再决定要不要保留。这次是先改后验，代价是一夜训练。

配置里现在只有 `timeout`，并留了注释说明这段历史。
回归测试 `test_ufo_episodes_keep_their_full_horizon` 锁定 500 步上限。

## 8. 顺带修掉的 trainer bug（保留）

> 终止已回滚，但**这个 bug 修复保留**：它是真实缺陷，只是原先被"从不终止"
> 掩盖了。一旦有任何终止（包括将来的设计）都会踩中。

终止一启用，训练立刻崩在 `_step_and_record`：

```
RuntimeError: The size of tensor a (4096) must match the size of tensor b (6)
```

**为什么以前从没出现**：UFO 原先没有任何终止，`done.any()` 永远是 False，
整段 partial-reset 合并代码从未执行过。它有两处缺陷：

1. `env.reset(done_ids)` 返回的是**全宽**观测（整个世界被刷新），原代码却用
   `reset_privileged[done_ids]` 把它索引成子集，再 `torch.where(done[:,None],
   子集, 全宽)` —— 无法广播。
2. `HistoryBuffer.push` 用 `frame.shape[0] == num_envs` 判断"全宽还是已选子集"，
   3 行的 payload 会走进错误分支。

修复：
- 新增 `UFOLearner._scatter_reset_rows(source, done_ids, template)`，统一处理
  "全宽 → 按 id 取" 与 "已是子集 → 原样" 两种形态，其他行数直接报错。
- `HistoryBuffer.push` 改为精确计数匹配（全宽 or `env_ids.numel()`），否则抛错。
- 回归测试：`test_ufo_partial_reset_rows_scatter_into_full_width`。

## 9. 夜间长跑编排

UFO checkpoint **包含优化器状态**（与 SuperMimic 的 `ckpt_*.pt` 不同），
且 `num_seed_steps=10240` 是**环境步**，在 4096 env 下仅约 2.5 迭代 ——
因此从 `last.pt` 续训几乎零代价，可以安全分段。

| 脚本 | 作用 |
|---|---|
| `scripts/tools/ufo_train_until.sh` | 按截止时间链式分段训练，段间从 `last.pt` 续训 |
| `scripts/tools/ufo_overnight.sh` | 等待在跑的训练 → 续训到截止 → 自动跑两个探针并生成报告 |

停顿余量：链式脚本会预留 200 迭代（约 5.5 分钟）的收尾时间。

## 10. 尚未验证

- **`obstacles` 类片段仍有 1/10 摔倒**（无终止时），是否会随着更多迭代改善
- 是否需要重新调 `reg_coeff`（旧结论在污染环境得出，已作废）
- 更多 clip 的覆盖率（本次评估 10 条，全库 120 条）
- 更长的训练是否还会退化（21600 迭代的饱和是终止造成的；无终止条件下
  20000+ 迭代的表现尚未测过）

## 11. 相关脚本

| 文件 | 作用 |
|---|---|
| `scripts/tools/ablate_ufo.py` | 检测 actor 对 `z` 的响应性 |
| `scripts/tools/eval_ufo_tracking.py` | 归一化跟踪误差评估（含 `--with-zero-baseline`） |
| `scripts/tools/ufo_train_until.sh` | 按截止时间链式续训 |
| `scripts/tools/ufo_overnight.sh` | 夜间训练 + 自动评估 + 报告 |
| `tests/scripts/test_ufo_eval_probes.py` | 上述指标的纯逻辑测试 |

## 12. "actor 忽略 z" 的复查（2026-12-25）

### 12.1 结论：这个现象大部分是探针造成的，不是 checkpoint 的性质

`ablate_ufo.py` 原来**只建一个 env、reset 一次**，然后在这个**单一状态**上量
9 个 prompt 的动作散布。UFO 的 reset 有 `lie_down_prob=0.3` 的躺倒初始化，而躺倒
状态下训练好的 actor 本来就退化成"每个 prompt 给同一个饱和动作"。于是同一个
checkpoint 的判定完全由那一次 reset 抽到站着还是躺着决定。

实证（`2026-12-24_22-47-26_mjwarp/last.pt`，连跑 10 次原探针）：

| 运行 | `action_std` | `responsive` |
|---:|---:|---|
| 1 | 1.6e-05 | ❌ |
| 2 | 0.312 | ✅ |
| 3 | 0.313 | ✅ |
| 4 | 0.393 | ✅ |
| 5 | 0.285 | ✅ |
| 6 | 0.439 | ✅ |
| 7 | 0.605 | ✅ |
| 8 | 0.485 | ✅ |
| 9 | 0.046 | ✅ |
| 10 | 0.019 | ✅ |

**同一个文件，9/10 说"响应"，1/10 说"零响应"**，而夜间报告只留了那一次。

按状态分组的实测（128 个 world，每个 world 内换 8 个 prompt）：

| 状态 | `std_across_z` 均值 | 饱和率 |
|---|---:|---:|
| reset 时直立（n=96） | 0.137 | 0.13 |
| reset 时躺倒（n≈32） | 0.133 | 0.23 |
| 旧版 `2026-12-24` run（全程） | — | **0.73–0.93** |

旧版 run 的 checkpoint 在直立状态也明显更饱和（`pre-tanh |pre|` 均值 15.4、
`|mu|>0.99` 占 84%），新版 `2026-12-23` no-termination run 的同一指标是
`|pre|`≈0.6、饱和率 5%。差别来自配置：`2026-12-24_*` 三个 run 都带
`fallen` + `clip_end` 终止，`2026-12-23` 只有 `timeout`（见第 7 节，那两段终止
已被证明有害并回滚）。**终止切碎 episode 才是这一轮饱和的配置原因**，不是
`z` 通路。

### 12.2 探针修复

- `ablate_ufo.py`：`num_states` 个 world、`num_prompts` 个专家 prompt + 
  `num_random` 个随机 prompt，**每个 prompt 在每个状态上都评估**；结论取各状态
  中位数（一个死掉的 world 不能替整个 checkpoint 下结论），并额外报告策略自己
  走 20 步之后的状态阶段。
- `eval_ufo_tracking.py`：改用 `eval_mode` 启动环境（见 §12.3），片段内结束后
  先 reset 再进下一个片段（`auto_reset=False` 契约），env 读出的张量统一转设备。

  `eval_mode` 的净效果（同一 checkpoint、同一后端、同一 8 片段 × 100 步，唯一
  变量是 `eval_mode`；2026-12-24 run 的 `ckpt_008000`、`mjwarp`，各跑 3 次）：

  | `eval_mode` | `mean_joint_pos_normalised`（3 次） | 稳定性 |
  |---|---|---:|
  | false（旧探针） | 0.992 / 1.040 / 1.172（均值 1.068） | 差 |
  | true（新探针） | **0.768 / 0.771 / 0.771**（均值 0.770） | 好 |

  两点结论：

  1. "躺在地上开始"贡献约 **0.30** 的归一化误差（1.068 → 0.770）。
  2. **旧探针本身是非确定性的**：`lie_down_prob=0.3` 让每次 reset 抽到不同比例的
     躺倒 world，所以同一命令重复运行结果散开。因此 §6.3 里的 **0.351 是那一次
     运行的单个抽样，不是可复现基线**——在本 worktree 上重跑旧探针跑同一
     checkpoint（2026-12-23 的 `ckpt_008000`、mujoco）得到 0.243 / 0.332 / 0.473，
     0.351 就落在这一带内。`eval_mode` 之外的历史差异都属于这个抽样噪声。

### 12.3 仍然存在的真实问题（未改）

1. **判别器几乎不看 `z`**：在固定状态上换 8 个 `z`，logit 的 std 只有 0.20；
   固定 `z` 换状态是 2.35。`z` 只贡献约 8% 的 logit 变化。判别器奖励
   （critic 的目标）因此基本是 `g(s)`，actor 拿不到"往哪个 prompt 走"的信号。
   这是 `Discriminator` 输入拼接方式与训练分布的固有性质，上游同样如此，不是
   移植 bug；要改属于算法改动，需要单独 ADR。
2. **FB 一致性损失的 `discount` 广播与上游不同**：上游
   `diff = Ms - discount * target_M`，`(b,) * (P,b,b)` 沿最后一维乘（列 j）；
   本移植 `fb_cpr_aux.py:514-515` 用 `discount.reshape(-1, 1)` 沿第 i 维乘
   （行 i）。对角线（`i==j`）一致，**非对角项不等价**。属于移植差异，尚未做
   受控对比。
3. 回归：`ablate_ufo.py` 的判定门槛（`std > 1e-3`）本身合理，但"单个状态"不再
   够用；测试见 `tests/scripts/test_ufo_eval_probes.py`。
