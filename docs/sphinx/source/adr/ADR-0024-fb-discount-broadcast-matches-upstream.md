---
orphan: true
---

# ADR-0024 FB Discount Broadcast Matches Upstream

语言: 简体中文

- Status: Proposed
- Date: 2026-12-27
- Owners: UFO / RL algorithm maintainers
- Supersedes: None
- Superseded by: None

## Context

UFO 的 FB-CPR-Aux learner 从 upstream HT_BFM
(`/home/sunteng/xiaoq/RL_package/Reference/HT_BFM/humanoidverse/agents/fb/agent.py`)
移植而来。upstream 在 `update_fb` 中计算 forward-backward 一致性矩阵的差：

```python
# humanoidverse/agents/fb/agent.py:236-242
Fs = self._model._forward_map(obs, z, action)   # num_parallel x batch x z_dim
B = self._model._backward_map(goal)             # batch x z_dim
Ms = torch.matmul(Fs, B.T)                      # num_parallel x batch x batch
diff = Ms - discount * target_M                 # num_parallel x batch x batch
```

其中 `discount` 由 `humanoidverse/agents/fb/agent.py:170` 生成：

```python
discount = self.cfg.train.discount * ~terminated   # shape (batch,)
```

`terminated` 来自 env wrapper 的 `torch.logical_and(reset, ~time_outs)`
(`humanoidverse/envs/gymnasium_wrapper.py:119`)，沿 env 维是 1-D，逐 sample 取值。
因此 `discount` 的形状是 `(batch,)`，与 `(num_parallel, batch, batch)` 的
`Ms`/`target_M` 相乘时按 PyTorch broadcasting 对齐**最后一个轴**：样本 j 的
discount 乘的是每一行的第 j 列。

UniLab 的移植在
`src/unilab/tasks/UFO/algorithms/fb_cpr_aux.py:523-524` 写成了

```python
discount_col = discount.reshape(-1, 1)
diff = ms - discount_col * target_m
```

它把 `discount` 显式改成 `(batch, 1)`，broadcast 因此落在**行轴** i 上：样本 i
的 discount 乘的是第 i 行的所有列。对角线 (`i == j`) 两种布局结果相同，
off-diagonal 的 FB target 不同：一条 terminated 的样本在上游会把整列清零，
在移植版会把整行清零。FB 的 off-diagonal 一致性项正是训练信号的主体，这个
差异改变了算法语义，而非数值精度问题。

这不是单纯的 bug fix，而是一个稳定的算法契约选择：`update_fb` 的
`discount` 必须按哪个轴解释，决定了一个样本的 terminated mask 在
`F·Bᵀ` 矩阵里作用于「它的列」还是「它的行」。因此先以 ADR 固定契约，再改代码。

## Decision

- `update_fb` 采用 upstream 语义：`diff = ms - discount.reshape(-1) * target_m`，
  即 per-sample discount 乘 `(num_parallel, batch, batch)` 矩阵的**最后一轴**
  （列 j）。实现中保留显式 `.reshape(-1)`，写出「这是 per-sample 向量」的意图，
  避免以后又被误改成列向量。
- 只改这一处。`update_critic` / `update_aux_critic` / `update_shared_critic`
  以及 `update_fb` 的 implicit-reward Q loss 里 `discount.reshape(-1, 1)` 与
  `reward.reshape(-1, 1)`、`next_v` (`num_parallel, batch, 1`) 相乘，那里行轴
  broadcast 是正确的：reward 张量本身就是 `(batch, 1)`，upstream 的
  `aux_reward + discount * next_V`（`agents/fb_cpr_aux/agent.py:230`）形状同理。
  这些保持现状。
- 该契约由
  `tests/tasks/test_ufo_pi_plus.py::test_ufo_fb_discount_broadcasts_along_column_axis`
  固定：对角线在两种布局下相同、off-diagonal 不同、terminated 样本命中的是
  期望的列位置。

## Stable Contracts

- `FBcprAuxAgent.update_fb(..., discount, ...)` 的 `discount` 语义是
  「per-sample 向量，长度等于 `batch`」。当它乘 `(num_parallel, batch, batch)`
  张量时，样本 j 的 discount 作用于第 j **列**。
- FB 一致性 / orthonormality 之外的 TD 目标（critic、aux critic、shared critic、
  implicit-reward Q loss）里 `discount` 是 `(batch, 1)` 的 reward 侧向量，
  与 `(batch, 1)` 的 reward 相加后沿行轴 broadcast。两种用法不得混用。
- 上游参考：`humanoidverse/agents/fb/agent.py:170`（构造）、`:236-242`
  （`Ms` 与 `diff`）。修改该处语义必须同步更新本 ADR。

## Alternatives Considered

- **保留移植版的行轴 broadcast（`discount.reshape(-1, 1)`）：** 拒绝。它让
  terminated 样本清掉一整行 FB target，而 `M = F·Bᵀ` 的行是被采样状态 i、
  列是目标状态 j；discount 属于 (s_j, s'_j) 这条转移，只能落在 j 上。行轴
  语义把「样本 j 结束了」误当成「所有样本对样本 i 的一致性都失效」，与
  upstream 训练结果不一致，且没有任何理由认为它更好。
- **做成配置项（`algo.fb_discount_axis: row|column`）：** 拒绝。两种布局没有
  实证上都更优的证据，暴露开关只会制造两个互不兼容的 checkpoint 语义与两套
  调参历史。ADR 只保留一个契约，避免「可配置」掩盖未解决的选择。若未来真有
  消融需求，应作为新的 ADR supersede 本篇，而不是加一个默认隐藏的开关。

## Consequences

- 修复后 FB off-diagonal loss 的数值与梯度分布会变化，历史 checkpoint 的
  loss 曲线不能逐点对比。terminated 样本在 FB 目标中的影响从「一整行」收缩
  到「一列」，高频终止的库里 FB 目标的有效样本数会增加。
- 评审此类改动时，先确认 `discount` 的形状是 `(batch,)` 还是 `(batch, 1)`，
  再确认它乘的张量沿哪个轴 carry 样本维；两者必须与本 ADR 的分类一致。
- 不应再出现把 per-sample discount 显式 reshape 成 `(batch, 1)` 去乘
  `(num_parallel, batch, batch)` 的写法。

## Evidence In Repo

- `src/unilab/tasks/UFO/algorithms/fb_cpr_aux.py`（`update_fb` 的 `diff`）
- `src/unilab/tasks/UFO/algorithms/fb_cpr_aux.py`（`update_critic` /
  `update_aux_critic` / `update_shared_critic` 的 reward 侧 `(batch, 1)` 用法）
- `src/unilab/tasks/UFO/buffers.py`（`terminated` 为 `(batch,)` 的 bool 向量）
- `tests/tasks/test_ufo_pi_plus.py::test_ufo_fb_discount_broadcasts_along_column_axis`
- 上游：`humanoidverse/agents/fb/agent.py:170,236-242`，
  `humanoidverse/envs/gymnasium_wrapper.py:119`

## Related Documents

- {doc}`ADR Index </adr/ADR-0000-index>`
- {doc}`RL Infrastructure 开发标准 </zh_CN/4-developer_guide/0-index>`
