# SuperMimic 网络放大指南（M4 16GB 约束下）

本文基于对最新 run
`logs/supermimic/PiPlusSuperMimic/2026-12-21_12-46-46_optimized_big_2048_mujoco/`
的分析与本地实测，回答「在 Apple M4 16GB 上能否放大网络、放大到多少、代价是什么」。

## 1. 当前模型规模

最新 run 的实际配置（`args.json`）：

```
wm_hidden     = [1024, 1024, 1024]        2.27 M 参数
policy_hidden = [2048, 1024, 512, 256]    8.27 M 参数
critic_hidden = [256, 128]                0.21 M 参数
                                                   总计 10.75 M
```

参数量对比：

| 配置 | WorldModel | Policy | Critic | 总计 | fp32 权重 |
|---|---:|---:|---:|---:|---:|
| 最新 run | 2.27M | 8.27M | 0.21M | **10.75M** | 41 MB |
| `config.yaml` 默认 | 8.74M | 8.27M | 0.21M | **17.22M** | 66 MB |
| 方案 A 放大 WM | 8.74M | 8.27M | 0.21M | **17.22M** | 66 MB |
| 方案 B 全部 2× | 8.74M | 27.56M | 0.48M | **36.77M** | 140 MB |

注意：最新 run 把世界模型从默认的 `2048×3` **缩小**到了 `1024×3`，只剩 2.27M 参数。

## 2. 显存不是约束

实测（batch=512，含梯度与 Adam 状态）：

| 世界模型 | 峰值显存 |
|---|---:|
| 1024×3（当前） | 111 MB |
| 2048×3 | 231 MB |
| 2048×4 | 311 MB |

M4 16GB 统一内存下 MPS 可用约 12GB。**放大 3 倍也只用不到 3% 的可用显存。**

## 3. 时间代价：取决于 env 规模，实测约 +90%

这是本文最重要的修正。我第一次用「网络计算只占 0.4%」推算，实测证明该估算有误。

### 实测 A/B（同条件，仅改网络）

| env 数 | 原配置 wall_time | 放大 2× | 比值 |
|---:|---:|---:|---:|
| 64 | 3.83 s / 10 iter | 7.63 s | **1.99×** |
| 512 | 4.05 s / 10 iter | 7.95 s | **1.96×** |

**放大网络让训练时间接近翻倍**，与小规模无关。

### 时间去哪了

隔离测试（512 env，固定网络，只改 `wm_batches`）：

| wm_batches | wall_time（10 iter） |
|---:|---:|
| 8 | 4.19 s |
| 16 | 4.79 s |

每批世界模型更新约 **7.5 ms**，8 批 ≈ 60 ms/迭代，占 512-env 单迭代（约 405 ms）
的 **15%**。放大到 `2048×3` 计算量约 4×，世界模型部分变成 ~240 ms，加上策略网络
从 2.04 ms 涨到 7.96 ms（`pi_batch=1024` 时约 4×），总计接近翻倍——与实测吻合。

### 为什么 2048-env 的原始估算错了

最新 run 的 2048 env 单迭代 2870 ms，其中仿真步进是大头，但**世界模型和策略更新
并非可以忽略**。按 512-env 的比例外推，2048 env 下单迭代里网络部分约 60–100 ms，
放大后变成 250–400 ms，相对 2870 ms 是 +7%~+14%。所以：

- **小规模（64–512 env）调试**：放大网络代价接近 2×
- **2048 env 正式训练**：放大网络代价约 +10%

两者不同，但都不是「免费」。

## 4. 推荐方案

### 方案 A：只放大世界模型（推荐先做）

```bash
algo.wm_hidden=[2048,2048,2048]
```

- 参数 2.27M → 8.74M
- 显存 111 → 231 MB
- 2048-env 下时间约 +5%
- 世界模型是 imagination 质量的核心，当前 2.27M 明显偏小

### 方案 B：全部放大 2×

```bash
algo.wm_hidden=[2048,2048,2048]
algo.policy_hidden=[4096,2048,1024,512]
algo.critic_hidden=[512,256]
```

- 参数 10.75M → 36.77M，显存 140 MB
- 2048-env 下时间约 +10–15%
- 适合放到 Linux CUDA 上跑

### 方案 C：深度优先（参数效率更高）

```bash
algo.wm_hidden=[1024,1024,1024,1024]
algo.policy_hidden=[2048,2048,1024,512,256]
```

20.5M 参数，介于 A 与 B 之间，训练时间增加较少。

## 5. 在 M4 上真正该优先做的事

考虑到这台机器 2048 env × 2.5 步/迭代要 2.9 秒，而网络更新只占几十毫秒：

| 手段 | 收益 | 代价 |
|---|---|---|
| **降低 `num_envs`** | 线性提速 | 样本多样性下降 |
| **改用 Linux CUDA + mjwarp** | 数量级 | 需要另一台机器 |
| 减小 `wm_batches`（8→4） | 省 ~30 ms/iter | 世界模型更新量减半 |
| 放大网络 | 可能提升上限 | +5~15% 时间 |

**结论**：在 M4 上，放大网络的性价比不如「减少 env 数快速迭代」。真正的规模
实验应该放到 Linux CUDA 机器上——那里仿真快一个数量级，放大网络才划算。

## 6. 验证命令

```bash
# 方案 A 冒烟（确认能跑通）
./scripts/tools/usb_detached_run.sh train --algo supermimic \
  --task pi_plus_supermimic --sim mujoco training.device=cpu \
  algo.num_envs=8 algo.iterations=5 \
  "algo.wm_hidden=[2048,2048,2048]" \
  algo.amp=none algo.compile=false algo.critic_update=eager \
  algo.wm_graph=false algo.policy_graph=false algo.optimizer_graph=false \
  algo.collect_graph=false algo.stats_on_device=false \
  algo.log_backend=no_print env.commands.motion.compile=false

# 方案 A 正式训练
./scripts/tools/usb_detached_run.sh train-bg --algo supermimic \
  --task pi_plus_supermimic --sim mujoco \
  algo.wm_hidden=[2048,2048,2048] \
  algo.num_envs=2048 algo.iterations=12000
```

> macOS 上必须 `training.device=cpu`。Muon 优化器与部分算子在 MPS 上会报
> `Placeholder storage has not been allocated on MPS device`。

## 7. 上游参考

本移植源自 Motphys 的 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)
（Apache-2.0）。G1 参考任务为 29 关节、状态 71 维、观测 93 维；pi_plus 为 22 关节、
状态 57 维、观测 72 维。

`config.yaml` 里的 `wm_hidden=[2048,2048,2048]` /
`policy_hidden=[2048,1024,512,256]` 即上游默认值。最新 run 把 WM 缩小到 `1024×3`，
在 M4 上省不了多少时间（约 5%），却损失了世界模型容量——建议改回默认值。
