# TRAIN_REPORT — 更强 + 会擦弹的弹幕躲避模型（2026-12-23，全本机训练）

> 交付物索引：`out/policy_graze.pt`（最终模型）、`out/graze_norm.json`、`out/policy_graze_npz.npz`、
> `out/final_selection.md`、`out/eval_compare_all15.md`、`out/eval_compare_holdout.md`、
> `BULLET_TYPES.md`（弹幕核查 + 擦弹 GML 出处）、`test_graze.py`、`test_env.py`、`train_v2.py`、`rl_more.py`、`pick_final.py`。

## 0. 结论（先看数字）

**最佳模型**：`dodge_model/out/policy_graze.pt`（`dodge_policy_v1` 格式，115,882 params，输入仍 `(6,43,43)`，9 动作顺序不变，**obs 不含 TP**）。
加载：`PolicyRunner("dodge_model/out/policy_graze.pt", device="auto").act(obs)`（`infer_local.py`）；`eval.PolicyAgent(path)` 同样可用；已用 `game_harness.policy_dodge.build_obs`（只读调用）验证过 bridge state → obs → action 兼容（输出 action=1）。

**选型规则**：6 个候选（BC / DAgger / RL 两阶段各 best+last）在 **13 个训练 family × seeds 200-202** 上做贪心评估；`best_surv` 的 2 pp 内、取 graze TP 最高者 → **rl2_best**。**holdout（spiral, scythe）从不参与 BC/DAgger/RL 也不参与选型**，只用于评估。

| 评测集（seeds 100-109，10 seeds，600 帧） | 旧 policy (`out/policy.pt`) | **新 policy (`out/policy_graze.pt`)** | planner (`expert`) | random |
|---|---|---|---|---|
| 全 15 个 family：存活率 | 64.0% (96/150) | **70.7% (106/150)** | 84.7% (127/150) | 6.0% (9/150) |
| 全 15：平均 graze TP / 回合 | 123.8 | **124.4** | 123.9 | 29.4 |
| 全 15：graze 事件 / 回合 | 13.9 | **15.4** | 15.1 | 4.9 |
| **本局实际出现的 3 敌**（rabbick, bloxer, clubs）：存活率 | 36.7% (11/30) | **60.0% (18/30)** | 56.7% (17/30) | 0.0% |
| **GML 新 5 family**（rabbick, clubs, bloxer, susie, hathy）：存活率 | 22.0% (11/50) | **44.0% (22/50)** | 56.0% (28/50) | 0.0% |
| **原 10 family**：存活率 | 85.0% (85/100) | 84.0% (84/100) | 99.0% (99/100) | 9.0% |
| **holdout（spiral, scythe）20 seeds 100-119**：存活率 | 75.0% (30/40) | **72.5% (29/40)** | 100.0% (40/40) | 2.5% (1/40) |
| holdout：平均 graze TP / 回合 | 45.0 | **74.1（+65%）** | 60.0 | 49.0 |

**怎么读**：
- **实际战斗更强**：本局真正打过的三敌（Rabbick/Bloxer/Clover）上，新模型存活 60.0% > planner 56.7% > 旧 policy 36.7%；Bloxer 从 40%→100%，Hathy 0%→40%，bouncers 40%→80%，clubs 70%→80%。全 15 family 从 64.0%→70.7%。
- **擦弹**：holdout 上 graze TP 45.0→74.1（**+65%**，存活基本持平）；GML 新 family 33.5→44.5（+33%）；scythe 1.1→62.6、hathy 21→65、rabbick 20→37。**全 15 的平均 graze TP 基本持平（123.8 vs 124.4）**——因为旧 policy 在 `ring_burst`（646 TP/回合）和 `checker_sweep`（724）上靠"站中心持续擦弹"已经拿到极高 TP，把均值抬平了；新模型的 graze 事件更多（15.4 vs 13.9）但 graze 帧占比略低（0.147 vs 0.164）。按"擦弹率/接触帧"算新模型并不比旧高；按"总 TP"在 holdout/GML 新敌上明显更高。
- **holdout 没达到 planner**：72.5% vs 100%；分项 spiral 55% vs 100%、scythe 90% vs 100%（旧 policy 分别 50%、100%）。新模型在 holdout 上是"存活≈旧 policy、graze 明显更高"，**没有做到"≥ planner"**；这是本报告要如实说明的主要未达标项。
- **原 10 family 略有回退**：84.0% vs 85.0%（mixed 90→70%、horizontal_wall 70→50%、checker_sweep 100→90%、homing 100→90%；bouncers 40→80%、vertical 90→100% 有升），是"为新敌让路"的取舍；planner 在原 10 上仍 99.0%。
- **rabbick / susie 仍未攻克**：两者新模型都是 0% 存活（planner 0% / 10%）。这是下一步的第一优先级（见 §6）。

## 1. 环境 / 硬件 / 耗时

| 项 | 值 |
|---|---|
| 训练入口 | `dodge_model/train_v2.py`（BC→DAgger→PPO）→ `dodge_model/rl_more.py`（第 2 阶段 PPO）→ `dodge_model/pick_final.py`（选型） |
| BC 数据采集 | 400,204 帧 / 773 episodes（13 family，box 86×87:75% + 149×149:25%，explore 0.06，**keep_all=True**，expert death 也保留），**86.4 s**；val 15,600 帧（30 episodes） |
| BC 训练 | 10 epochs，**653 s**（~65 s/epoch，本机），batch 512，lr 1e-3 cosine，label smoothing 0.01，flip aug 0.5/0.5；best val_acc **0.8887** @epoch 10（train_loss 0.477） |
| DAgger | 91 episodes（7 轮 × 13 family），**44,100 帧**（policy 存活 67/91，mean return 481.7），采集 21.9 s；再训 2 epochs **166 s**；best val_acc **0.8913** |
| RL 阶段 1（uniform） | 48 envs × 128 rollout，PPO 4 epochs/minibatch 1024，lr 1e-4，ent 0.005，**KL(π‖BC)=0.15**，env `graze_reward=0.15/TP`；跑到 it=23（141,312 env steps / 132 s，it=24 进行中被提前停止）后因平台期主动停止；best @it=8（49,152 steps）：train-select **0.744 / 153.4 TP** |
| RL 阶段 2（hard oversampling） | `rl_more.py` 从 rl1_best 热启：64 envs × 128，lr 2e-4，ent 0.01，**KL(π‖rl1_best)=0.10**，`graze_reward=0.35/TP`；env pattern 循环 33 项（rabbick×6、susie×5、hathy×4、bouncers×4、vertical_columns×3、clubs×3、mixed×2、其余×1）；**59 iters / 483,328 steps / 484 s**；weighted-select best @it=32（0.576）；uniform train-select **0.769 / 158.7 TP**；**最终被选中的就是它** |
| 数据/模型规模 | BC 400k + DAgger 44k frames；模型 `channels=[32,48,64,64]`、`hidden=160/80`、**115,882 params**（旧模型 65,266）；注意 `out/policy_graze_rl_last.pt` 是阶段 1 的输出（最后评估的那次），不是最终模型 |
| 选型评估 | 7 个候选（含 old policy）×（39 train-select episodes + 20 holdout episodes）≈ 146 s |

> 本机训练总墙钟（含被提前停止的阶段 1）：约 22:04→22:19 的 BC/DAgger/RL + 评估；数据采集从 21:49:13 开始，最终选型 22:19 完成。

## 2. 数据 / 任务设置

- **训练 family（13）**：horizontal_wall, corner_spread, ring_burst, checker_sweep, homing, vertical_columns, bouncers, mixed + **rabbick, clubs, bloxer, susie, hathy**。
- **holdout（2）**：spiral, scythe（原 10 family 中的两个，本局未遇到；不参与 BC/DAgger/RL/选型，只用于最终评估）。
- **BC 数据标签分布**（400,204 帧）：stay=222,653；left=32,044；right=33,643；up=19,430；down=17,565；left+up=18,224；right+up=16,825；left+down=20,943；right+down=18,877。stay 占 55.6%（教师是"能不动就不动"的 max-min 规划器），这也是新模型"保守"倾向的来源之一。
- **新 family 的 BC 数据很薄**：expert 在 rabbick（0/20 存活）、susie（2/20）上大量死亡，keep_all 后这两族的标签多数是教师临死前的动作（常常是 stay）；BC 里 rabbick/susie 的帧占比远低于其在 RL 里的采样占比（见 `train_v2.log` 的 by_pattern 与 `rl2/rl2.log` 的 per-pattern 存活）。
- **数据形状不变**：obs `(6,43,43)`（子弹占用/速度、红心高斯、墙位置场），动作 9 个（与 `game_harness.battle._CANDIDATES` 同序）。擦弹/TP 只在 env 的 info 与 reward 中，不进网络输入——保证旧 checkpoint、`policy_dodge.build_obs`、`infer_local.PolicyRunner` 全部兼容。

## 3. 方法细节（做了什么、为什么）

1. **BC**：expert = `game_harness.battle.compute_dodge_keys_bridge`（每帧、无迟滞），在 13 个训练 family 上 rollout；`keep_all=True` 让新 hard family 也有数据；交叉熵 + 水平/垂直翻转增广 + 余弦学习率；验证集 15,600 帧（expert 存活轨迹）。
2. **DAgger**：用 BC 策略跑 91 个 episode，把访问到的状态交给 expert 重新打标签；在 BC+DAgger 合并数据（444,304 帧）上再训 2 epochs（lr 3e-4）。val_acc 从 0.8887 → 0.8913。
3. **RL 阶段 1（`train_v2.py: rl_finetune`）**：PPO，reward = env 的 `+1/帧、命中 −10、+0.15×TP`；**KL 惩罚锚到 BC 参考策略**（每个样本 `0.15·KL(π‖π_BC)`），防止 BC 能力被 PPO 冲掉；critic 预测 return/100；advantage 每轮归一化；每 8 轮在 13 个训练 family × seeds 200-202 上贪心评估并保存 best。**结果**：train-select 从 DAgger 的 0.692/154.4 → it8 的 0.744/153.4，之后到 it16 回落到 0.692，平台期；在 ~2.2 min 时提前停止（rl_best 已保存）。
4. **RL 阶段 2（`rl_more.py`）**：诊断是"均匀采样时 rabbick/susie 的 episode 太短、样本太少，策略没被推动"，于是把 hard family 在 env 循环里复制加权（rabbick×6、susie×5、hathy×4、bouncers×4、vertical_columns×3、clubs×3、mixed×2，共 33 项），从 rl1_best 热启，KL 锚到 rl1_best 0.10，graze 权重 0.35/TP；选择评估用**加权**集（所以其 best 的加权分 0.576 不能与阶段 1 的 0.744 直接比）。**结果**：uniform train-select 0.769/158.7（所有候选里最高），holdout 10-seed 80.0%/69.4；被选中。
5. **选型**：见 §4。候选的 holdout 数字只报告、不参与选择。
6. **没有改** `train.py`（旧管线保留可复现旧 `policy.pt`）；`eval.py` 只增加了 graze 指标（不改变 survival/frames 的定义）。

## 4. 候选与选型（`out/final_selection.md`）

| candidate | train-select 存活 | train-select graze TP/ep | holdout 10-seed 存活 | holdout 10-seed graze TP/ep |
|---|---|---|---|---|
| bc | 69.2% (27/39) | 151.5 | 70.0% | 61.4 |
| dagger | 69.2% (27/39) | 154.3 | 75.0% | 59.6 |
| rl1_best | 74.4% (29/39) | 153.4 | 75.0% | 70.6 |
| rl1_last | 69.2% (27/39) | 153.7 | 75.0% | 52.6 |
| **rl2_best（选中）** | **76.9% (30/39)** | **158.7** | **80.0%** | 69.4 |
| rl2_last | 69.2% (27/39) | 159.5 | 80.0% | 73.4 |
| old_policy（参考） | 61.5% (24/39) | 154.6 | 80.0% | 42.1 |

- 规则：`best_surv=0.769`，2 pp 内只有 rl2_best；graze 仅作 tie-break（rl2_last 的 TP 更高但存活低 7.7 pp，被排除）。
- 候选路径：`bc=out/policy_graze_bc.pt`，`dagger=out/policy_graze_dagger.pt`，`rl1_best=out/policy_graze_rl_best.pt`，`rl1_last=out/policy_graze_rl_last.pt`，`rl2_best=out/rl2/policy_graze_rl_best.pt`，`rl2_last=out/rl2/policy_graze_rl_last.pt`。
- 复现：`python dodge_model/pick_final.py --select-seeds 3 --select-seed-start 200 --holdout-seeds 10 --holdout-seed-start 100`。

## 5. 最终评估（`eval_compare_all15.*` / `eval_compare_holdout.*`）

### 5.1 全 15 family × seeds 100-109（10 seeds，600 帧；150 episodes/agent）

| agent | 存活 | 平均帧 | graze TP/回合 | graze 事件/回合 | graze 帧率 | TP/存活帧 |
|---|---|---|---|---|---|---|
| old policy | 64.0% (96/150) | 446.4 | 123.8 | 13.9 | 0.164 | 0.277 |
| **new policy** | **70.7% (106/150)** | **484.4** | **124.4** | **15.4** | 0.147 | 0.257 |
| expert（planner） | 84.7% (127/150) | 526.7 | 123.9 | 15.1 | 0.126 | 0.235 |
| random | 6.0% (9/150) | 125.2 | 29.4 | 4.9 | 0.165 | 0.235 |

分组（同一次评估）：

| group | old 存活 / TP | new 存活 / TP | expert 存活 / TP | random 存活 / TP |
|---|---|---|---|---|
| all | 64.0% / 123.8 | **70.7% / 124.4** | 84.7% / 123.9 | 6.0% / 29.4 |
| train_families（13） | 61.5% / 136.3 | **69.2% / 132.9** | 82.3% / 134.1 | 6.9% / 28.8 |
| holdout（spiral, scythe） | 80.0% / 42.1 | 80.0% / **69.4** | 100.0% / 57.7 | 0.0% / 33.2 |
| seen_fights（rabbick, bloxer, clubs） | 36.7% / 43.7 | **60.0% / 45.1** | 56.7% / 18.9 | 0.0% / 15.5 |
| gml_new（5） | 22.0% / 33.5 | **44.0% / 44.5** | 56.0% / 32.8 | 0.0% / 14.4 |
| original_10 | 85.0% / 168.9 | 84.0% / 164.4 | 99.0% / 169.5 | 9.0% / 36.8 |

### 5.2 holdout × seeds 100-119（20 seeds，600 帧；40 episodes/agent）

| agent | 存活 | 平均帧 | graze TP/回合 | graze 事件/回合 | graze 帧率 |
|---|---|---|---|---|---|
| old policy | 75.0% (30/40) | 535.6 | 45.0 | 7.8 | 0.053 |
| **new policy** | **72.5% (29/40)** | 519.9 | **74.1** | 10.4 | 0.063 |
| expert | 100.0% (40/40) | 600.0 | 60.0 | 11.2 | 0.043 |
| random | 2.5% (1/40) | 183.1 | 49.0 | 6.0 | 0.129 |

分项：**spiral** old 50.0% (10/20)/89.0 TP，new 55.0% (11/20)/85.5 TP，expert 100%/120.0；**scythe** old 100%/1.1 TP，new 90.0% (18/20)/**62.6 TP**，expert 100%/0.0。→ 新模型在 spiral 上小升，在 scythe 上以 2 局存活换来了 +61.5 TP/回合的擦弹。

### 5.3 逐 pattern（seeds 100-109，10 seeds；格式：存活率 / graze TP 每回合）

| pattern | old | new | expert | random |
|---|---|---|---|---|
| horizontal_wall | 70% / 51 | 50% / 45 | 90% / 59 | 0% / 14 |
| corner_spread | 100% / 40 | 100% / 45 | 100% / 38 | 0% / 26 |
| ring_burst | 100% / 646 | 100% / 655 | 100% / 655 | 70% / 172 |
| spiral（holdout） | 60% / 84 | 60% / 72 | 100% / 115 | 0% / 38 |
| checker_sweep | 100% / 724 | 90% / 628 | 100% / 711 | 0% / 42 |
| homing | 100% / 0 | 90% / 0 | 100% / 0 | 0% / 0 |
| vertical_columns | 90% / 90 | 100% / 80 | 100% / 63 | 0% / 8 |
| bouncers | 40% / 16 | 80% / 14 | 100% / 15 | 10% / 23 |
| scythe（holdout） | 100% / 0 | 100% / 67 | 100% / 0 | 0% / 28 |
| mixed | 90% / 38 | 70% / 39 | 100% / 40 | 10% / 16 |
| rabbick | 0% / 20 | 0% / 37 | 0% / 21 | 0% / 15 |
| clubs | 70% / 14 | 80% / 14 | 70% / 12 | 0% / 2 |
| bloxer | 40% / 97 | 100% / 84 | 100% / 24 | 0% / 30 |
| susie | 0% / 16 | 0% / 22 | 10% / 39 | 0% / 11 |
| hathy | 0% / 21 | 40% / 65 | 100% / 68 | 0% / 15 |

> 旧 `eval_report.md` 的数字（policy 90.0% / expert 98.3% / random 6.7%，10 family × 6 seeds 100-105）是在**旧 10 family** 上测的；本次 `out/eval_baseline15.*`（15 family × 6 seeds 100-105）复核原 10 family 得 old 90.0% / expert 98.3% / random 8.3%（全 15 则 old 67.8% / expert 85.6% / random 5.6%），与旧报告一致。新表（10 seeds，15 family）与旧表的差异来自 seeds 数与 family 集合不同，不能直接横比；同表内 old/new/expert/random 是同一批 episodes。

### 5.4 推理 / 延迟 / 兼容性

- `PolicyRunner("out/policy_graze.pt")`：torch:cuda，**单 obs act() 1.81 ms**（200 iters，含预处理+argmax），batch-10 1.93 ms（旧 policy 2.2 ms / 6.2 ms numpy）。
- 结构：`channels=[32,48,64,64]`、`hidden=160`、`hidden2=80`，**115,882 params**；只用标准 conv/linear/relu/pool，torch 2.7 本机可加载；`out/policy_graze_npz.npz` 是纯 numpy 导出（NumpyPolicy 可用，但 PolicyRunner 的 numpy 回退路径会寻找 `policy_npz.npz` 这个固定文件名——**若要在无 torch 环境用 numpy 回退，请把 `policy_graze_npz.npz` 复制/改名为 `policy_npz.npz` 或改 `infer_local.py` 的路径约定**；torch 正常时不需要）。
- **harness 接入（lead 负责）**：obs 生成代码 `game_harness.policy_dodge.build_obs` 未变；只需把 `policy_dodge._POLICY` 指向 `dodge_model/out/policy_graze.pt`（或给 `PolicyRunner` 传路径/环境变量）。已只读验证：`build_obs(fake_state)` → `(6,43,43)` → 新 `PolicyRunner.act` = 1。新模型是纯"state→action"；`PolicyRunner.reset()` 无状态。
- 建议接入策略：新模型在**本局已见 3 敌**上 60.0% > planner 56.7%，可以考虑 `HARNESS_DODGE_ORDER=policy`（policy 优先，planner 兜底）；但它在原 10 family 上略低于 planner（84% vs 99%），且 holdout 低于 planner，**保守做法是保持 planner-first、以新模型作为 fallback，或分段选择**。接入决策由 lead 根据真机表现定。

## 6. 局限 / 未解项（如实）

1. **rabbick / susie 0% 存活**（planner 0% / 10%）。根因：① BC 教师本身打不过这两族（25×21 跳兔 25×21 与 24×22 斧头超出它 3.65 帧前瞻），BC 数据里这两族大多是"临死前的 stay"；② RL 阶段 1/2 虽然加权采样（rabbick 18%、susie 15%）并给了 147k+483k steps，策略仍未学会离开危险位置（KL 锚 + 低熵 + 短 episode 让探索很难）。**需要**：一个比 planner 更强的教师（如基于 env 的短视界搜索/rollout 教师）来生成这两族的标签，或更大幅度的 BC 参数/课程学习（先慢速、再逐级加速到真实 3–6 px/f 与 6–7 px/f 胡萝卜）。
2. **holdout 未达 planner**：72.5% vs 100%；spiral 55%、scythe 90%。新模型对"旋转发射器"和"贴边大矩形"的零样本泛化不够；spiral 的旋转弹在训练集里只有 ring_burst / hathy 环 / spades 可借鉴，scythe 只通过 `mixed` 的 scythe 生成器见过。
3. **原 10 family 小幅回退**：84% vs 85%（旧 policy 85%），horizontal_wall 70→50、mixed 90→70、checker_sweep 100→90、homing 100→90；bouncers/vertical 有升。是"多目标 + BC 数据被 5 个新 family 稀释 + RL 只跑了 2 个短阶段"的综合结果。若要兼顾，需要更长的 RL 或对原 10 family 做回放/蒸馏约束。
4. **擦弹整体均值未明显高于旧 policy**（全 15：124.4 vs 123.8）：旧 policy 在 ring_burst/checker_sweep 上"站中心持续擦弹"的 TP 太高（646/724 per ep）；新模型的 graze 事件更多，但 graze 帧率略低（0.147 vs 0.164）。在 holdout（+65%）、GML 新 5 family（+33%）、seen fights 上更高。**没有**为追求 TP 牺牲存活（选型对存活设 2 pp 门槛；全 15 存活 +6.7 pp）。
5. **sim2real**：新 family 的默认速度/节奏按 BC 教师可生存来缩放（真实值写在 `patterns.py` 的类注释和 `BULLET_TYPES.md`）；`rabbick` 胡萝卜 2.8–3.4 vs 真实 6–7 px/f，跳兔 2.6–3.4 vs 真实 3–6；`susie` 斧 2.2–2.8+0.04 vs 真实 7.6–9.1+0.13；`clubs` 横条 6–7.2 vs 真实 12；`bloxer` 2×2 块 hs 1.8–2.3+0.07 vs 真实 2+0.07；`hathy` 环半径按盒缩放（真实 maxradius=50）。真机比 sim 快得多，**新模型在真机上的这些新敌表现需要用实际对局验证**。
6. **若干 hitbox/几何是估计**：斧 24×22、黑桃 14×14、旋转心 18×18、心环 18×18 尚未在 bridge 录制中出现；graze mask 采用 50×50 居中、心形 precise（`GRAZE_ROW_SPANS` 来自 `spr_grazemask` alpha），若 data.win 里是矩形 mask 或 origin 不在中心，只需改 `env.py` 一处。Jigsawry 的 graze 0 是否被 inherit 覆盖仍存疑。
7. **未建模的 Card Castle 内容**：K.Round 的棋盘生成器/碎片、Joker 的 16 种攻击、King 的链/大镰刀/黑桃雨、Ponman、suitbomb、carousel/centerscythe/laserscythe、spadering 的 reverse 机制等（见 `BULLET_TYPES.md` §2.7/2.8）——新模型没在这些上面训练/评估。
8. **没有 i-frame / HP / 多阶段**：命中即终止（旧 env 约定），graze 在命中帧不计；真机受击后 global.inv 期间也不擦弹——本 sim 的"命中即结束"与真机多角色 HP 不同；TP 在真机有 maxtension 上限，sim 不封顶。
9. **未改 `game_harness/`**：接入（policy 路径、是否 policy-first、是否用新模型替换 fallback）留给 lead；本报告只提供模型与验证数字。

## 7. 复现 / 文件清单

```powershell
# 环境/擦弹测试
python dodge_model/test_env.py          # 449 checks, ALL PASSED (15 families)
python dodge_model/test_graze.py        # 55 checks, ALL PASSED

# 训练（本机；约 25 min；train_v2 曾被提前停止，最终模型由 rl_more + pick_final 产生）
python dodge_model/train_v2.py --steps 400000 --epochs 10 --dagger-episodes 91 --rl-seconds 600 --out-dir dodge_model/out
python dodge_model/rl_more.py --init dodge_model/out/policy_graze_rl_best.pt --out-dir dodge_model/out/rl2 --seconds 480 --envs 64 --graze-reward 0.35 --kl 0.10 --ent 0.01 --lr 2e-4 --weights "rabbick:5,susie:4,hathy:3,bouncers:3,vertical_columns:2,clubs:2,mixed:1"
python dodge_model/pick_final.py --select-seeds 3 --select-seed-start 200 --holdout-seeds 10 --holdout-seed-start 100 --out-dir dodge_model/out

# 最终对比（本次跑的两个）
python dodge_model/eval_compare.py --policies "old=dodge_model/out/policy.pt,new=dodge_model/out/policy_graze.pt" --patterns all --seeds 10 --seed-start 100 --out dodge_model/out/eval_compare_all15.md --json dodge_model/out/eval_compare_all15.json
python dodge_model/eval_compare.py --policies "old=dodge_model/out/policy.pt,new=dodge_model/out/policy_graze.pt" --patterns spiral,scythe --seeds 20 --seed-start 100 --out dodge_model/out/eval_compare_holdout.md --json dodge_model/out/eval_compare_holdout.json
# 单模型（含 graze 报告）
python dodge_model/eval.py --policy dodge_model/out/policy_graze.pt --seeds 6 --seed-start 100 --out dodge_model/out/eval_new15.md --json dodge_model/out/eval_new15.json
```

| 文件 | 说明 |
|---|---|
| `out/policy_graze.pt` | **最终模型**（rl2_best；`dodge_policy_v1`，meta 含 stage/chosen/holdout/train_select 等） |
| `out/graze_norm.json`, `out/policy_graze_npz.npz` | 归一化/元数据 + numpy 导出 |
| `out/policy_graze_bc.pt`, `out/policy_graze_dagger.pt`, `out/policy_graze_rl_best.pt`, `out/policy_graze_rl_last.pt`, `out/rl2/*.pt` | 候选 checkpoint |
| `out/final_selection.md/json` | 候选对比与选型（含逐训练 family） |
| `out/eval_compare_all15.md/json`, `out/eval_compare_holdout.md/json` | 最终对比（生存 + graze，核心数字出处） |
| `out/train_v2.log`, `out/rl2/rl2.log`, `out/train_v2_metrics.json`（被杀前未写，数据见 log/本报告） | 训练日志 |
| `BULLET_TYPES.md` | 弹幕核查（GML 行号）+ 擦弹机制核实 |
| `test_env.py`, `test_graze.py` | 449 + 55 checks |
| `train_v2.py`, `rl_more.py`, `pick_final.py`, `eval_compare.py`, `eval.py`（扩展 graze） | 训练/评估代码 |

## 8. 给 lead 的接入要点

1. 模型文件：`dodge_model/out/policy_graze.pt`；`PolicyRunner(path)` 加载即可；obs 仍是 `game_harness.policy_dodge.build_obs(state, box)` 的 `(6,43,43)`，动作 9 类同序；**不需要**传 TP/graze。
2. 若换 checkpoint：把 `policy_dodge._POLICY` 改成新路径（或把新 checkpoint 复制成 `out/policy.pt` 前先备份旧文件）；`HARNESS_DODGE_ORDER` 仍控制 planner-first / policy-first。
3. 推荐先 **policy-first + planner 兜底** 在下一场战斗（Susie/Lancer）小范围验证，再决定是否长期替换：新模型在 seen fights（rabbick/bloxer/clubs）60.0% > planner 56.7%，但在原 10 与 holdout 上低于 planner；Susie 战新模型还 0%，planner 10%（都很差，属未解项）。
4. 擦弹相关的 reward/指标只在训练/评估里用；真机 TP 是游戏自己算的（本工作未改游戏、未读/写 TP 内存）。
5. 未修改 `game_harness/` 任何文件；未触碰 play job（run_play / pwsh-* / python 74792、64924、66008）；未向游戏窗口发键盘。
