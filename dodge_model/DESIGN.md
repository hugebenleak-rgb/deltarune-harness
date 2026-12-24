# dodge_model — 基于子弹桥接的躲避模型（2026-12-22）

## 数据来源（全部来自原游戏）
1. **实时弹幕录制**（`record_bullets.py`，被动、只读）：游戏每帧写 `game_harness/runtime/bullets.txt`
   （`soul=x,y,bbox_l,t,r,b,wspeed`；`wall=bbox_l,t,r,b` = 整个可玩区；`bl=对象名,x,y,bbox...,hspeed,vspeed`；
   `end`）。录制器轮询该文件（~30Hz）→ 追加到 `dodge_model/data/battles_<date>.jsonl`，每行一帧：
   `{"t":…,"room":…,"soul":[…],"walls":[[…]],"bullets":[{"object":…,"bbox":[…],"hs":…,"vs":…}]}`。
   只在 `bullets.txt` 新鲜（<0.3s）且 soul 存在时记录（即弹幕阶段）。不触碰游戏/不改按键 → 不干扰 play。
2. **弹幕形式目录**（`patterns/`，由 qwen4-35b-a3b workflow 从 GML 反编译码整理）：每个子弹对象（对象名、sprite 尺寸、
   速度/运动方式、spawn 方式、所属敌人/攻击）与每种攻击 pattern。
3. **可玩区/红心/速度常数**（桥接实测）：box ≈ 86×87 游戏 px（`obj_battlesolid` 矩形，房间坐标）；红心 mask 15×15，
   `wspeed=4` px/帧；30 fps。尺寸随机化留一点余量以增强泛化。

## 仿真的状态/动作（游戏单位）
- 状态：soul bbox + 速度常数、box 矩形、bullet 列表（bbox + (hs,vs) px/帧）。
- 动作：9 个 = 不动 + 4 向 + 4 斜向（斜向 0.7071×速度）。每步 = 1 帧（30Hz）。
- 奖励：存活 +1/帧；碰撞（soul bbox 与任一 bullet bbox 相交）→ 回合结束 −10；步数上限（如 600 帧）。
- 观察（给网络）：把 box 栅格化（如 43×43，2px/格）：通道 = 子弹占用、子弹速度 x/y（按占用格平均）、红心位置 one-hot
  或相对坐标向量；另加标量特征（相对位置等）。动作 = 9 类 logits。

## 模块
- `env.py`：仿真环境（reset/step，pattern spawners，碰撞，栅格化）。
- `patterns.py`：攻击 pattern 生成器（参数化；每个 pattern 指定 bullet 尺寸/速度/发射节奏/方向；从原游戏目录取材）。
- `expert.py`：参考策略 = `game_harness.battle.compute_dodge_keys_bridge`（同参数），用于模仿学习（BC）给标签。
- `train.py`：BC（在 pattern 库上采状态→expert 动作→监督），可选 PPO 微调；保存 `out/policy.pt` + `out/norm.json`。
- `eval.py`：在 pattern 库上对比 neural policy vs expert vs 随机，报告存活率/平均步数/碰撞率。
- `record_bullets.py`：实时录制器（被动）。

## GPU
- Training ran on a CUDA GPU machine; inference (`infer_local.py`) works
  with torch (CUDA or CPU) and has a numpy fallback.
- 训练在带 CUDA 的机器上完成（torch + 本地推理 `infer_local.py` 也会在 CPU/numpy 兜底）。

## 推理目标（本地，用户确认 2026-12-22 11:45）
- **训练在 GPU 机器上完成，推理在游玩机器上**（torch-CUDA 或 CPU/numpy 均可）。
- 交付要求（给 dodge-train）：
  - 提供 `dodge_model/infer_local.py`：加载权重 → 对 env 的 obs 推理 → 输出 9 动作（可 torch-CUDA 5070，也可 CPU/numpy 兜底）；单次 forward 目标 < 2 ms；
  - harness 反射层集成方式（后续）：桥接 state → 与 env 相同的 (6,43,43) 栅格 → policy → 9 动作 → set_held；模型缺失/异常时回退 `compute_dodge_keys_bridge`。
  - 评估时同时报：policy（本地推理）vs expert 规划器 vs 随机。

---

---

## 2026-12-23 更新：擦弹（graze/TP）+ 5 个 GML 弹幕 family + graze-aware 训练

> 详见 `BULLET_TYPES.md`（GML 核查、弹幕对象表、擦弹出处）与 `TRAIN_REPORT.md`（训练/指标）。
> 本节只记 API/行为变更。

### 擦弹 `env.py`
- 判定：红心中心为心的 **50×50 心形 mask** `spr_grazemask`（`GRAZE_SIZE=50`，行 span 表 `GRAZE_ROW_SPANS` 来自 `exported_sprites/ch1_all/frames/spr_grazemask/frame00.png`；`rect_graze_overlap(cx, cy, bbox)`）。
- 公式（`obj_grazebox_Collision_obj_collidebullet.gml:3-40`，`scr_tensionheal.gml`）：子弹首次接触 `grazepoints`，之后每个仍重叠的帧 `grazepoints/20`；一炮只首次一次（`grazed` 不清零，除非 `graze_reset=N`，如 spinheart 15、bigscythe 3）；`grazepoints=0`（jigsaw）只记接触不加 TP；`graze_after=0`（blockbullet_fall）只付一次。命中帧不擦弹。
- 新 bullet 字段：`grazepoints`（默认 5）、`graze_after`（默认 gp/20）、`graze_reset`（帧；0=永不清零）、`delay`（帧；>0 时不可碰撞/擦弹）、`unsafe_spawn`（绕过出生点公平过滤）。
- `DodgeEnv(..., graze_reward=0.0)`：每帧 `reward += graze_reward * TP_this_frame`；默认 0 保持旧 `+1/-10`。
- `info["graze_tp"]`（每步）；终止步 `info["graze"] = {tp, events, contacts, frames, frames_alive, rate, tp_per_frame}`；env 属性 `graze_tp / graze_events / graze_contacts / graze_frames`。obs 仍 `(6,43,43)`，不含 TP。
- 测试：`python dodge_model/test_graze.py`（55 checks）；`test_env.py` 扩大到 15 family（449 checks）。

### Pattern 库（追加，旧 id 0–9 不变）
| id | name | 内容 | 真实 GML 关键点（模拟默认值见类注释） |
|---|---|---|---|
| 10 | `rabbick` | 跳兔 25×21（正弦跳，从右向左）+ 胡萝卜 15×15 从红心列附近下落 | 真实 hs 3–6、跳 50–60、胡萝卜 vs 6–7；模拟默认 2.6–3.4 / 26–36 / 2.8–3.4（BC 教师前瞻太短） |
| 11 | `clubs` | 17×5 横条 6–7.2 px/f + 16×16 上角斜向减速暗块 | 真实 12 px/f、暗块 20 + friction 1；不模拟三向分裂 |
| 12 | `bloxer` | 2×2 的 24×24 块（间距 80，hs 1.8–2.3，每帧 −0.07 加速） | 真实 type 26；落块 type 27 由 `vertical_columns` 近似（真实 0.2 px/f） |
| 13 | `susie` | 斧 24×22（右→左加速）+ 黑桃雨 14×14 + 侧向黑桃 | 真实斧 7.6–9.1+0.13、黑桃 vs 3+0.3、侧黑桃 5+0.1；hitbox 为估计（未录到） |
| 14 | `hathy` | 16 心环（r 0.80S→0.46S 收缩再散开）+ 旋转心（车道旁 26 px 处蓄力后 cardinal 发射 2.5+0.5/帧） | 真实环 16 心、radius 160→50、旋转心在红心处生成（sim 偏移 26 px 以让 planner 可逃）、`graze_reset=15` |

- `Homing` 子弹 `grazepoints=0`；`Scythe`/`Mixed` 的 scythe `grazepoints=10, graze_reset=3`；其余默认 5。
- 新 family 的专家（planner）存活远低于旧 family（rabbick/susie 是 RL 的目标）；`test_env.py` 的 ≥0.85 门只对原 10 family 生效。

### 训练/评估
- `train_v2.py`：BC（expert=compute_dodge_keys_bridge，keep-all，13 个训练 family × 86×87/149×149）→ DAgger → PPO（KL 锚到 BC、graze reward=0.15/TP、48 envs）→ 选择；holdout = **spiral, scythe**（不参与 BC/DAgger/RL/选择）。产物：`out/policy_graze.pt`（`dodge_policy_v1` 格式，`infer_local.PolicyRunner`/`eval.PolicyAgent` 直接可加载）、`out/graze_norm.json`、`out/policy_graze_npz.npz`、`out/train_v2_metrics.json`。
- `eval.py`：`run_eval/aggregate/write_report` 增加 graze 指标（`mean_graze_tp`、`mean_graze_events`、`mean_graze_contacts`、`graze_rate`、`graze_tp_per_frame`），报告含总表+per-pattern。
- 兼容性：旧 `policy.pt` 仍可加载；`policy_dodge.build_obs` 的 obs 定义未变。

---

## Env API（dodge_model/env.py · patterns.py · expert.py，2026-12-22 由 dodge-sim 实现）

运行自测：`python dodge_model/test_env.py`（仅 numpy；约 5 s；输出 `ALL PASSED`）。
`python dodge_model/test_env.py --bench 20` 用 20 个种子/pattern 跑专家表（约 27 s）。
全部单位为 **game px**，1 step = 1 frame @ 30 fps；坐标是 box 本地坐标 `(0,0)-(W,H)`。

### 环境 `DodgeEnv`（env.py）
```python
from dodge_model.env import DodgeEnv, VecDodgeEnv, ACTION_KEYS, ACTION_NAMES
env = DodgeEnv(pattern=None, seed=None, box_size=(86.0, 87.0), max_frames=600,
               shaping=0.0, grid_size=43, remove_margin=36.0)
obs = env.reset(seed=None, pattern=None)          # np.float32 (6,43,43)
obs, reward, done, info = env.step(action)        # action int 0..8
```
- `pattern`：`None`=每次 reset 随机抽一个 family；`str`=名字；`int`=索引；`Pattern` 实例=直接用（其 RNG 不被 env 重置）。
  `reset(pattern=...)` 会覆盖构造参数；`seed` 固定时“pattern 选择 + 参数 + RNG 流 + 轨迹”完全可复现（同 seed 同动作 ⇒ 同 obs/奖励/死亡帧）。
- 属性：`obs_shape==(6,43,43)`、`n_actions==9`、`action_names`、`action_keys`、`pattern_names`、`pattern_ids`、
  `pattern_name`、`pattern`、`frame`、`done`、`episode_reward`、`failure_info`、`last_info`、`soul`(中心 cx,cy)、`bullets`、`box`、`box_size`、`max_frames`、`grid_size`。
- 方法：`get_state()` → 规划器 state（见 expert）；`soul_bbox()`；`render_text()`（43×43 ASCII：`.`空 `#`子弹 `S`红心 `X`重叠，含状态行）；`all_bullets()`。
- 几何：红心 15×15，初始在 box 中心；速度 4 px/frame；斜向每轴 `0.7071*4`；每步先移动再 clamp，红心 bbox 始终完全在 box 内
  （中心 ∈ `[7.5, W-7.5] × [7.5, H-7.5]`）。
- 子弹：`{"bbox":[x0,y0,x1,y1], "hs", "vs", "kind", ...}`；线性移动；`bounce=True` 时在四壁做刚体反射；
  可选 `homing={"turn","vmax","accel","left"}`（env 内的通用追踪，库内 pattern 未用）；可选 `ttl`（帧，整步结束后过期，过期步不参与碰撞）。
  子弹**完全**离开 `box + remove_margin(36 px)` 才删除；在 box 外但在 margin 内的子弹保留并进入 state/obs 之外→供专家预判（obs 只画 box 内）。
- **公平出怪**：新子弹 bbox 与红心 bbox（外扩 `SPAWN_CLEARANCE=2 px`）重叠时被丢弃，不产生瞬杀（pattern 自己的“让位/车道”逻辑之外的最后一道保险）。
- step 顺序：① 红心移动+clamp → ② `pattern.spawn(state, frame)`（+安全过滤）→ ③ 子弹积分（homing 转向 → bounce/线性 → ttl）→
  ④ `pattern.update(state, frame)`（terrain 重定位，如 CheckerSweep）→ ⑤ cull → ⑥ 碰撞（严格 AABB，**边缘相切不算命中**）→ ⑦ reward/done。
- 奖励：存活 `+1`/帧；命中 `-10` 且终止（`done=True`）。可选 proximity shaping（`shaping>0`）：红心 bbox 与最近子弹 bbox 距离 `d<20` 时
  `reward -= shaping*(1-d/20)`（默认 0，纯 +1/-10）。
- 终止：`done`（命中）或 `frame==max_frames`（超时，`info["timeout"]=True`，不加罚分）。`step()` 在 done 后再调用抛 `RuntimeError`；非法 action 抛 `ValueError`/`TypeError`。
- `info = {"hit","timeout","frame","pattern","pattern_id","failure","n_bullets","episode_reward"}`；
  `failure`（= `env.failure_info`）命中时为 `{"frame","action","pattern","soul_bbox","bullet_kind","bullet_bbox","bullet_hs","bullet_vs","n_bullets"}`，否则 `None`。
- `VecDodgeEnv(n_envs=8, pattern=None, seed=None, **DodgeEnv kwargs)`：`reset(seed=None)` → `(N,6,43,43)`；
  `step(actions)` → `(obs, rewards(N,), dones(N,bool), infos)`；结束的 env 自动 reset，其终局 info 存于 `infos[i]["final"]`；`get_state(i)`、`render_text(i)`。

### 动作（与 `game_harness.battle._CANDIDATES` 完全同序）
`0 stay ()` · `1 left` · `2 right` · `3 up` · `4 down` · `5 left+up` · `6 right+up` · `7 left+down` · `8 right+down`
（`ACTION_KEYS`/`ACTION_NAMES`；expert.ACTION_KEYS 与 env.ACTION_KEYS 一致，test 里对照 `_CANDIDATES` 校验）。

### 观察 `obs`：float32 `[6, 43, 43]`（默认 box 每格 2.0 × 2.023 px；网格固定 43×43，与 box_size 无关）
| ch | 内容 | 范围 |
|----|------|------|
| 0 | 子弹占用：任一子弹 bbox 与格子相交 → 1.0（bbox 裁剪到 box；只算交集格子，不按面积加权） | [0,1] |
| 1 | 该格内子弹 `hs` 的平均值 ÷ `SPEED_NORM(10)`，clamp | [-1,1] |
| 2 | 该格内子弹 `vs` 的平均值 ÷ 10，clamp | [-1,1] |
| 3 | 红心位置：以红心为中心的高斯，峰值 1.0（红心正好在格心时），σ = 1.25 格；峰值落在红心所在格 | [0,1] |
| 4 | x 位置场：`2*(j+0.5)/43 - 1`（左墙 -1 → 右墙 +1），每列常数 | [-1,1] |
| 5 | y 位置场：`2*(i+0.5)/43 - 1`（上墙 -1 → 下墙 +1），每行常数 | [-1,1] |

ch4/ch5 是“到墙的归一化位置场”（常量通道，帮卷积网络知道边界）。没有压入 bullet size/kind 信息。hidden terrain（零面积）不进 obs。
`failure_info` 的字段见上（命中时给出：帧、动作、红心 bbox、子弹 kind/bbox/hs/vs、当时子弹数）。

### 专家 `expert.py`
- `expert_action(state_dict, prev_keys=None) -> int(0..8)`：把 `{"soul":{"bbox","speed"}, "walls":[[x0,y0,x1,y1]], "bullets":[{"bbox","hs","vs"}]}`
  （`env.get_state()` 的格式）交给 `game_harness.battle.compute_dodge_keys_bridge`，再把 keys 映射成动作号。
  planner 返回 `None`/`[]`、state 不可用（无红心/无 walls/退化 box）→ `0 (stay)`。
- 可选 `prev_keys=`：传给规划器的迟滞项（同键 +0.6；真实 `BattleReflexDaemon` 每帧调用时就是带 `prev_keys` 的）。
  **BC 打标签**：逐帧 `expert_action(env.get_state())` 即可（不带迟滞）；要复刻真机可传 `action_to_keys(上一帧动作)`。
- `keys_to_action(keys)`（忽略顺序，未知/空 → 0）、`action_to_keys(i)`、`planner_keys(state_dict, prev_keys=None)`（原始 key 列表）。
- 注意：真实桥接 state 每帧只含当时存活的子弹；仿真里 off-box 但在 margin 内的子弹也在 state 里（对专家只有好处）。

### Pattern 库 `patterns.py`
- 基类 `Pattern(rng, box_size)`：`configure()` 采样本 episode 参数；`spawn(state, frame) -> [descriptor,...]`；`update(state, frame)`（可选，积分后/碰撞前改活子弹）；`describe()`；`reset(seed)`。
  `make_pattern(name|index|class, rng, box_size)`、`PATTERN_NAMES`、`PATTERN_CLASSES`、`PATTERNS_BY_NAME`、`pattern_id()`。
  `spawn` 的 state：`{"box","W","H","frame","soul":{"cx","cy","bbox","half","speed"},"bullets":[live bullets]}`。
- 描述符：`{"bbox","hs","vs","kind", 可选 "bounce"/"ttl"/...}`；用 `make_pattern(name, np.random.default_rng(seed))` 复现。
  **每个 pattern 对 seed 完全确定**（包括 spawn 序列）；`--bench` 之外没有隐藏随机性。
- 缩放：`k = min(W,H)/86.5`，数量/半径等随 box 大小缩放（`box_size=(149,149)` 可用：4 行→7 行、4 列→7 列等）。

| id | 名字 | 内容 / 关键参数（默认 86×87） | 取材 |
|----|------|------------------------------|------|
| 0 | `horizontal_wall` | **wall**：每 ~39–55 帧一堵全高钻石墙（尺寸 10.5–13.5，垂直 2 px 缝），留 31–37 px 洞；洞心首堵在中心附近，之后每堵随机走 ≤18 px；速度 2.2–3.4。**stream**（35%）：每 16–21 帧一颗 8.5–11.5 px 钻石，2.8–3.6 px/f，随机 y，但在飞子弹 y 间距 ≥30 px（不会叠成无解带） | 常规钻石流 / 方块墙 |
| 1 | `corner_spread` | 每 56–79 帧，从离红心最远的角（±12 px 内的角随机）朝红心当前方向 3–5 发 ±8–15° 扇形，2.2–3.2 px/f；**短命**：存活 = 枪口→红心距离 + 6–12 px，且 ≤ 到出口墙距离的 74%（ttl） | 瞄准扇形 |
| 2 | `ring_burst` | 每 80–116 帧，中心半径 18–22.5 px 的环上 10–16 颗 spade 向外 1.9–2.7 px/f；红心当前角度附近跳掉 1–3 颗留“车道”；50% 概率 12–20 帧后补一个更大的环 | spadering（环形 spade） |
| 3 | `spiral` | 发射器绕 box 中心公转（半径 7–15 px，0.020–0.034 rad/f，方向随机）；1–2 臂、每 10–14 帧发一颗，角步 24–36°，起始半径 15–19 px，1.9–2.6 px/f，8–10 px | 旋转弹幕 |
| 4 | `checker_sweep` | 4 行瓷砖（行高 21.75，砖厚 19.25，行间 2.5 px 缝）；每行一个对齐的扫动洞（32–38 px），洞心按正弦左右扫（周期 105–145 帧，速度 ≤ ~1.4 px/f），奇偶行砖块错半砖（棋盘观感）；terrain 由 update() 重定位，`hs`=洞缘真实速度 | K.Round 式移动砖行 |
| 5 | `homing` | jigsaw 式：每 54–79 帧于距红心 ≥32 px 处生成一颗，随机轴；先沿该轴以 1.6–2.6 px/f 追红心坐标 22–36 帧（≤红心速度），再沿同轴朝红心方向冲刺（3.8–5.2 px/f，加速）直到离开；9.5–12 px | jigsaw / chase 弹 |
| 6 | `vertical_columns` | 4 条竖向车道，每 18–27 帧从顶部丢一块（宽 ≤14 px、高 15–19 px），2.8–3.6 px/f，不连续同车道，28–45% 概率丢向红心当前车道 | blockbullet_fall / 竖列掉落 |
| 7 | `bouncers` | 2 颗慢速小弹（7.5–10 px，0.30–0.50 px/f），从边缘距红心 ≥30 px 处发射，四壁刚体反射；间隔 85–115 帧 | 反弹弹 |
| 8 | `scythe` | 大矩形（沿行进方向 36–46 px × 带厚 24–31 px）沿上/下/左/右**边带**以 4.2–5.6 px/f 横穿，随机换带（不连续同带）、交替方向，周期 96–140 帧，提前 8–20 px 在 box 外生成 | bigscythe / 大弹横扫 |
| 9 | `mixed` | 2 个（大 box 2–3 个）轻量发生器并行：spray / aimed / ring / homing / drop / scythe，各按单 family 周期约 ×1.7；不含 bounce；aimed ttl ≤ 出口距离 62%；drop 随机车道并有 20 帧额外预热 | 随机混合 |

### 真实数据校准（`dodge_model/data/battles_20261222.jsonl`，345 帧，2 场 Rabbick 战）
- 该战 box 是 **149×149**（`walls=[[297,96,446,245]]`），不是 86×87：`DodgeEnv(box_size=(149,149))` 或 pattern 的 `box_size` 直接支持。
- 真实子弹 hitbox：`obj_collidebullet` 15×15，`hs/vs = 0/7`（竖直下落 **7 px/frame**，866 条）；`obj_carrotthrower` 25×15，`hs=±4`（4 px/frame，337 条）。soul 15×15，wspeed=4。
- 库内速度：常规 2.2–4.0（spec 的 1.5–4.5 区间）、竖列 2.8–3.6、scythe 4.2–5.6、jigsaw 冲刺 3.8–5.2；bouncers 0.30–0.50。
  **有意放慢**竖列（真实 7 px/f）与 bouncers：桥接规划器只有 3.65 帧 / 14.6 px 前瞻，7 px/f 的竖列和更快的反弹弹会让它频繁致死（无法作为 BC 教师）；
  想练真实速度，可传 `box_size=(149,149)` 并调大相应速度，但要注意标签质量会下降。
- 真实录制样本还很少（2 场、仅 Rabbick 的两种对象），pattern 库主要依据 GML 对象（spadering、blockbullet_fall、jigsawbullet、bigscythe、heartshaper 等）与 spec 常数。

### 专家基准（`expert_action` 每帧驱动，600 帧；40 seeds/pattern，2026-12-22）
| pattern | 完整存活 | 说明 |
|---------|---------|------|
| horizontal_wall | 39/40 | 唯一失败：stream 变体被单发钻石压到墙角（seed 9, 214 帧） |
| corner_spread / ring_burst / spiral / checker_sweep / homing / vertical_columns / scythe | 40/40 | — |
| bouncers | 36/40 | 规划器线性外推、看不见反弹 |
| mixed | 39/40 | 1 次 spray 墙角夹击 |
| **合计** | **394/400 = 98.5%** | 默认测试 seeds 0,1,2 全部 600/600；随机策略平均存活率 ≈ 0.30（ring_burst 0.73 偏高） |

### 已知 caveat / 给训练同学
1. **专家很“近视”**：horizon 仅 3.65 帧、候选位移 14.6 px、无反弹预测、有中心偏好。为让它可存活，多个 family 做了针对性设计
   （角扇形短命弹、对齐且宽 32–38 px 的瓷砖洞、边带 scythe、轴向追踪 jigsaw、慢小 bouncers、竖列宽 ≤14 px 且慢于红心）。
   这些是 **sim2real gap**：真游戏里子弹不会在 74% 处消失、scythe 会扫中间、carrot 以 7 px/f 下落。策略若只在这些 pattern 上训练，可能学到
   “站中心/走廊”“子弹会消失”等捷径；建议训练时做速度/box/角扇形生命等随机化（pattern 参数都是实例属性，可在 reset 后覆盖）。
2. **标签噪声**：bouncers 约 10%、mixed/wall 约 2–3% 的 episode 里专家会死（见上表）；BC 数据里会有少量“错误示范/晚期死亡”。可考虑只用专家存活的帧/轨迹，或给死亡前若干帧降权。
3. **专家逐帧调用**（与真机 daemon 一致）且默认不带 `prev_keys`；不带迟滞时偶尔会左右横跳。可选 `prev_keys` 已验证不报错，但 BC 标注建议固定一种用法。
4. `ring_burst` 对随机策略太友好（随机存活 0.73），训练信号弱；想让环更“爆”，可把 `RingBurst.n` 调大或去掉 skip_lane，但专家存活会下降。
5. 碰撞是严格 bbox AABB 重叠，无 i-frame、无 graze、无伤害值/HP；命中即 terminal。tick 顺序/斜向常数/速度均按 bridge 实测量级写死（30 fps）。
6. env 里保留了一个通用 `homing`（径向追踪）子弹字段和 `shaping` 选项，库内 pattern 未使用（测试覆盖了 shaping 与 jigsaw update；通用 homing 未单测）。
7. `box_size` 缩放只对 149×149 这类更大的 box 做了数量/半径缩放（未在真实录制的 149 数据上回归）；默认 86×87 是主战场。
