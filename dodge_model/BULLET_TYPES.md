# 弹幕种类核查 + 擦弹机制（2026-12-23）

> 范围：dodge_model（仿真 + 训练）与 `exported_data/chapter1/code/CodeEntries/` 的 ch1 GML。
> 本文件回答三件事：① 之前统计过哪些弹幕、这次的录制里实际出现了什么；② 对照 GML 还缺哪些；
> ③ 擦弹（graze / TP）的精确机制与 env 实现。**只读** `game_harness/` 与游戏，未改动 play job。
>
> 行号均为 `exported_data/chapter1/code/CodeEntries/` 下对应 `gml_*.gml` 的行号；下文的
> `obj_*_Create_0` / `Step_0` / `Draw_0` / `Collision_*` 都是该目录里的文件名。
> 数据文件：`dodge_model/data/battles_20261222.jsonl`（1691 帧，2 场 Rabbick）与
> `dodge_model/data/battles_20261223.jsonl`（4147 帧，森林/迷宫各战，被动录制、无按键）。

---

## 0. 一句话结论

1. **录制数据里实际出现的弹幕只有 3 类敌人的 4 种对象家族**：
   - Rabbick：`obj_rabbitbullet`（25×21 跳兔）+ `obj_collidebullet`（15×15 胡萝卜，vs=6）+ `obj_carrotthrower`（投掷器，25×15）
   - Bloxer：`obj_regularbullet`（24×24 `spr_blockbullet`，2×2 加速块）+ `obj_blockbullet_fall`（25×19 落块）
   - Clover：`obj_clubsbullet`（17×5 横条）+ `obj_clubsbullet_dark`（16×16 斜向减速块）+ 小 `obj_regularbullet`（3×3~5×5 三向分裂球）
2. **与"本局预期"的出入**（以 `game_harness/runs/run_play/memory.md` 与录制数据为证）：
   - `room_forest_area4` 实际是 **2 只 Bloxer**（"room_forest_area4: 2 Bloxers"；数据是 24×24 regularbullet + blockbullet_fall），**不是** Hathy/Jigsawry 战；
   - maze1 实际是 **2 只 Rabbick**（rabbitbullet + carrotthrower + 胡萝卜）；maze2 是 **Bloxer**；
   - **Scissordancer 不是战斗敌人**：`obj_scissordancer` 是大地图障碍（`obj_scissordancer_Create_0` 里 `instance_create(x, y, obj_overworldbulletparent)`，`room_cc_4f` 里改为横向移动），只存在于 Card Castle 4F 的推箱子/舞者房间；迷宫战里没有它；
   - Hathy / Jigsawry 截至 21:40 尚未在本局出现（memory 中 0 次），但 GML 里确实有完整战斗对象（Head Hathy/Heartenemy/Jigsawry），属于 **Card Castle 后续/未见到**——本次已按 GML 补了 `hathy`，`homing` 近似 Jigsawry。
3. **原 10 个 pattern 只覆盖了 GML 弹幕的一小部分**（主要是通用钻石/刺球/瓷砖/大镰刀），**没有任何一个覆盖 current run 的 Rabbick/Bloxer/Clover**，也没有 Susie/Lancer 的斧头/黑桃、Hathy 的心形/旋转心、Jigsawry 的拼图弹。本次新增 5 个 family：`rabbick`、`clubs`、`bloxer`、`susie`、`hathy`（编号 10–14，追加在末尾，旧 id 不变）。
4. **擦弹**：`obj_grazebox` 是挂在红心上的 **50×50 心形 mask**（`spr_grazemask`）；子弹（`obj_collidebullet` 家族）碰到它且 `global.inv < 0` 时，首次 `scr_tensionheal(grazepoints)`，之后每帧 `scr_tensionheal(grazepoints/20)`。已在 `env.py` 里实现（心形 mask、首触/持续、重置、`grazepoints=0`、延迟弹、TP 奖励与每回合指标），测试见 `test_graze.py`（55 checks）。

---

## 1. 之前统计过的（已有）vs 录制数据实际

### 1.1 `patterns.py` 原 10 个 family（DESIGN.md 表）

| id | family | 模拟的 GML 原型 | 是否有直接 GML 对象 |
|---|---|---|---|
| 0 | `horizontal_wall` | 常规钻石流 / 方块墙 | 通用（`obj_regularbullet` 家族） |
| 1 | `corner_spread` | 瞄准扇形 | 通用（`obj_dbullet_maker` 的瞄准弹等） |
| 2 | `ring_burst` | 环形 spade（`obj_spadering`） | 有（`obj_spadering_Step_0`，环形刺球；未在本次录制出现） |
| 3 | `spiral` | 旋转弹幕 | 通用/近似（`obj_dbulletcontroller` 旋转类） |
| 4 | `checker_sweep` | K.Round 式移动瓷砖行 | 近似（见 §2.3，K.Round 棋盘的确切战斗生成器未完全追到） |
| 5 | `homing` | Jigsawry 追踪弹（`obj_jigsawbullet`） | 有（`obj_dbulletcontroller` type 80–84；**未在录制出现**） |
| 6 | `vertical_columns` | 竖列落块（`obj_blockbullet_fall`） | 有（Bloxer type 27；录制里是 25×19、**实际极慢**，见 §2.1） |
| 7 | `bouncers` | 四壁反弹小弹 | 近似（Ralsei/`obj_ralseibullet` 类；无直接对应） |
| 8 | `scythe` | 大镰刀（`obj_bigscythe`） | 有（Joker/King 的 bigscythe，`obj_dbulletcontroller_Step_0:1143+`） |
| 9 | `mixed` | 随机混合 | — |

另外 `kround.py`（不在 env 的 `PATTERN_NAMES` 里，用于 K.Round 渲染对比）有 3 个：
`kround_diamonds`（`obj_dbullet_maker`/`obj_dbullet_vert` 的瞄准+竖落钻石）、`kround_jump`（`obj_checkers_enemy`→`obj_checkers_leap` 的跳劈）、
`kround_mix`（`checker_sweep`+钻石+跳劈）。它们**没有**接进 `DodgeEnv` 的 pattern 库。

### 1.2 录制数据里实际出现的子弹（`battles_20261223.jsonl`）

| room | 帧数 | 出现对象（帧数） | 尺寸 / 速度（录制值） | 对应敌人 / 招式 |
|---|---|---|---|---|
| `room_forest_area0` | 161 | `obj_rabbitbullet` 404 | 25×21；hs −3.0…−3.85 | Rabbick type 30（跳兔） |
| `room_forest_beforeclover` | 840 | `obj_regularbullet` 5994；`obj_blockbullet_fall` 960 | 24×24（hs −2.07…−2.34，缓慢加速）；25×19（vs=0，自己走步进） | **Bloxer** type 26+27（memory: "beforeclover: Bloxer"） |
| `room_forest_area3` | 1152 | `obj_regularbullet` 10546（3×3：8155，5×5：1147，4×5：444，5×4：443）；`obj_clubsbullet` 1024；`obj_clubsbullet_dark` 122 | 17×5 hs=−12；16×16 斜向 −13.44→0（摩擦减速）；小球 ≈4 px/f | **Clover** type 2+4（memory: "area3: Clover"） |
| `room_forest_area4` | 835 | `obj_regularbullet` 6455；`obj_blockbullet_fall` 991 | 24×24（hs 从 −2.3 加速到 −6.1）；25×19 | **2× Bloxer**（memory: "area4: 2 Bloxers"） |
| `room_forest_maze1` | 656 | `obj_rabbitbullet` 1501；`obj_carrotthrower` 316；`obj_collidebullet` 566 | 25×21；25×15（hs ±4）；15×15 **vs=6.0** | **2× Rabbick** type 30+32（memory: "maze1: Rabbick×2"） |
| `room_forest_maze2` | 503 | `obj_regularbullet` 3014；`obj_blockbullet_fall` 760 | 24×24；25×19 | **Bloxer** type 27+26 |

> 说明：录制中"墙壁"在战斗回合是 **149×149**（如 `(297,96,446,245)`），另有 86×87 / 112×112 / 136×135 / 155×155 / 167×167 / 170×171 / 165×165 的少量帧，是切换/转场帧；`walls` 每帧只在变宽/变窄的 5–8 帧里出现，不是稳定战斗盒。
> `obj_regularbullet` 在录制里只是"对象名"，24×24 的是 `spr_blockbullet`（Bloxer），3×3–5×5 的是 `spr_clubsball_a/b/c`（Clover 分裂球）——桥接只给了对象名，不看 sprite。
> `battles_20261222.jsonl`：`room_forest_area0`，`obj_carrotthrower` 838、`obj_collidebullet` 2017、`obj_rabbitbullet` 1950（149×149 盒；当时 7 px/f 下落）；本次 20261223 的 maze1 胡萝卜是 6 px/f（对应 2 只 Rabbick 的 `speedmax=6`：`obj_carrotthrower_Step_0:54-66`）。

---

## 2. 按敌人的弹幕对象总表（GML 出处 / 形状 / 运动 / grazepoints / 是否已有 pattern）

图例：✅ 已有 pattern 直接覆盖；🟡 部分覆盖/近似；❌ 缺失（本次新增或仍未建模）；❓ 不确定。

### 2.1 Rabbick（森林 / maze1，本局已见；**缺失 → 新增 `rabbick`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_rabbitbullet` | `obj_rabbitbullet_Create_0:18-23`（hspeed=−3−rand(1)、jumpspeed=8+rand(4)、jumpheight=50+rand(10)、image 2×）；`obj_rabbitbullet_Step_0:10-12`（y=bottomy+sin(t/jumpspeed)·jumpheight−jumpheight）；`obj_dbulletcontroller_Step_0:647-664`（type 30，bmax=34/46/60 帧，从右边缘生成） | `spr_rabbitbullet` 30×30（**录制 hitbox 25×21**），兔子形；水平从右往左跳 | hs −3…−6；竖直正弦跳（振幅 50–60、周期 ≈50–75 帧）；每 34/46/60 帧一只 | **9**（`obj_rabbick_enemy_Step_0:88-89` 设 dc.grazepoints=9，`scr_bullet_inherit:6` 覆盖 Create 的 5） | ❌→ `rabbick`（默认降速：hs 2.6–3.4、跳 26–36；注释里保留真实值） |
| `obj_carrotthrower` | `obj_carrotthrower_Step_0:36-85`；`obj_dbulletcontroller_Step_0:665-680`（type 32 只生成一个） | `spr_rabbitthrower` 28×24（录制 25×15）；在盒子顶端横向 | 4 px/f 横移，对齐红心列（\|x−(heart.x+10)\|<30）后抛；动画 3 帧 + `alarm[4]` 15（2/3 只时 22/30）帧后再抛 | 投掷器自身**不参与伤害**（不是 `obj_collidebullet`，graze 只看 collidebullet 家族） | 同上 |
| 胡萝卜 = `obj_collidebullet` | `obj_carrotthrower_Step_0:50-68`（`instance_create(x,y,obj_collidebullet)`、`vspeed=speedmax` 7/6/5、`spr_carrotbullet`、image 2×） | 15×15（录制） | 正下方 **6–7 px/f** 直线下落；只在红心附近 ±30 px 内抛 | **9**（继承控制器） | ❌→ `rabbick`（默认 2.8–3.4 px/f，真实 6–7 查注释） |

### 2.2 Bloxer（beforeclover / area4 / maze2，本局已见；**部分缺失 → 新增 `bloxer`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_regularbullet` + `spr_blockbullet`（type 26 的 2×2 块） | `obj_bloxer_enemy_Step_0:87-103`（type 26/27）；`obj_dbulletcontroller_Step_0:527-585`：每 35/52.5/77 帧（1/2/3 只）在盒子右侧 2×2（间距 80）生成 4 块，`hspeed=-2`、`vspeed=-y_o_o/160`、`friction=-0.07`（向左加速）、alpha 0→1 | `spr_blockbullet`，**录制 24×24** 方块 | hs −2 起步、每帧 −0.07 加速（录制到 −6.1）；纵向 ±0.5；从右往左扫 | **5**（`obj_bloxer_enemy_Step_0:93,102`；type 26/27 都设 5） | 🟡 `vertical_columns` 只覆盖落块；2×2 块 ❌→ 新增 `bloxer`（spawn 间距 80、x 起点受 remove_margin 限制，注释说明） |
| `obj_blockbullet_fall`（type 27） | `obj_blockbullet_fall_Create_0:5-8`（xpos 0–3、fallspeed=5、ypos=-8）；`Step_0:11-26`（每 5 帧 ypos+1，堆叠）；`Step_0:40-46`（锚在盒子底部）；`Step_0:47-51`（**grazed==1 后 grazepoints=0**）；`obj_dbulletcontroller_Step_0:586-646`（每 15/25.5/34.5 帧一列，4 列） | `spr_blockbullet_mini` 34×28；**录制 25×19** | **每 5 帧才落 1 px**（很慢的堆叠柱），到底堆住 | **5**，但**只付一次**（`graze_after=0`） | 🟡 `vertical_columns`（速度 2.8–3.6 px/f 是"过快"的近似，非真实 0.2 px/f；true 行为见注） |

> `vertical_columns` 的 2.8–3.6 px/f 与 GML 的 0.2 px/f 差异很大：真实 Bloxer 的落块是"慢慢堆满 4 列"的压迫，不是快速下落。本次 `bloxer` 只做 2×2 块；落块仍由 `vertical_columns` 近似（`obj_blockbullet_fall` 的 graze 单次特性已在 env 的 `graze_after=0` 支持，但 `vertical_columns` 的描述符还没标，见 §5.3）。

### 2.3 Clover（area3，本局已见；**缺失 → 新增 `clubs`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_clubsbullet` | `obj_clubsenemy_Step_0:99-118`（type 2）；`obj_dbulletcontroller_Step_0:38-59`：每 20·ratio 帧从屏幕左/右外（view−20 / view+660）随机 y 生成，speed 12、direction 0/180；`obj_clubsbullet_Collision_obj_battlesolid:1-37`：碰墙裂成 3 个 clubsball（speed−6 沿原向、speed−8 偏 ±25°） | `spr_clubsbullet` 34×34，**录制 hitbox 17×5**（细长横条） | 水平 12 px/f；撞墙分裂；录到 hs=−12 | 对象本身没有 Create（`grazed/grazepoints` 未在导出里定义）；分裂球各 **3**（`Collision:10,22,34`）。模拟取 3 | ❌→ `clubs`（横条降速到 6–7.2；不实现分裂，见注释） |
| `obj_clubsbullet_dark` | `obj_clubsenemy_Step_0:99-118`（type 4）；`obj_dbulletcontroller_Step_0:96-131`：每 30·ratio 帧在红心 225°/315° 方向 400 px 外生成，朝红心 speed 20、friction 1；`obj_clubsbullet_dark_Step_0:2-50`：第 15/19/23 帧各裂 3 个球（speed 4、±17°、grazepoints 2） | `spr_clubsbullet_dark` 34×34，**录制 16×16**；`spr_clubsball_a/b/c` 小球（录制 3×3–5×5） | 斜向 20 px/f 减速（录到 −13.44 → 0）；分裂 9 球 | **1**（`obj_clubsbullet_dark_Create_0:5`）；分裂球 **2**（`Step_0:16,28,40`） | ❌→ `clubs`（从红心上左/右上 54–66 px 处生成、减速穿过；不实现分裂） |

### 2.4 Susie & Lancer 战（`fightsusie`，即将到来；**缺失 → 新增 `susie`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_axebullet` | `obj_susieenemy_Step_0:29-39`（type 85）；`obj_dbulletcontroller_Step_0:871-984`：每 27 帧在 view+540（盒右侧外）以 y=盒子中心生成；`obj_axebullet_Create_0:6-14`：hs −7.6−rand(1.5)、vs −2+rand(4)、gravity 0.13（向左）、graze over 写 | `spr_axebullet_b` 32×30，image 2×；**录制未见（hitbox 估计 24×22）** | 从右向左加速进入（真实入场约 10 px/f） | **4** 在 Create，但被 `scr_bullet_inherit` 覆盖为 **5**（`obj_susieenemy_Step_0:33-34` 设 dc.grazepoints=5） | ❌→ `susie`（默认 2.2–2.8 px/f + 0.04 加速；注释给真实值） |
| 下落黑桃 = `obj_regularbullet` + `spr_spadebullet` | `obj_dbulletcontroller_Step_0:328-360`（type 20；Susie `Step_0:45-50` / Lancer `obj_lancerboss2_Step_0:65-76`）：每 8 帧在红心列 ±80 px 的顶部生成，vs=3、gravity 0.3、hs ±0.6 | `spr_spadebullet` 36×34；**录制未见，hitbox 估计 14×14** | 下落 3 px/f + 0.3 加速，略飘 | **3**（`obj_susieenemy_Step_0:49-50`、`dc.grazepoints=3`） | ❌→ `susie`（默认 vs 2.0–2.4 + 0.05 重力） |
| 侧向黑桃 = `obj_regularbullet` + `spr_spadebullet` | `obj_dbulletcontroller_Step_0:362-418`（type 21；`obj_lancerboss2_Step_0:77-88`）：每 9 帧从盒左/右边缘随机 y 生成，direction 0/180、speed 5、friction −0.1（加速） | 同上 | 横向 5 px/f 加速 | 未显式赋（控制器 Create 默认 1；`obj_regularbullet` 默认 5）→ **不确定**，模拟取 5 | ❌→ `susie`（默认 2.4–2.9 + 0.05 加速） |

### 2.5 Hathy / Head Hathy（Card Castle 后续，本局未见；**缺失 → 新增 `hathy`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_heartshaper`（type 1 环） | `obj_headhathy_Step_0:72-80`（type 33，ratio 1.3−n/10，`maxradius=50`）；`obj_heartenemy_Step_0:71-...`；`obj_heartshaper_Step_0:19-110`：16 颗心，半径 160 起、每帧 −4 到 ≤maxradius，再 +8/帧并淡出；位置 `x=sin(πt/8+siner/20)·r, y=cos(...)·r`；`grazepoints=2`（:29） | `spr_heartbullet` 18×18 | 16 心环绕盒子中心收缩/旋转，到 r≈maxradius 后散开淡出 | **2** | ❌→ `hathy`（16×16 环，r 67→40（86 盒）/ r=0.46·S；真实 maxradius=50 见注释） |
| `obj_spinheart` | `obj_headhathy_Step_0:64-66`（joker=1）；`obj_heartenemy_Step_0:64-66`；`obj_smallcheckers_enemy_Step_0:47-51`（K.Round 的小棋子也用）；`obj_spinheart_Create_0:1-14`（生成在 obj_heart 位置、grazepoints=5）；`Step_0:27-39`（朝 image_angle 发射，speed 2.5，friction −0.5，joker 时 5）；`Step_0:41-44`（image_angle+=24 旋转）；`Step_0:81-90`（**grazed 每 15 帧清零**） | `spr_spinheart` 41×41，image_xscale 4→1；**录制未见，hitbox 估计 18×18** | 在红心处出现→旋转蓄力（15+10+spinmax(26–37) 帧）→朝上/下/左/右之一发射，2.5 px/f + 加速度 0.5 | **5**；`graze_reset=15` | ❌→ `hathy`（避开了"生成在红心导致 planner 必死"：改为在过红心的 cardinal 车道旁 26 px 生成，`delay=charge+2` 后发射；见注释） |

### 2.6 Jigsawry（Card Castle 后续，本局未见；**近似覆盖 `homing`**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_jigsawbullet` | `obj_jigsawryenemy_Step_0:94-120`（type 80–84；`dc.grazepoints=4` 被 `scr_bullet_inherit` 覆盖到子弹，但 `obj_jigsawbullet_Create_0:2` 显式 0 → 以 0 为准）；`obj_dbulletcontroller_Step_0:775-869`（每 40/30/26/19/14 帧成对生成，side 0/1/2/3）；`obj_jigsawbullet_Step_0:10-36`（追踪轴 3 px/f）；`:39-57`（track 30 帧后 speed 4、gravity 1.2 持续 10 帧；joker 时 speed 6/gravity 1.6） | `spr_jigsawbullet` 40×40 | 从红心上下/左右 150 px 外出现，沿一侧轴以 3 px/f 追红心，然后沿该轴冲刺（4 px/f，带 10 帧加速度） | **0**（`obj_jigsawbullet_Create_0:2`；`scr_bullet_inherit` 会覆盖成控制器值，但本体 Create 为 0——**不确定**） | 🟡 `homing`（追踪→冲刺的近似；轴线与 gravity 的实现语义见 §6 不确定项） |

### 2.7 K.Round（Card Castle boss，后续；**部分覆盖 `checker_sweep` + `kround.py`，未见录制**）

| 对象 | GML | sprite / 形状 | 运动 / 速度 / 节奏 | grazepoints | pattern |
|---|---|---|---|---|---|
| `obj_checkers_enemy` → `obj_checkers_leap` | `obj_checkers_enemy_Step_0:88-95`（每回合生成 leap）；`obj_checkers_leap_Create_0:1-18`（grazepoints=6）；`Step_0:39-73`（jumptimer 20→10 帧，vspeed −15/−17、gravity 1、hspeed=(heart.x+8−w/2−x)/28，落地后蹲，4 跳后回位）；`Step_0:175-202`（落地生成 6 片 `spr_checkershrapnel` 碎片：speed 6+rand、gravity 0.25）；`Step_0:205-260`（leapmode 2：摆腿 + 24 帧后每 3 帧丢 `spr_checkershrapnel` vs=3）；`Step_0:324-352`（leapmode 3：4 发瞄准碎片 speed 3.5+rand）；`Step_0:463-471`（grazed 每 10 帧清零） | `spr_checkers_*` 43×77，image 2× | 追红心列的跳劈 + 落地碎片/魔力弹 | **6**；`graze_reset=10` | 🟡 `kround_jump`（`kround.py`，未接进 env）；碎片未建模 |
| 棋盘瓷砖 | 最接近：`obj_checker_animtest_Step_0:219`（`scr_marker(..., spr_checkertile_bullet)`）；`obj_ob_checkertile` 是大地图（`obj_ob_gen_Step_0:5-13`） | `spr_checkertile_bullet` 118×40 | 移动瓷砖行/棋盘洞 | 未直接确认（默认按 `obj_regularbullet` 5） | 🟡 `checker_sweep`（近似；**确切战斗生成器未追到**，`kround_mix` 组合它） |
| `obj_spinheart` | 见 2.5（`obj_smallcheckers_enemy_Step_0:47-51` 也会生成） | 同上 | 同上 | 5，reset 15 | `hathy` 的 spinheart 同款 |

### 2.8 其他 Card Castle 敌人 / 通用对象（**大多缺失或仅近似；未在本次录制出现**）

| 对象 | GML（出处） | 形状 / 运动 | grazepoints | 覆盖 |
|---|---|---|---|---|
| Rudinn Ranger → `obj_dbulletcontroller` type 1 | `obj_rudinnranger_Step_0:75-81`；`obj_dbulletcontroller_Step_0:20-37`（每 9·ratio 帧在红心列 ±140 px 的上/下方生成 `obj_dbullet_vert`） | `obj_dbullet_vert`：`spr_diamondbullet_vert` 33×33；`Draw_0:11-27` 淡入后朝红心 y 方向加速（vs 1/gravity 0.2 或 vs −2/gravity 1），速度 ≤8 | 5（`Create_0:13`） | 🟡 `kround_diamonds` 的竖落 + `homing` 的轴向追踪近似；env 无专门 family |
| Diamondenemy → type 0 / type 1 | `obj_diamondenemy_Step_0:64-71`；`obj_dbulletcontroller_Step_0:1-37`（type 0 每 12·ratio 帧在红心周围 140–220 px 生成 `obj_dbullet_maker`；type 1 同 Rudinn 的 vert） | `obj_dbullet_maker`（`spr_diamondbullet_form` 33×32，`Draw_0:25-38`）：瞄准后每 5 帧一颗 `spr_diamondbullet`，speed **6**，`grazepoints` 5（`Create_0:5`） | 5 | 🟡 `kround_diamonds`（`kround.py`）/ `corner_spread` 近似 |
| Jigsawry | 见 2.6 | — | 0 | `homing` |
| Clover（Card Castle 再战） | 见 2.3 | — | — | `clubs` |
| Ponman → `obj_regularbullet` | `obj_ponman_enemy_Step_0:389-400`：从敌人眼位发射，speed 2、friction −0.11（加速）；带重力/反弹（后续行） | `spr_diamondbullet` 33×32（? hitbox 未必 33） | 默认 5 | ❌ 未建模（可并入 `corner_spread`/`homing` 类） |
| K.Round 小棋子（`obj_smallcheckers_enemy`） | `obj_smallcheckers_enemy_Step_0:47-51`（生成 spinheart） | 见 2.5 | 5 | `hathy` 的 spinheart |
| Joker（boss） | `obj_joker_Other_15:13-195`：16 个攻击类型（type 46/47/48/49/50/61/62/65/68/70/71/72/73/74/75/76/77/25），`dc.grazepoints` 逐招 2–4；`obj_dbulletcontroller_Step_0:987-1673`：类型 45–50 的 suitbomb（`obj_suitbomb`：`Step_0:52-97` 黑桃/方块 speed 8、心形炸弹 `obj_heartbomb_blast`、梅花）、type 55–58 bigscythe/carousel（`obj_carouselbullet` grazepoints=10）、type 60–62 链条、type 65–77 等；`obj_joker_teleport`（grazepoints 4）、`obj_skychain`/`obj_fadechain` | 复杂；sprite/速度见各自 Create | 2–10（per-attack） | ❌ 未建模（后续工作；`scythe` 只覆盖 bigscythe 一部分） |
| King（boss） | `obj_king_boss_Other_15:8-141`：type 21/23（侧向黑桃）、34/35；`obj_king_body_Step_0:26-65` 生成 `obj_chainking`；`obj_chainking_Step_0:32-40` 生成 `obj_chain_of_hell`（grazepoints 3）/`obj_wavechain`（6）/`obj_finalchain`（3）；`obj_king_boss_Other_15:22,68,153` 把 chainking.grazepoints 设为 6 | 链条/大黑桃/旋转链王 | 3/6 等 | ❌ 未建模 |
| Lancer boss（非 Susie 战，见 `fightsusie` 之外的 Lancer 战） | `obj_lancerboss2_Step_0:65-90`（type 20/21）；`obj_lancerboss*` 的 charge、`obj_chain_of_hell`、`obj_wavechain`、`obj_lancerbike`（grazepoints 10）/`obj_lancerbike_neo`（4） | — | 3/5/10 | 🟡 type 20/21 在 `susie` 里；chain/bike 未建模 |
| 通用反弹球 `obj_ralseibullet` | `obj_ralseibullet_Create_0:4-6`（grazepoints=5）；`obj_ralseienemy_Step_0` 生成 | `spr_smallbullet` 16×16 | 5 | `bouncers` 近似 |
| 环形刺球 `obj_spadering` | `obj_spadering_Step_0:13-25`（`obj_collidebullet` + `spr_spadebullet`，speed 26、image_xscale=size）；`:32-38`（speed*=0.87 减速）；`:44-66`（逐颗改为反方向 speed −3.4 + gravity） | `spr_spadebullet` 36×34 | 对象自身无 Create → 依赖调用者/默认；**不确定**（模拟取 5） | ✅ `ring_burst` 近似（spadering 的"先飞入再逐颗反打"未完全复刻） |
| 大镰刀家族 `obj_bigscythe` | `obj_bigscythe_Create_0:6-8`（grazepoints=10）；`Step_0:1-34`（按 type 0/1 在 x/y 越过 ±100 时反向加速 0.5；**grazetimer 每 3 帧清零 grazed**）；`obj_dbulletcontroller_Step_0:1137-1175`（type 55–58） | `jokerscythebig_mask` 72×67 | 10，`graze_reset=3` | ✅ `scythe`（已带 10/reset 3）；部分招式未建模 |
| `obj_centerscythe` / `obj_laserscythe` / `obj_carouselbullet` / `obj_chain*` | `Create` 的 grazepoints：centerscythe **3**（Create:2；Step:109-114 reset）、laserscythe **15**（Create:2；Step:52-58 grazed=2）、carousel **10**（Create:13）、chain_of_hell **3**（Create:15）、chainking **3**（Create:12；King 设 6）、wavechain **6**（Create:25）、finalchain **3**（Create:38）、skychain **3**（Create:10）、fadechain **3**（Create:6） | 各 sprite 见 `all_objects.txt`（48×45、120×89、39×39…） | 3–15 | ❌ 未建模（Joker/King 专属） |
| `obj_suitbomb` 系列 | `obj_suitbomb_Step_0:1-105`（type 0 黑桃环 speed 8、type 1 钻石、type 2 心形炸弹→`obj_heartbomb_blast`（`Step_0:1-29`：4 颗 `spr_heartbullet` 追踪 speed 7）、type 3 梅花 speed 8） | 24×24 | 默认 5（`obj_regularbullet`） | ❌ 未建模（Joker） |

---

## 3. 擦弹（graze / TP）机制核实

### 3.1 判定几何

| 事实 | 证据 |
|---|---|
| grazebox 挂在红心上，创建/每帧跟随 | `obj_heart_Create_0.gml:8`：`instance_create(x + 10, y + 10, obj_grazebox)`；`obj_grazebox_Create_0.gml:1-5` 与 `obj_grazebox_Step_2.gml:1-5`：`x = obj_heart.x + 10; y = obj_heart.y + 10` |
| 红心 sprite 为 `spr_dodgeheart` 20×20；红心"中心"是 `heart.x+10, heart.y+10`（其它脚本用 `obj_heart.x+8/+10` 当中心） | `all_objects.txt:155`（spr_dodgeheart 20x20）；`obj_carrotthrower_Step_0.gml:36`（+10）；`obj_dbullet_maker_Create_0.gml:15`（+8） |
| grazebox 用 **50×50 心形 mask** `spr_grazemask`（不是红心的 15×15 伤害 mask） | `ch1db/sprite_evidence.tsv`：`spr_grazemask  OBJ_DEFAULT|OBJ_MASK  obj_grazebox|obj_dbulletcontroller`；`ch1db/frames_manifest.tsv`：`spr_grazemask 1 帧 50×50`；`exported_sprites/ch1_all/frames/spr_grazemask/frame00.png` 的 alpha 覆盖率 81.1%，row 0 只占 x8–41、row 8–30 全宽、row 49 占 x19–30 |
| 因此仿真的 graze 区 = 以红心中心为圆心、**50×50 心形**；红心伤害盒仍是 15×15 | 本文件 §3.2；`env.GRAZE_ROW_SPANS`（50 行 span 表，直接来自 `spr_grazemask` alpha）+ `rect_graze_overlap()` |
| 精度不确定性 | `spr_grazemask` 的 sprite origin 未从 data.win 里读出（导出只含图像/尺寸）；按 `heart.x+10` 是红心中心、grazebox 的 x/y 就在红心中心、mask 50×50 对称，采用**居中**解释。若实际是矩形 mask，则四角 19% 的面积会多算 graze——`_mask` 已按心形精确建模，两者都可在 `GRAZE_ROW_SPANS` 一处改 |

### 3.2 判定公式（`obj_grazebox_Collision_obj_collidebullet.gml:1-42`）

对每颗与 graze 区重叠的 `obj_collidebullet` 家族子弹，且 `global.inv < 0`（非无敌/非受击帧）：

```gml
with (other) {
  if (global.inv < 0) {
    if (grazed == 1) { scr_tensionheal(grazepoints / 20); ... grazetimer = 3/2 ... }
    if (grazed == 0) { grazed = 1; scr_tensionheal(grazepoints); ... grazetimer = 10; }
  }
}
```

- `scr_tensionheal(arg0)`（`scr_tensionheal.gml:1-8`）：`global.tension += arg0; if (global.tension > global.maxtension) ...`。即 **TP（tension/百分比）直接加上 grazepoints**；同名 `timepoints` 只减 `global.turntimer`（回合计时），与 TP 无关。
- 一个**子弹**的 `grazed` 在第一次接触后置 1，**默认永不清零**（`obj_regularbullet` 没有清零逻辑）→ 之后只要还在 graze 区里，**每帧**给 `grazepoints/20`。
- `grazepoints` 是子弹的变量：多数在 Create 里设，由 `scr_bullet_inherit` 在生成时用控制器的值覆盖（`scr_bullet_inherit.gml:5-12` 同时 `grazed=0, grazetimer=0`）。
- **会清零 grazed 的对象**（可以重复"首触"）：`obj_spinheart`（15 帧，`Step_0:81-90`）、`obj_bigscythe`（3 帧，`Step_0:29-34`）、`obj_checkers_leap`（10 帧，`Step_0:463-471`）、`obj_centerscythe`（3 帧，`Step_0:109-114`）、`obj_laserscythe`（`Step_0:52-58`，grazed=2）、`obj_growtangle_bouncer`（3 帧）、`obj_finalchain`（`Step_0:339-351`）。
- **只付一次**：`obj_blockbullet_fall`（首次 grazed 后把 `grazepoints=0`，`Step_0:47-51`）——`env` 里用 `graze_after=0` 表示。
- `obj_jigsawbullet` 的 `grazepoints=0`（`Create_0:2`）：会置 `grazed=1`，但 TP 加 0（仍算 graze 接触）。
- 任何在 graze 区里但**不与红心 15×15 伤害盒重叠**的子弹只擦弹、不掉血；重叠则先结算伤害（`obj_heart_Collision_obj_collidebullet` → `event_user(5)` → `obj_collidebullet_Other_15` → `scr_damage`）。`scr_damage` 里受击会进入无敌（`global.inv`），所以**受击帧不擦弹**。

### 3.3 各对象 grazepoints 一览（GML 行号）

| grazepoints | 对象（出处） |
|---|---|
| 0 | `obj_jigsawbullet_Create_0:2` |
| 1 | `obj_clubsbullet_dark_Create_0:5`；`obj_dbulletcontroller_Create_0:8`（控制器默认，多数招式会覆盖） |
| 2 | `obj_heartshaper` 的心（`obj_heartshaper_Step_0:29`）；`obj_clubsbullet_dark` 分裂球（`Step_0:16,28,40`） |
| 3 | `obj_clubsbullet` 分裂球（`Collision:10,22,34`）；`obj_chain_of_hell`（`Create:15`）；`obj_chainking`（`Create:12`，King 改 6）；`obj_centerscythe`（`Create:2`）；`obj_finalchain`（`Create:38`）；`obj_skychain`（`Create:10`）；`obj_fadechain`（`Create:6`）；Blackspade 雨 type 20（`obj_susieenemy_Step_0:49-50`） |
| 4 | `obj_chasebullet_Create_0:2`；`obj_axebullet_Create_0:12`（Susie 实际覆盖为 5）；`obj_lancerbike_neo_Create_0:2` |
| 5 | `obj_regularbullet_Create_0:2`（**绝大多数**弹的默认）；`obj_rabbitbullet`（Create 5，Rabbick 实际 9）；`obj_spinheart`（`Create:13`）；`obj_dbullet_maker`（`Create:5`）；`obj_dbullet_vert`（`Create:13`）；`obj_ralseibullet`（`Create:5`）；`obj_carousel?` 10 见下；`obj_checkers_*` 6；`obj_lancerbike` 10 |
| 6 | `obj_checkers_leap`（`Create:12`）；King 的 `obj_chainking`（`obj_king_boss_Other_15:22,68,153`）；`obj_wavechain_Create_0:25` |
| 9 | Rabbick 的 `obj_rabbitbullet` 与胡萝卜（`obj_rabbick_enemy_Step_0:88-89,97-98` 覆盖） |
| 10 | `obj_bigscythe_Create_0:7`；`obj_carouselbullet_Create_0:13`；`obj_lancerbike_Create_0:2` |
| 12 | `obj_dbulletcontroller_Step_0:1426`（某招式） |
| 15 | `obj_laserscythe_Create_0:2` |
| 2–4 | Joker 每招（`obj_joker_Other_15:16,26,37,50,63,68,90,100,110,133,142,154` 等） |

> 注意 `obj_dbulletcontroller` 的 `grazepoints` 默认是 1，而 `obj_regularbullet` 的默认是 5。哪个生效取决于调用处有没有 `scr_bullet_inherit` 以及有没有在 `instance_create` 之后显式赋值。本审计对每个敌人招式读了调用点（见 §2 表）；"不确定"标在表里。

---

## 4. env / patterns 的映射与实现

### 4.1 新增（`patterns.py` 追加，id 10–14）

| id | family | 原型 | 关键模拟参数（默认 86×87） | grazepoints / reset |
|---|---|---|---|---|
| 10 | `rabbick` | `obj_rabbitbullet` + 胡萝卜 | 跳兔 25×21，hs 2.6–3.4，跳 26–36/周期 10–14，每 38–52 帧；胡萝卜 15×15，vs 2.8–3.4，每 24–33 帧（真实 6–7 见注释） | 9 / 9 |
| 11 | `clubs` | `obj_clubsbullet` + `obj_clubsbullet_dark` | 横条 17×5，hs 6.0–7.2，每 18–25 帧；暗块 16×16，斜向 6.5–7.5 减速（0.28–0.34），每 28–36 帧；不实现三向分裂 | 3 / 1（touched: 1，持续 gp/20） |
| 12 | `bloxer` | type 26 的 2×2 `spr_blockbullet` 块 | 24×24，间距 80，hs 1.8–2.3、每帧 −0.07、上限 7.5；每 31–40 帧 | 5 |
| 13 | `susie` | type 85 斧 + type 20 黑桃雨 + type 21 侧黑桃 | 斧 24×22，hs 2.2–2.8 + 0.04 加速，每 40–48 帧；黑桃 14×14，vs 2.0–2.4 + 0.05 重力，每 18–23 帧；侧黑桃 2.4–2.9 + 0.05，每 24–31 帧 | 5 / 3 / 5 |
| 14 | `hathy` | `obj_heartshaper`(type1) + `obj_spinheart` | 16 心环 16×16 从 r=0.80S 收缩到 0.46S 再散开（每 72–100 帧）；旋转心 18×18 在过红心的 cardinal 车道旁 26 px 处、charge 24–36 帧后发射（2.5 + 0.5/帧，max 8，每 52–72 帧） | 2 / 5，reset 15 |

**为什么新 family 的默认速度大多低于真实值**：BC 教师 `compute_dodge_keys_bridge` 只有 3.65 帧 / 14.6 px 前瞻；25×21 的跳兔、24×22 的斧头、17×5 的 12 px/f 横条都超出它的能力（实测：rabbick 专家 0/20、susie 2/20 存活；clubs/bloxer/hathy 在降速后 20/20）。这是 **sim2real gap** 的已知部分（`DESIGN.md` 已记），本次的处理是：新 family 的默认参数让 BC 至少能采到数据，**真实速度/复杂机制写在每个类的 docstring 注释里**，RL 阶段再在含这些 family 的混合分布上训练；真实速度测试可通过实例属性覆盖（如 `carrot_speed=6.5`）。`BULLET_TYPES.md` 与 `TRAIN_REPORT.md` 都保留真实值，便于后续把 sim 调回真实。

### 4.2 原 family 的 grazepoints 补齐

- `homing`（jigsaw）子弹现在带 `grazepoints=0`（`jigsaw_bullet`，`patterns.py`）。
- `scythe`（bigscythe）子弹带 `grazepoints=10`、`graze_reset=3`（`Scythe.spawn` 与 `Mixed` 里的 scythe 生成）。
- 其余子弹用 env 默认 `grazepoints=5`、`graze_after=0.25`（`obj_regularbullet`）。
- **未做**：`vertical_columns` 的 `obj_blockbullet_fall` 尚未带 `graze_after=0`（GML 是只付一次）；`bouncers` 无直接 GML 对应，默认 5。

### 4.3 `env.py` 的 graze 实现（关键点）

- `GRAZE_SIZE=50`、`GRAZE_HALF=25`、`GRAZE_ROW_SPANS`（50 行，来自 `spr_grazemask`）、`GRAZE_BANDS`（合并等宽行）、`rect_graze_overlap(soul_cx, soul_cy, bbox)`（严格重叠，相切不算）。
- `_graze_step()`：逐 live bullet（跳过 `delay>0`）；`graze_reset>0` 且 `grazed` 时计时并在到点清零；与心形区重叠 → `contacts+=1`；`grazed` 为真 → 加 `graze_after`；否则置 `grazed=True`、`events+=1`、加 `grazepoints`；有接触则 `frames+=1`、`graze_tp+=此帧TP`。
- 顺序：先算命中（`_collision_index`）；**命中帧不擦弹**；未命中才 `_graze_step`，`reward += graze_reward * TP`（`graze_reward` 默认 0，保持旧 `+1/-10` 兼容；训练 RL 用 0.15）。
- `info`：每步有 `info["graze_tp"]`（当帧）；终止步（hit 或 timeout）有 `info["graze"] = {tp, events, contacts, frames, frames_alive, rate, tp_per_frame}`；env 属性 `graze_tp / graze_events / graze_contacts / graze_frames`。
- 新增的 bullet 可选字段：`grazepoints`、`graze_after`、`graze_reset`、`delay`（前 N 帧不参与碰撞/擦弹）、`unsafe_spawn`（绕过出生点公平过滤，仅 `hathy` 的 spinheart 历史上会用；当前实现改为偏移 26 px，不再用 unsafe_spawn）。
- 观察不变：仍是 `(6,43,43)`，**没有把 graze/TP 放进 obs**（保持旧 policy、`policy_dodge.build_obs` 与所有 checkpoint 兼容；新模型是"状态→动作"的纯推理，不需要 TP 输入）。episode 指标只在 `info`/`eval` 里。

### 4.4 记录指标（eval.py 扩展）

`run_eval`/`aggregate`/`write_report` 现在同时输出（per pattern 与 overall）：
- `mean_graze_tp`（每回合 TP）、`mean_graze_events`（每回合首次擦弹次数）、`mean_graze_contacts`、`mean_graze_frames`、`graze_rate = Σframes / Σalive_frames`、`graze_tp_per_frame`。
- 报告里新增 "Graze / 擦弹" 总表与 per-pattern 表；CLI 打印也多了 `graze_tp / graze_ev / graze_rate` 三列。

---

## 5. 已有 / 缺失 / 不确定（清单）

### 5.1 已有（本次之前）
- `patterns.py` 10 family（见 §1.1）；`kround.py` 3 个 K.Round 渲染用 pattern（未接 env）；`data/battles_*.jsonl` 的 6 个 room 录制（只覆盖 Rabbick/Bloxer/Clover）。

### 5.2 本次补齐（新 family，含 GML 注释）
- `rabbick`、`clubs`、`bloxer`、`susie`、`hathy`（§4.1）。
- 擦弹：env 判定 + TP + 奖励 + 每回合指标；eval 报告；`test_graze.py`（55 checks）；`test_env.py` 更新到 15 family（449 checks 全过）。
- 训练：`train_v2.py`（BC→DAgger→PPO+KL/graze，holdout=spiral,scythe）。

### 5.3 仍缺失 / 只近似（按优先级）
1. **Jigsawry 的 `homing` 是近似**：GML 的 "track 30 帧→speed 4 + gravity 1.2×10 帧" 的物理方向语义与 env 的"同轴冲刺"不完全一致（env 没有 gravity 字段，jigsaw_update 是手写运动）；`obj_jigsawbullet_Create` 的 grazepoints=0 是否被 `scr_bullet_inherit` 覆盖成 4 需实测（录制到 Jigsawry 时才能定）。
2. **K.Round 棋盘**：未找到确定的战斗生成器；`checker_sweep` 只是近似；`kround_jump` 的碎片/魔法弹、`leapmode` 2/3 未建模。
3. **Joker / King / Lancer 的 chains、carousel、suitbomb、centerscythe、laserscythe、heartbomb**：均未建模（只有 `scythe` 近似 bigscythe）。
4. **Ponman** 的加速弹未建模。
5. **`vertical_columns`** 的 `obj_blockbullet_fall`：真实 0.2 px/f + 单次 graze；env 是 2.8–3.6 px/f + 持续 graze（可加 `graze_after=0` 但会与旧 eval 数字变化，本次未改旧 family 行为）。
6. **`spadering` 的"先以 26 px/f 飞入、减速 0.87、再逐颗 reverse(−3.4)+gravity"** 只做了 `ring_burst` 的简化版。
7. **`obj_carrotthrower`** 的横向对齐/抛投节奏在 sim 里简化成"每 24–33 帧在红心列附近掉落"；`obj_rabbitbullet` 的 `image_alpha` 淡入/`active` 延迟、`obj_clubsbullet` 的三向分裂、`obj_clubsbullet_dark` 的三波分裂都未模拟。
8. **graze 的自定义 object 列表**：`obj_regularbullet_permanent` 没有 Create（默认变量来自调用方），部分 Joker 招式用它的 grazepoints 未知；`obj_clubsbullet` 本身没有 Create，模拟取了 3。

### 5.4 不确定（需在真机/录制里确认）
- `spr_grazemask` 的 **mask 类型（precise vs rectangle）与 origin**：本实现按 50×50 居中、心形 precise（α>10 的行 span）近似；若 origin 不是中心/矩形，需改 `GRAZE_ROW_SPANS` 或改成 50×50 矩形（一处常量）。
- 黑桃 hitbox：`spr_spadebullet` 36×34 但实际 mask 未知（录制里没出现过黑桃）→ 模拟取 14×14；斧头 `spr_axebullet_b` 32×30 → 取 24×22；旋转心 41×41 → 取 18×18；心环 18×18。这些会在录像里一旦出现就能校准。
- `obj_checkers_leap` 的 hitbox、`obj_jigsawbullet` 的 hitbox 未从录制确认。
- `obj_regularbullet` 在不同 sprite 下的 hitbox（录制已给出 block 24×24、clubsball 3–5、rabbit 25×21、carrot 15×15、blockbullet_fall 25×19；其余待录）。
- “`obj_grazebox` 是否还在 `obj_dbulletcontroller` 之外被使用”（`sprite_evidence` 显示 `spr_grazemask` 也挂在 obj_dbulletcontroller 上）——不影响本实现（grazebox 是独立对象跟随红心）。

---

## 6. 复现

```powershell
# 环境自测（15 family、碰撞、出生公平、专家表）—— 449 checks
python dodge_model/test_env.py
# 擦弹专项（几何/首触/持续/reset/grazepoints=0/delay/受击帧/指标）—— 55 checks
python dodge_model/test_graze.py
python dodge_model/train_v2.py --steps 400000 --epochs 10 --dagger-episodes 91 --rl-seconds 600 --out-dir dodge_model/out
# 评估（含 graze；旧 policy / 新 policy / expert / random）
python dodge_model/eval.py --policy dodge_model/out/policy_graze.pt --seeds 6 --seed-start 100
python dodge_model/eval.py --policy dodge_model/out/policy.pt        --seeds 6 --seed-start 100
python dodge_model/eval.py --patterns spiral,scythe --policy dodge_model/out/policy_graze.pt --seeds 10 --seed-start 100
```

相关文件：`dodge_model/env.py`（graze）、`patterns.py`（5 新 family + grazepoints）、`test_graze.py`、`test_env.py`、`eval.py`（graze 指标）、`train_v2.py`、`out/policy_graze.pt`、`out/TRAIN_REPORT.md`、`out/eval_*.md`。
