# Development log — how this harness was built (2026-12-21 → 12-24)

- **Period**：2026-12-21 ～ 2026-12-24（v1 开发与服务器迁移；最后一批修改 2026-12-24 21:56）
- **Scope**：`game_harness/`、`dodge_model/`、`game_harness/tools/`、根目录脚本与文档
- **Not included**：游戏本体 `DELTARUNE/`、`exported_data/`、`*.win` 构建产物（单独列在 §2.5）、存档、运行记录 `runs/`
- **Based on**：工作区文件的修改时间/大小（`Get-ChildItem` 清点）、`game_harness/docs/ROADMAP.md`、`dodge_model/TRAIN_REPORT.md`、各测试脚本的实际输出、开发过程记录
- **Note**：项目在开源前没有 git 历史，本报告按“文件最后修改时间 + 开发记录”整理，而非 `git diff`；个别早期文件的具体改动点只能精确到“用途/职责”。

---

## 0. 摘要

| 类别 | 文件数 | 说明 |
|---|---|---|
| `game_harness/*.py` 核心 | 26 | **全部为本项目期间新建**（2026-12-21 ~ 12-24），其中 12-24 最后一天有 14 个文件被改动/重写 |
| `game_harness/tools/` | 31 个 .py/.csx | 测试、离线评估、谜题/森林辅助、运维小工具（绝大多数为本项目新建） |
| `dodge_model/` | 20 个 .py + 3 个 .md + 权重 | 躲避策略的仿真环境、训练/评估/推理代码与训练产物 |
| 桥接 GML | 20 个 `ch1_data_harness*.win` 版本 | `bridge_append.gml` 从 v4 迭代到 v20（+ 服务器版 `20_server`） |
| 根目录脚本 | 6 | `run_play.py`、`start_ui.bat`、`stop_ui.bat`、`kill_harness.bat`、`kill_ui.bat`（均为最后一天新增） |
| 文档 | 5+ | 根 `README.md`（服务器使用指南）、`open_source/` 公开版（英文/中文 README + docs） |

---

## 1. 最近一轮修改（2026-12-24 晚：服务器迁移 + 统一 Web UI）

这一轮把整套系统搬到 `the game host`（a remote Windows machine，`the host's Python`），并新增了单页 Web 控制台。

| 文件 | 类型 | 最后修改 | 改动内容 |
|---|---|---|---|
| `game_harness/control_ui.py` | **新增**（40.8 KB） | 12-24 21:32 | 统一 Web 控制台（stdlib `ThreadingHTTPServer`，默认 `0.0.0.0:8765`）：页面四标签（控制台 / 设置 / 实时输出 / 使用指南）；`GET /api/state`、`GET/POST /api/config`、`POST /api/test`、`POST /api/start`、`POST /api/stop`、`POST /api/game/start`、`POST /api/game/stop`、`GET /shot`、`GET /log`、`GET /memory`、`GET /readme`、`GET /events`（SSE）、`POST /push`。LLM 设置存 `runtime/ui_config.json`；用 PowerShell 查杀进程（`harness_pids()` 按 `--run-id <run> run-agent` 匹配）；拉起 harness 时注入 `PYTHONPATH` / `HARNESS_LIVE_URL` / `HARNESS_DODGE_DEVICE=cpu`；`run_play.py` 作为子进程入口。 |
| `game_harness/load_save.py` | **新增**（3.0 KB） | 12-24 21:29 | 读档脚本：启动器章节选择（光标默认在第 5 章 → `up×6` 夹到第 1 章 + Enter）→ 跳过 `room_legend`/`PLACE_LOGO` → `PLACE_MENU` 文件选择 `down+enter+enter` → `room_cc*`。按 bridge `room` 状态驱动、丢键会补按、从任意 cwd 可跑。替代旧的 `runs/_restart/load15.py`。 |
| `run_play.py` | **新增**（0.8 KB） | 12-24 21:19 | `python -m game_harness` 的等价启动器（服务器嵌入式 Python 的 `_pth` 会忽略 cwd/PYTHONPATH，`-m` 报 `No module named game_harness`）；`sys.path.insert(根目录)` 后直接调 `game_harness.cli.main()`。 |
| `game_harness/harness.py` | 修改 | 12-24 21:07 | ① `DEFAULT_EXE` / `DEFAULT_RUNS_DIR` 改为相对包目录（原来硬编码为作者机器上的绝对路径）；② `capture()` 增加滚动截图 `runtime/latest.png` + `latest.json`（Web UI 的 `/shot` 用）；③ 此前已改：`capture` 里 bridge hint 修正、对话文本进 `memory.md`/`dialogue.md`、`auto_advance_dialogue`、对话动作分支守卫（见 §3）。 |
| `game_harness/policy_dodge.py` | 修改 | 12-24 21:07 | 增加 `HARNESS_DODGE_DEVICE` 环境变量（服务器默认 `cpu`，V100 留给 LLM）；此前已改：只考虑伤害型子弹、King 战强制走规划器、`_SEEN_FIGHT_ROOMS`/`_SEEN_FIGHT_OBJECTS` 白名单。 |
| `dodge_model/gpu.py` | 修改 | 12-24 21:06 | 修复共享协议“读 `dsh-res.txt` 阻塞 agent 写结果”的竞态：`_read_text` 改 `CreateFileW` + `FILE_SHARE_READ|WRITE|DELETE` 共享读；`send()` 无结果时换新 id 重试（最多 3 次）；`read_log` 也走共享读。 |
| `game_harness/tools/gml_patch/bridge_append_server.gml` | **新增** | 12-24 21:07 | 服务器版 bridge：`runtime` 路径从 `<repo>` 换成 `the host tree`（6 处）。 |
| `game_harness/tools/gml_patch/inject_bridge_server.csx` | **新增** | 12-24 21:07 | 注入服务器版 `bridge_append_server.gml` 的 UndertaleModTool 脚本。 |
| `ch1_data_harness20_server.win` | 构建产物 | 12-24 21:08 | 服务器用的 `data.win`（由 harness20 源注入服务器路径 bridge）。 |
| `game_harness/tools/srv_key.py` | **新增**（1.6 KB） | 12-24 21:24 | 在当前机器上给 DELTARUNE 窗口发按键（SendInput 扫描码，`--focus` 激活窗口）——迁移时用来手动驱动启动器；也用于排障。 |
| `start_ui.bat` / `stop_ui.bat` | **新增** | 12-24 21:09 | 服务器启动/停止控制台（`start_ui.bat` 用 `python -u control_ui.py --host 0.0.0.0 --port 8765 >> runtime/control_ui.log`；`stop_ui.bat` 按命令行 kill）。 |
| `kill_harness.bat` | **新增** | 12-24 21:32 | 只杀 `run_play.py ... run-agent` 的 python（不动游戏），用于清残留/重复 harness。 |
| `kill_ui.bat` / `screenshot.ps1` / `startup_ui.bat`（服务器共享目录） | **新增** | 12-24 | 服务器运维脚本：杀 control_ui/live_viewer、截服务器桌面（检查启动器界面）、开机自启入口（放 Startup 目录）。 |
| `README.md`（根） | **重写** | 12-24 21:33 | 从通用 README 改写为**服务器版使用指南**：控制台地址、四个标签、LLM 设置表、手动命令（`run_play.py`）、读档流程、排障表、重建 bridge 步骤、开机自启、迁移验证记录 §9、已知限制。 |
| `the public copy/` | **新增**（公开副本） | 12-24 21:56 | 开源脱敏副本（97 文件 / 2.6 MB）：去掉游戏文件/`data.win`/存档/日志/密钥/IP/本机路径；新增 `README.md`（英）、`README.zh-CN.md`、`LICENSE`（MIT）、`.gitignore`、`requirements.txt`、`docs/ARCHITECTURE.md`、`docs/BRIDGE.md`、`examples/GOAL.example.zh.txt`、`game_harness/tools/gml_patch/build_bridge.py`；已推送到 GitHub。 |
| `game_harness/runs/_restart/build_oss.py`、`mig_*.py` | 运维脚本（不入库） | 12-24 | 生成脱敏副本 / 迁移探测与部署（一次性脚本）。 |

---

## 2. 全部修改清单（按文件）

### 2.1 `game_harness/` 核心模块（26 个 .py，全部本项目新建；时间为最后修改）

| 文件 | 最后修改 | 大小 | 职责 / 主要改动 |
|---|---|---|---|
| `__init__.py` / `__main__.py` | 12-21 01:14 | 0.1 KB | 包标记；`python -m game_harness` 入口 |
| `win_backend.py` | 12-22 01:17 | 20.2 KB | Win32 键盘（SendInput 扫描码）+ 窗口查找/激活 + GDI 截图 |
| `room_graph.py` | 12-22 02:34 | 2.6 KB | 房间/出口/代价记忆（`go_to` 路径与 LLM 房间摘要用） |
| `puzzles.py` | 12-22 03:20 | 30.6 KB | 灯格（glow_tiles）谜题识别与自动求解 |
| `battle_feedback.py` | 12-22 08:45 | 8.7 KB | 从 bridge 读回战斗结果（伤害/回血/TP/敌人状态）供记忆与测试 |
| `overworld_dodge.py` | 12-23 13:54 | 8.5 KB | 大世界弹幕躲避（桥接 overworld 数据；配合 harness7 无伤补丁） |
| `live_viewer.py` | 12-23 23:32 | 11.3 KB | 旧独立实时查看器（SSE `/push` `/events`），control_ui 出现后保留作参考 |
| `live_feed.py` | 12-23 23:32 | 2.1 KB | 把思考/回答事件推给查看器（`HARNESS_LIVE_URL`，默认 `:8765/push`，`off` 关闭） |
| `schema.py` | 12-24 01:09 | 4.3 KB | `Observation` / `ActionStep` 数据类 |
| `navigate.py` | 12-24 02:12 | 43.3 KB | `go_to`：bridge 网格/障碍路径走位（到达/对话/选择/战斗/场景变化/卡住/无路/超时） |
| `puzzle_suits.py` | 12-24 02:32 | 5.7 KB | 花色谜题（重置→♠→♦→♠→交换） |
| `help.py` | 12-24 02:32 | 4.4 KB | 求助机制（help_request/answer 文件通道） |
| `perception.py` | 12-24 11:46 | 7.9 KB | 画面 CV 兜底：暗场淡入淡出、提示、谜题格子等 |
| `battle_direct.py` | 12-24 16:51 | 28.8 KB | 战斗指令执行：校验 FIGHT/ACT/MAGIC/ITEM/MERCY/DEFEND → 写 `battle_cmd.txt`（走游戏自身 confirm 路径，不碰光标）；含 TP/目标/法术/道具校验与回退 |
| `dialogue.py` | 12-24 18:40 | 10.1 KB | **新增 `advance_dialogue_hold()`**：长按 C（button3 自动连发）推进对话，文本框关闭/选项出现/stop/abort/max_s 即停，finally 释放；保留旧 `advance_dialogue()`（Enter 连点）作回退 |
| `battle.py` | 12-24 20:08 | 103.3 KB | 战斗反射守护线程 + 躲避规划器（见 §2.1.1 专项） |
| `bridge.py` | 12-24 20:21 | 33.9 KB | 解析 bridge 运行时文件（见 §2.1.2 专项） |
| `adapters.py` | 12-24 20:31 | 36.2 KB | OpenAI 兼容 / DSH 适配器；**新增 `LLMCancelled` + `cancel_event`**：流式逐块检查取消、关连接抛异常；提示词更新（自动过剧情、`extra.room.state`、存档点警告“不要 go_to obj_savepoint”、对话长按 C、`menu_open` → tap x）；`HARNESS_LLM_STREAM` 默认 1 |
| `cli.py` | 12-24 20:31 | 37.6 KB | 主循环：`_story_kind` / `story_pass`（自动对话、等过场、停止于选项/自由/菜单/战斗）/ `decide_interruptible`（线程 + 0.2s 轮询；剧情开始 → `cancel_event` → 丢弃本次决策）/ `_interrupted` 处理 / 战斗胜利摘要自动 Enter / `PLACE_FAILURE` 补救；`LLMCancelled`、`threading` 引入 |
| `policy_dodge.py` | 12-24 21:07 | 9.3 KB | 桥接 state → 策略 obs → 动作；伤害型子弹过滤、King 走规划器、森林白名单、`HARNESS_DODGE_DEVICE` |
| `harness.py` | 12-24 21:07 | 60.9 KB | 观察/记忆/动作/对话/状态（见 §2.1.3） |
| `load_save.py` | 12-24 21:29 | 3.0 KB | 读档（见 §1） |
| `control_ui.py` | 12-24 21:32 | 40.8 KB | 统一 Web 控制台（见 §1） |

#### 2.1.1 `battle.py` 专项改动

- **躲避规划器 `compute_dodge_keys_bridge()`**（v1 保留为 `compute_dodge_keys_bridge_v1`）：
  - 14 帧前瞻（`LOOKAHEAD_FRAMES=14`）rollout，候选方向 4 轴 + 对角（游戏内对角 4 px/轴）；
  - 伤害型过滤：`dmg` 标志 + 对象名白名单（`obj_regularbullet`/`_permanent`/`obj_skychain`/`obj_fadechain`/`obj_growtangle_bouncer` 伤害；`obj_chainpiece`/`obj_wavechain`/`obj_finalchain`/`obj_chainking` 无害）；
  - 边框/边框移动体（bouncer / finalchain）建模为 4 条 strip：`BORDER_OBJECTS`、`BORDER_THICKNESS=20`、`FRAME_THICKNESS=12`；
  - 与游戏一致的夹边余量（solid bbox 左/上=6、右/下=5；chain 左/上=7、右/下=5；含灵魂半尺寸）；
  - **移动盒夹边**：用盒速度 `box_v`（bouncer 子弹的 hspeed/vspeed 或 `mdx/mdy`，否则守护线程由连续 `box=` 估出）做移动盒夹边 + 向移动后盒心拉；
  - 受击逃逸评分（更晚受击 + 末帧有符号间距）、迟滞 +0.35 防抖。
- **守护线程 `BattleReflexDaemon`**：
  - 新增 **bridge 驱动的躲避分支**（不再等 CV 识别出躲避框；`read_bullets()` 新鲜且存在 soul 就进躲避模式）；
  - `last_bdodge_t` 在 `bullets.txt` 瞬时读空（写撕读）时保持按键 <0.25s；
  - `_prev_box`/`_prev_box_t` 估计 `box_v`；
  - `HARNESS_DODGE_DEBUG=1` → `runtime/dodge_debug.jsonl`（t、soul、keys、完整伤害型子弹列表、walls、box、box_v）；
  - 攻击条分支：`HARNESS_ATTACK_DEBUG=1` → `runtime/attack_debug.jsonl`；`attack.txt` 状态驱动按 Enter（`-5 < close < 15` 窗口）；
  - 旧 CV 路径保留为回退。

#### 2.1.2 `bridge.py` 专项改动

- `read_state()`：解析 `interact=<interact>,<menuno>,<obj_writer 实例数>`（v20）、`txt`、`room/plot/player/...`；
- `read_bullets()`：读撕破重试（5 次 × 3ms）；解析 `soul=`、`wall=`、`box=`、`bl=`（12 字段含 `mdx,mdy,dmg`）→ `{soul, walls, box, bullets:[{name,x,y,w,h,hs,vs,mdx,mdy,dmg,...}]}`；
- `refine_hint(cv_hint, state, in_battle, battle_phase)`：战斗中 → 仅 `battle_dialogue` 用 dialogue_box 否则 CV；`interact==5` → menu_open；`interact==1` 或 `txt>0` → dialogue_box（除非 choice_prompt）；`3/6` → cutscene；`0/2` 且 `txt==0` → CV 判定；
- `room_summary()`：加入 `state: {interact,label,menu_open,textbox,note}`，`label=dialogue` 当 `txt>0`（即使 `interact==2`，解决战后对话）；
- 新增 `ATTACK_PATH`/`OVERWORLD_PATH` 常量；`BULLETS_PATH` 保留。

#### 2.1.3 `harness.py` 专项改动

- `capture()`：bridge hint 修正；归一化 `dlg` 写入 `runs/<run>/dialogue.md` + memory `[harness] 对话/文本: ...`；`obs.extra={battle,puzzle,room,dialogue,dialogue_new}`；最后阶段新增滚动截图 `runtime/latest.png` + `latest.json`；
- `auto_advance_dialogue(max_s=10)`；`_run_action` 对话分支：`_battle_block` 守卫、`interact==5` → tap x 关菜单、`_textbox_live`（`interact==1` 或 `txt>0`，否则 dlg 变化 / 0.35s 宽限）、拒绝（`stopped:no_box`）；
- 记忆截断、读最近 20 行（`read_memory`）；
- `DEFAULT_EXE`/`DEFAULT_RUNS_DIR` 相对化（见 §1）。

### 2.2 `game_harness/tools/`（测试、评估、辅助；全部本项目新建或重写）

| 文件 | 最后修改 | 说明 |
|---|---|---|
| `test_bullet_bridge.py` | 12-24 19:05 | 子弹桥解析 + King 规则（`dmg`/无害链/边框）；**46 checks 全过** |
| `test_dialogue.py` | 12-24 20:21 | 对话自动推进/停止条件；**23 checks 过**（真实帧缺失自动 skip） |
| `test_battle_direct.py` | 12-24 16:50 | 战斗指令校验/直接命令；**59 checks 全过** |
| `test_policy_dodge.py` | 12-24 16:19 | 躲避策略/规划器；**29 checks 全过** |
| `test_room_summary.py` | 12-23 20:52 | 房间摘要；**29 checks 全过** |
| `test_battle_feedback.py` | 12-22 08:45 | 战斗反馈解析；**27 checks**（历史） |
| `test_suits_puzzle.py` | 12-23 22:54 | 花色谜题；**7 checks** |
| `test_battle_reflex.py` | 12-23 18:16 | 战斗反射综合（含录制帧回放；缺帧 skip） |
| `eval_king_dodge.py` | 12-24 19:04 | 国王战躲避旧 A/B 评估（读 `dodge_model/data/battles_*.jsonl`） |
| `eval_king_dodge_strict.py` | 12-24 20:09 | **游戏口径评估**：对角 4/轴、真实录制 `box`、夹边余量、尖刺 16/帧、7 帧前瞻、`mdx/mdy`、i-frames 30、`infer_boxes`、`box_v` 由 box 差；seg 66–92 全 0 命中 |
| `compare_dodge_debug.py` | 12-24 19:44 | 用 `dodge_debug.jsonl` 对比守护线程按键与离线规划器 |
| `render_king_patterns.py` | 12-24 17:15 | 国王弹幕图谱渲染（ffmpeg 调色/拼图） |
| `record_bullets.py`（在 dodge_model/） | 12-24 19:44 | 实时录制 `battles_<date>.jsonl`（box/mdx/mdy/dmg、撕读 4ms 重试） |
| `forest_*.py`（5 个） | 12-23 | 森林区脚本：花色谜题、回血往返、迷宫、三叶草 |
| `save_at_savepoint.py` / `goto_sim.py` / `test_goto_sim.py` / `test_overworld_dodge.py` / `test_death_rescue.py` / `test_llm_adapters.py` | 12-22 ~ 12-23 | 存档点/走位仿真/大世界躲避/死亡补救/模型适配测试 |
| `watch_battle.py` / `summarize_run.py` / `checkers_dodge*.py`（3 个） | 12-21 ~ 12-22 | 观战/运行摘要/棋盘谜题尝试脚本 |
| `srv_key.py` | 12-24 21:24 | 本机给游戏窗口发按键（见 §1） |
| `dump_*.csx`（4 个） | 12-21 ~ 12-24 | UndertaleModTool 检查脚本（对象父子/精灵/房间） |

### 2.3 `dodge_model/`（躲避策略：仿真 + 训练 + 推理；12-22 ~ 12-24）

| 文件 | 最后修改 | 说明 |
|---|---|---|
| `env.py` / `test_env.py` | 12-23 21:42/21:46 | 仿真环境（reset/step、pattern spawners、碰撞、栅格化）及其测试 |
| `patterns.py` | 12-23 21:46 | 攻击 pattern 生成器（参数化子弹尺寸/速度/节奏） |
| `model.py` | 12-22 10:13 | 策略网络（`dodge_policy_v1`，115,882 参数，输入 `(6,43,43)`，9 动作） |
| `expert.py` | 12-22 10:04 | 参考策略 = `game_harness.battle.compute_dodge_keys_bridge`（给 BC 打标签） |
| `train.py` | 12-22 10:31 | BC（+可选 PPO）→ `out/policy.pt` + `norm.json` |
| `train_v2.py` | 12-23 21:48 | **graze 版训练**：BC + DAgger + PPO(KL) + graze 奖励 → `out/policy_graze.pt` + `graze_norm.json` + npz |
| `rl_more.py` / `pick_final.py` | 12-23 22:06 | 追加 RL 微调 / 从候选里挑最终模型 |
| `test_graze.py` | 12-23 21:46 | 擦弹/graze 相关测试（`BULLET_TYPES.md` 为弹幕核查+擦弹 GML 出处） |
| `eval.py` / `eval_compare.py` | 12-23 | 仿真评估与对比（报告 `out/eval_*.md`、`final_selection.md`） |
| `infer_local.py` | 12-23 21:54 | `PolicyRunner(path, device)`：torch 推理 + numpy 权重复退 |
| `kround.py` / `render_kround.py` | 12-22 10:51 | 国王战轮次分析/渲染（数据视图） |
| `record_bullets.py` | 12-24 19:44 | 实时录制（见 §2.2） |
| `gpu.py` | 12-24 21:06 | 远程 GPU/共享协议辅助（**已修共享读竞态 + 重试**，见 §1） |
| `out/policy*.pt` / `*.npz` | 12-22 ~ 12-23 | 各检查点；最终选用 `policy_graze.pt`（0.47 MB） |
| `DESIGN.md` / `TRAIN_REPORT.md` / `BULLET_TYPES.md` | 12-23 | 设计、训练报告（结论/数字）、弹幕类型核查 |
| `out/eval_report.md` / `final_selection.md` 等 | 12-22 ~ 12-23 | 评估报告 |

### 2.4 其它（根目录 / 服务器 / 运维，不入公开版的部分）

| 文件 | 说明 |
|---|---|
| `start_ui.bat`、`stop_ui.bat`、`kill_harness.bat`、`kill_ui.bat`、`screenshot.ps1`、`startup_ui.bat` | 服务器控制台/进程/截图/自启脚本（见 §1） |
| `runs/_restart/load15.py` | 旧的读档脚本（被 `load_save.py` 取代） |
| `runs/_restart/*.py`（analyze_king、drive16、nudge16、probe_*、cancel_menu、mig_*、build_oss 等） | 一次性调试/迁移/构建脚本，未入正式清单 |
| `the public copy/` | 公开仓库副本（MIT；脱敏；97 文件）——由 `build_oss.py` 生成 |

### 2.5 桥接构建产物时间线（`game_harness/tools/gml_patch/`）

| 版本 | 时间 | 备注 |
|---|---|---|
| harness 1–3 | 12-22 02:19 ~ 08:26 | 初版 bridge（room_state/obj/interact 等） |
| harness 4–5 | 12-22 09:04 ~ 09:53 | 子弹桥 v4（`runtime/bullets.txt` 每帧写）、overworld |
| harness 6–7 | 12-23 13:05 ~ 13:56 | bullet 去重/无伤补丁（`inject_ow_nodmg.csx`，大世界弹幕 0 伤害） |
| harness 8–10 | 12-23 20:51 ~ 12-24 09:16 | 战斗反馈/攻击条/谜题/房间图相关增量 |
| harness 11–14 | 12-24 09:22 ~ 12:14 | 战斗直写命令 v11/v12（FIGHT/ACT/MAGIC/ITEM/DEFEND）、`attack.txt` v15 |
| harness 15–18 | 12-24 15:30 ~ 16:18 | 攻击条 v15 完善、`obj_nonsolid_growtangle` 盒、`mdx/mdy`（v16）、`dmg`（v18） |
| harness 19 | 12-24 17:41 | 对象层级/精灵核查（`dump_parents.csx`/`dump_sprites.csx`）后的版本 |
| **harness 20** | 12-24 19:33 | `bridge_append.gml` 最终版（v20）：`interact=<interact>,<menuno>,<obj_writer>`、12 字段子弹（含 `mdx,mdy,dmg`）、`box=`（v17）等 |
| **harness 20_server** | 12-24 21:08 | runtime 路径改为服务器树（`bridge_append_server.gml` + `inject_bridge_server.csx`） |

对应 `inject_bridge.csx` 更新于 12-22 02:19；`inject_ow_nodmg.csx` 12-23 13:56；检查脚本 `dump_parents/dump_sprites/dump_objspr/dump_room_layout.csx` 12-21 ~ 12-24。

### 2.6 文档

| 文件 | 说明 |
|---|---|
| `README.md`（根） | 服务器版使用指南（12-24 21:33 重写；含 §9 迁移验证记录） |
| `game_harness/docs/ROADMAP.md` | 早期路线/已落地清单（12-22 前内容，未随后期更新） |
| `game_harness/docs/WORKFLOW.md` | 早期工作流/运维手册（含旧的内网/密钥引用，未随后期更新） |
| `the public copy/README.md`、`README.zh-CN.md`、`LICENSE`、`.gitignore`、`requirements.txt`、`docs/ARCHITECTURE.md`、`docs/BRIDGE.md`、`examples/GOAL.example.zh.txt` | 开源公开版文档（新写） |
| `dodge_model/DESIGN.md`、`TRAIN_REPORT.md`、`BULLET_TYPES.md`、`out/*.md` | 躲避策略设计与训练/评估报告 |

---

## 3. 缺陷/行为修复对照表

| # | 问题（现象） | 修复 | 涉及文件 |
|---|---|---|---|
| 1 | 边框子弹（bouncer）CV 识别不到躲避框 → 守护线程不进躲避、计数冻结 | 新增 **bridge 驱动的躲避分支**（有 soul 即进躲避，不依赖 CV） | `battle.py` |
| 2 | 守护线程读 `bullets.txt` 撞上写一半 → 误判无子弹而松键、挨打 | 读重试 5×3ms + `last_bdodge_t` 0.25s 保持按键 | `bridge.py`、`battle.py` |
| 3 | 规划器按初始 box 夹边，但 strip 在移动/盒在移动 → 贴角挨打（seg 87/92 边框 5 次） | **移动盒夹边** + `box_v` 估计 + 向盒心拉 + 受击逃逸评分 | `battle.py`、`eval_king_dodge_strict.py`、`compare_dodge_debug.py` |
| 4 | 大招 `wavechain` 盒被假设为 118×210（实际 106×66 移动）→ 躲避判错 | 改用录制里的真实 `box`；录制器补记 `box` | `tools/eval_king_dodge_strict.py`、`dodge_model/record_bullets.py` |
| 5 | 战后 `global.interact` 仍是 2 但文本框还开着 → 对话被误判为 active、`dialogue` 返回 `no_box` | `refine_hint`：`txt>0` → dialogue_box；`room_summary` 的 `state.label=dialogue`；允许对话动作 | `bridge.py`、`harness.py` |
| 6 | 序章屋顶黑/白场景误报 dialogue_box，长按 C 打开了暂停菜单（道具页） | bridge 状态优先（`interact=0,txt=0` → active）+ 对话动作门禁；`interact==5` 时 tap x 关菜单 | `bridge.py`、`harness.py`、`dialogue.py`、`adapters.py` |
| 7 | 模型反复 `go_to obj_savepoint` 卡住 | 提示词警告“不要用 go_to 去 obj_savepoint” | `adapters.py` |
| 8 | 模型思考期间剧情开始，回来的过期决策照着旧画面乱按 | `decide_interruptible`：剧情/对话开始即 `cancel_event`、丢弃决策、不写入上下文与 steps | `cli.py`、`adapters.py` |
| 9 | 对话推进不稳定（Enter 连点漏按/误开菜单） | `advance_dialogue_hold`（长按 C、严格停止条件、finally 释放） | `dialogue.py`、`harness.py`、`adapters.py` |
| 10 | 战斗菜单光标选择会被模型误点/错位 | 战斗指令**直接写 `battle_cmd.txt`**（走游戏自身 confirm 路径，不碰光标），ACT/ITEM/DEFEND/MAGIC 全覆盖 | `battle_direct.py`、`bridge_append.gml`（v11/v12）、`cli.py` |
| 11 | King 战部分弹幕/链子弹静止但实际在动（`hspeed=0`，x/y 每帧被改） | 子弹桥 v16 增补 `mdx,mdy`（上帧真实位移），规划器/评估用其外推 | `bridge_append.gml`、`bridge.py`、`battle.py` |
| 12 | 躲避策略在不该用的战斗/不认识的弹幕上乱用 | 策略仅在森林白名单房间+对象子集启用；King 强制规划器；`HARNESS_DODGE_POLICY=off` 可关 | `policy_dodge.py` |
| 13 | 共享协议读 `dsh-res.txt` 会让 agent 的 `Set-Content` 失败（“正由另一进程使用”）→ 请求被静默丢弃 | 客户端改共享读（`FILE_SHARE_READ|WRITE|DELETE`）+ 无结果换新 id 重试 | `dodge_model/gpu.py` |
| 14 | 服务器嵌入式 Python 忽略 cwd/PYTHONPATH → `python -m game_harness` 报 `No module named game_harness` | 新增 `run_play.py`（显式 `sys.path.insert` 后调 `cli.main`）；control_ui 拉起 harness 时也注入 `PYTHONPATH` + `HARNESS_LIVE_URL` | `run_play.py`、`control_ui.py`、`harness.py`（相对路径） |
| 15 | 服务器启动器章节选择光标默认在第 5 章（不是 1 章），`up×4` 只到第 2 章 → 读成第 2 章存档 | 重写 `load_save.py`：`up×6` 夹到第 1 章 → Enter → 跳过 `room_legend/PLACE_LOGO` → `PLACE_MENU` 下 Enter → 读档；状态驱动 | `load_save.py` |
| 16 | control_ui 的 `harness_pids()` 匹配顺序写反（`run-agent` 在 `--run-id` 之前）→ 误判 harness 未运行、重复拉起两个 harness | 改为 `--run-id <run> ... run-agent` 匹配；`kill_harness.bat` 清理残留 | `control_ui.py` |
| 17 | 通过 PowerShell 往返编辑 `ui_config.json` 时中文 `goal` 变 `???` | 直接以 UTF-8 重写配置（Web 页面本身走 UTF-8 JSON，无此问题） | `control_ui.py` / 运维脚本 |
| 18 | 游戏本体 `data.win` 的 runtime 路径写死在源码里，换机器后 bridge 不写文件 | 服务器版 bridge（`__HARNESS_ROOT__`/服务器路径）+ `build_bridge.py` 自动替换 | `gml_patch/*_server.*`、`open_source .../build_bridge.py` |

---

## 4. 测试与验证证据

| 测试 | 结果 |
|---|---|
| `test_bullet_bridge.py` | 46 checks 全过 |
| `test_room_summary.py` | 29 checks 全过 |
| `test_battle_direct.py` | 59 checks 全过（0 failures） |
| `test_dialogue.py` | 23 checks 全过（真实帧缺失 skip） |
| `test_policy_dodge.py` | 29 checks 全过 |
| `test_battle_feedback.py` / `test_suits_puzzle.py` | 27 / 7 checks（历史通过） |
| 国王战离线评估（`eval_king_dodge_strict.py`） | 录制段 seg 66–92 全 0 命中（新规划器） |
| 公开副本 | `compileall` 通过；5 个离线测试在脱敏副本内重复跑通 |
| 服务器端到端 | 控制台 `http://the host:8765/`、`/api/state`、`/shot`、`/events`、`/api/config`、`/api/test` 正常；启动器→读档到 `room_cc_throneroom` plot 175；harness 接管并走到 `room_cc_preroof`→`room_cc_kingbattle`（step 5581+，live 事件持续推送） |

---

## 5. 未改动 / 保留项

- `battle.py` 的旧版 `compute_dodge_keys_bridge_v1` 保留；CV 识别/回退路径保留。
- `live_viewer.py` 保留（不删，control_ui 取代其运行角色）。
- `game_harness/docs/ROADMAP.md`、`WORKFLOW.md` 未随后期更新（内容停 12-22；含旧内网/密钥引用，**未进公开版**）。
- 游戏本体与 `*.win` 构建产物不属于源码；`chapter1_windows/data.win.pre_*_bak` 是各阶段原版备份。
- `dodge_model/data/`（62 MB 录制数据）与 `dodge_model/out` 里未入选的检查点仅在本地，未进公开版（公开版只带 `policy.pt`/`policy_graze.pt` 及其 npz、norm、几份报告）。

---

## 6. 说明与局限

1. 本报告是**开发记录型**（非 git 逐行 diff）；时间取自文件系统 mtime，可能比实际改动时刻略晚（如保存/复制/构建）。
2. 2026-12-24 晚的服务器相关改动（`the game host`、`the host tree`、`the host's Python` 等）是实际部署细节；**公开仓库副本已脱敏**（路径/IP/密钥已移除，`the public copy/docs/DEVLOG.md` 为其精简版）。
3. `game_harness/runs/_restart/*.py` 属于一次性调试/迁移脚本（`analyze_king*`、`drive16`、`nudge16`、`probe_*`、`cancel_menu`、`mig_*`、`build_oss` 等），未纳入正式源码清单。
4. 本报告不包含任何游戏版权内容（无 GML 源码、无游戏文本/素材）。


---

*This is a development log kept by the author while building v1; it is a record of what changed, not a line-by-line diff (the project had no git history during development).*
