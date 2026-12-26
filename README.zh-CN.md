# DELTARUNE Harness — 让纯文本大模型自己通关 DELTARUNE

一个自动游玩 **DELTARUNE 第一章**（PC，中文 UI）的 agent 框架：纯文本 LLM 读取结构化的游戏
观察，输出 JSON 动作计划，harness 用真实键盘输入执行；同时一个**本地快速反射层**在 LLM 回合
之外处理所有需要逐帧反应的事（攻击条按 Enter、弹幕躲避）。

项目还附带一个**单页 Web 控制台**：设置大模型接入、启动/停止 harness 与游戏、实时查看模型的
思考/回答流、最新游戏截图和日志、以及这份 README。

> 本项目成型时的那次实跑：用一个本地 30B 级纯文本模型（无视觉、开始后无人工干预）从开头
> 一路玩到第一章结局（击败国王、进入尾声）。这只是一次通关的 demo，不是 benchmark。

**English version: [README.md](README.md).**

---

## 亮点

- **LLM 决策，反射层负责活下来。** 逐帧的事由 harness 里的守护线程完成：攻击条按游戏自己的
  条状态卡时机；躲避规划器对真实判定盒建模（灵魂、伤害型子弹、边框/边框移动、移动盒、夹边
  余量、无敌帧），14 帧前瞻。LLM 只在战斗回合之间决定指令（FIGHT / ACT / MAGIC / ITEM /
  MERCY / DEFEND），以及探索、对话与过场。
- **用 GML bridge 代替 OCR。** 往游戏的 `obj_time` Step 末尾追加一小段我们自己的 GML：
  每帧/每 8 帧导出房间、plot、interact 标志、队伍 HP/TP、战斗菜单状态、所有子弹的
  位置/速度/判定盒、攻击条状态、对话文本、可交互物体位置、存档点标记。harness 直接读文件。
- **剧情感知循环。** 自动推进对话（长按确认键）、等待过场、过场开始时**打断并丢弃**正在进行
  的 LLM 调用、跳过战斗文本、按实时菜单选战斗目标、避免和剧情打架。
- **可选的学出来的躲避策略。** `dodge_model/` 里有一个小 CNN 策略（115,882 参数，6×43×43
  栅格输入，9 个动作），用 BC + DAgger + PPO + 擦弹奖励，在镜像 bridge 子弹数据的仿真器里
  训练；森林小怪用它，国王战用规划器。CPU 推理足够快（原配置里 V100 留给 LLM）。
- **单页 Web 控制台**（`game_harness/control_ui.py`）：模型端点/密钥/模型/运行参数（存
  `game_harness/runtime/ui_config.json`）、**开始/停止** harness 与游戏（含自动读档）、
  **实时**思考/回答流（SSE）、最新游戏截图、日志/memory 尾部、README。
- **离线测试**：bridge 解析、躲避规划器对录像状态、对话、谜题、适配器等。

---

## 目录结构

```
run_play.py                     等价于 `python -m game_harness` 的启动器（给忽略 cwd/PYTHONPATH 的 Python 用）
game_harness/
  cli.py                        命令行：launch / status / step / seq / sweep / hold / run-agent / ...
  harness.py                    GameHarness：截图/观察、记忆、动作执行、对话、状态
  battle.py                     战斗反射守护线程 + 弹幕躲避规划器（+ 攻击条时机）
  battle_direct.py              在战斗菜单里执行指令（FIGHT/ACT/MAGIC/ITEM/MERCY）
  battle_feedback.py            从 bridge 读回战斗结果
  bridge.py                     解析 bridge 输出的 runtime/*.txt
  adapters.py                   模型适配：OpenAI 兼容 HTTP + DeepSeek Harness（dsh）
  dialogue.py                   对话自动推进（长按确认键）
  navigate.py                   go_to：按 bridge 路径走位
  perception.py                 画面分析（CV 兜底：黑屏淡入淡出、提示、谜题格子）
  policy_dodge.py               bridge 状态 -> 策略 obs -> 动作（带规划器回退）
  overworld_dodge.py            大世界弹幕躲避
  puzzles.py / puzzle_suits.py  灯格谜题 / 花色谜题辅助
  room_graph.py                 记住房间/出口/代价
  control_ui.py                 ★ 统一 Web 控制台（端口 8765）
  load_save.py                  启动器章节选择 -> 游玩 -> 文件选择 -> 读档
  live_feed.py                  把思考/回答推给 UI（SSE）
  live_viewer.py                旧的独立实时查看器（留作参考）
  win_backend.py                Win32 键盘输入（SendInput 扫描码）+ 窗口截图（GDI）
  schema.py                     Observation / ActionStep 数据类
  tools/                        测试（test_*.py）、评估脚本、bridge 构建辅助
    gml_patch/bridge_append.gml bridge 的 GML（追加到 obj_time 的 Step）
    gml_patch/inject_bridge.csx 把 bridge 注入 data.win 的 UndertaleModTool 脚本
    gml_patch/build_bridge.py   辅助脚本：替换 runtime 根路径并构建打过补丁的 data.win
    send_keys.py                从命令行给游戏窗口发按键
dodge_model/                    躲避策略训练/评估/推理代码 + 权重（out/）
  out/policy_graze.pt           115,882 参数策略（torch）
  out/policy_npz.npz 等        numpy 回退 / 旧检查点
docs/ARCHITECTURE.md            各模块如何协作
docs/DEVLOG.md                  开发日志：新增/修改了哪些文件、修了哪些 bug（2026-12-21 → 12-24）
docs/BRIDGE.md                  构建 bridge data.win + runtime 文件格式
examples/GOAL.example.zh.txt    实跑时用的 --goal 提示词
```

游戏文件请自备：把你的 DELTARUNE 安装目录拷到仓库根目录的 `DELTARUNE/`（默认可执行文件路径
是 `<repo>\DELTARUNE\DELTARUNE.exe`），或给 `launch` 传 `--exe`。
**本仓库不包含任何游戏文件、`data.win`、存档、提取素材或录制的对话。**

---

## 环境要求

- **Windows 10/11**（x64）。键盘输入用 Win32 `SendInput`，截图用 GDI；没有 Linux/macOS 版。
- **Python 3.10+**（在 3.11 / 3.12 上测过）：`pip install -r requirements.txt`
  （`numpy`、`pillow`、`requests`；`torch` 可选，只给学习型策略用，没有 torch 会走 numpy 权重）。
- **DELTARUNE**（PC）。读档脚本按 1.41 版启动器的流程写（章节选择 → “游玩” → 游戏内文件选择）；
  你的版本不同就改 `load_save.py`。
- **UndertaleModTool** 命令行版，*只* 在构建 bridge `data.win` 时需要（不随仓库分发）。
- 一个模型端点：任何 OpenAI 兼容 HTTP 服务（llama.cpp、vLLM、Ollama、托管端点）或
  DeepSeek Harness（dsh）子会话桥。
- 可选：CUDA GPU 给 torch 推理用；这个小策略 CPU 也够。

---

## 快速开始

```powershell
git clone https://github.com/<you>/deltarune-harness.git
cd deltarune-harness
python -m venv .venv; .\.venv\Scripts\activate
pip install -r requirements.txt

# 1) 放游戏（或改 game_harness/harness.py 里的 DEFAULT_EXE）：
#    .\DELTARUNE\DELTARUNE.exe 和 .\DELTARUNE\chapter1_windows\data.win
#    （把整个 DELTARUNE 安装目录拷到 .\DELTARUNE\）

# 2) 构建 bridge 版 data.win（细节见 docs/BRIDGE.md）：
#    - 用 UndertaleModTool 的 ExportAllCode.csx 导出第一章代码
#    - 然后：
python game_harness/tools/gml_patch/build_bridge.py `
    --umt "C:\path\to\UndertaleModCli.exe" `
    --source "C:\path\to\a\clean\chapter1\data.win"
#    -> 生成 game_harness/tools/gml_patch/ch1_data_harness_build.win
#    - 备份原文件，把构建结果拷到 DELTARUNE\chapter1_windows\data.win

# 3) 启动 Web 控制台，打开 http://127.0.0.1:8765/
python game_harness/control_ui.py --port 8765
```

在页面里：**设置** → 适配器 `openai`、Base URL（如 `http://127.0.0.1:8080/v1`）、API key、
模型 → **保存设置** → **测试模型连接** → **▶ 开始（启动游戏+读档 + harness）** → 看
**实时输出**；**■ 停止 harness** 不动游戏。

### 手动命令行（不用 UI）

```powershell
# 游戏没开就启动
python run_play.py --run-id run_play launch --wait 30 --exe "C:\path\to\DELTARUNE\DELTARUNE.exe"
# 读档（Deltarune 1.41 启动器流程）
python game_harness/load_save.py run_play

# 跑 agent（OpenAI 兼容端点）
$env:HARNESS_LIVE_URL = "http://127.0.0.1:8765/push"   # 可选：把思考/回答推到 UI
$env:HARNESS_DODGE_DEVICE = "cpu"
python run_play.py --run-id run_play run-agent `
    --adapter openai --base-url http://127.0.0.1:8080/v1 --api-key <key> --model <model> `
    --no-vision --steps 300 --llm-timeout 240 --save-frames review --save-every 30 `
    --goal "Play DELTARUNE Chapter 1 from a new save."
```

`--adapter dsh` 改用 DeepSeek Harness 子会话桥（见 `game_harness/adapters.py`）。
`examples/GOAL.example.zh.txt` 是中文实跑时用的提示词。

---

## 工作原理（简版）

1. **bridge → 状态。** 打过补丁的 `obj_time` Step 每帧/每 8 帧把 `room_state.txt`、`bullets.txt`、
   `attack.txt`、`overworld.txt` 写到 `game_harness/runtime/`：房间名、plot、`global.interact`、
   玩家/队伍、战斗阶段、菜单状态、所有伤害型子弹的判定盒与速度、攻击条状态、对话文本、
   可交互物体。
2. **harness 循环。** 读状态 → 修正 hint（对话 / 战斗 / 菜单 / 过场 / 自由）→ 自动推进剧情文本
   或等过场 → 如果 LLM 正在思考而剧情/对话开始，就取消调用并丢弃结果（不进上下文）→ 否则请
   模型给 JSON 计划，校验并执行（hold/tap 按键、`go_to`、战斗指令、对话动作、谜题宏…）→
   结果写进 `memory.md`。
3. **战斗反射。** bridge 报告进入战斗后，后台守护线程接管逐帧控制：攻击条时机 + 躲避；LLM
   只在敌方回合之间决定战斗菜单。
4. **记忆。** `runs/<run_id>/memory.md` 是模型的笔记本（每次提示带最近 20 行；完整对话在
   `dialogue.md`），`steps.jsonl` 记录每一步的观察/决策。

详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 和 [docs/BRIDGE.md](docs/BRIDGE.md)。

---

## 测试

测试是纯 Python 脚本（不用 pytest），基本离线：

```powershell
python game_harness/tools/test_bullet_bridge.py
python game_harness/tools/test_battle_direct.py
python game_harness/tools/test_dialogue.py
python game_harness/tools/test_policy_dodge.py
python game_harness/tools/test_room_summary.py
python game_harness/tools/test_battle_feedback.py
python game_harness/tools/test_suits_puzzle.py
python game_harness/tools/test_overworld_dodge.py
python game_harness/tools/test_death_rescue.py
# 以及：eval_king_dodge_strict.py（国王战躲避离线评估）、
# compare_dodge_debug.py（用录制的 debug 日志对比守护线程按键与离线规划器）
```

有些检查需要录制的游戏画面（截图）或 `runs/<run>/` 目录；找不到时打印 `[SKIP]` 并继续。

---

## 配置 / 环境变量

| 变量 | 含义 |
|---|---|
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | `--base-url` / `--api-key` 的默认值 |
| `HARNESS_LIVE_URL` | 思考/回答事件推送地址（默认 `http://127.0.0.1:8765/push`；`off` 关闭） |
| `HARNESS_LLM_STREAM` / `HARNESS_LLM_STREAM_STRICT` | 流式输出 chat completion（`0` 关闭；strict 模式流式出错就报错） |
| `HARNESS_DODGE_POLICY` | `0`/`off` → 强制用 max-min 规划器；默认 auto（已知森林战斗用策略，国王用规划器） |
| `HARNESS_DODGE_DEVICE` | 策略用 `auto`（默认）或 `cpu` |
| `HARNESS_DODGE_ORDER` | `auto` / `policy` / `planner` |
| `HARNESS_DODGE_DEBUG`, `HARNESS_ATTACK_DEBUG` | 写 `runtime/dodge_debug.jsonl` / `attack_debug.jsonl` |
| `HARNESS_OW_DODGE` | 大世界弹幕躲避开关 |
| `HARNESS_ROOT` | `game_harness/tools/gml_patch/*.csx` 脚本使用的根目录（默认当前目录） |

---

## 法律 / 合理使用声明

- 这是非官方、非商业的爱好者研究项目。**DELTARUNE** 及相关素材版权归 Toby Fox 所有，与 Toby Fox
  及 DELTARUNE 团队无关，也未获其认可。
- **本仓库不分发任何游戏内容**：没有 `data.win`、没有游戏二进制/素材、没有存档、没有提取的代码/
  对话、没有游戏截图、没有实跑日志。`dodge_model/out/*.pt` 是本项目用自建仿真器训练的模型权重。
- 构建 bridge 会修改**你自己本地**的 `chapter1_windows\data.win`，只是为了让 harness 在单人离线
  游玩时读取游戏状态。不要把改过的文件或提取的游戏数据再分发。请自行确认所在地区的条款与用途，
  风险自负。
- Web 控制台**没有鉴权**，只适用于本机或可信内网。

## 致谢

- Toby Fox — DELTARUNE。
- krzys-h 及贡献者 — UndertaleModTool（GML 导出/重编译与 `data.win` 处理）。
- DeepSeek Harness 团队 — DSH，作为两种 LLM 适配器之一。
- 开发中使用的本地模型服务（llama.cpp / vLLM 兼容）。

## 许可证

MIT — 见 [LICENSE](LICENSE)。（你的 DELTARUNE 游戏副本不在本许可证范围内。）
