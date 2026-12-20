<div align="center">

<img src="docs/assets/roboharness-wordmark.png" alt="RoboHarness" width="460">

## Minimal Coding Harness, General Robot Agents

[![Project Page](https://img.shields.io/badge/Project_Page-RoboHarness-263c78?style=for-the-badge&logo=googlechrome&logoColor=white)](https://roboharness-lab.github.io/) [![HF Paper](https://img.shields.io/badge/HF_Paper-2610.14018-ffb000?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/papers/2610.14018) [![arXiv](https://img.shields.io/badge/arXiv-2610.14018-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.14018)

<img src="docs/assets/paper/fig1-overview.png" alt="Figure 1: RoboHarness 总览" width="100%">

<sub><b>图 1.</b> RoboHarness 将异构机器人统一为可编辑的编程工作空间（<code>Task = task + harness</code>），以联合训练通用机器人智能体（RoboCoder）。</sub>

</div>

## 最新动态

- **2026-12-18** · 发布极简灵巧手工作空间（[`ShadowHand`](harness/ShadowHand/) & [`SharpaWave`](harness/SharpaWave/)）与自包含 MuJoCo 评测器（[`eval/dex`](eval/dex/)，[▶ MP4](https://github.com/BinceQu/RoboHarness/raw/main/docs/assets/dex/flagship-dex-3x2.mp4)）。

  <p align="center">
    <a href="https://github.com/BinceQu/RoboHarness/raw/main/docs/assets/dex/flagship-dex-3x2.mp4" title="点击观看 3×2 灵巧手演示高清 MP4">
      <img src="docs/assets/dex/flagship-dex-3x2.webp" alt="RoboHarness 灵巧手 3×2 演示（点击观看高清 MP4）" width="90%">
    </a>
  </p>

- **2026-11-29** · 发布完整论文（[arXiv](https://arxiv.org/abs/2610.14018)）、开源权重 [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) 及平级基准工作空间（[`harness/`](harness/)）。
- **2026-11-05** · 发布 [GPT-6 Astra BEHAVIOR 零样本实测](https://roboharness-lab.github.io/astra/)（100 任务平均 Q `45.7%`，[轨迹数据](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/tree/main/astra-v2-behavior)）。
- **2026-10-25** · 开源 [RoboHarness V2](https://roboharness-lab.github.io/v2/)：*Workspaces as Robot Harness*（[▶ MP4](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/6ef20797d4d7d03120a2d3c69bcba8d120451992/v2/site/video-roboharness-v2-film-superres.mp4)）。

  <p align="center">
    <a href="https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/6ef20797d4d7d03120a2d3c69bcba8d120451992/v2/site/video-roboharness-v2-film-superres.mp4" title="点击观看 RoboHarness V2 演示视频 (MP4)">
      <img src="docs/assets/news/v2-video-card.jpg" alt="RoboHarness V2: Workspaces as Robot Harness（点击观看视频）" width="68%">
    </a>
  </p>

- **2026-10-07** · 代码开源至 GitHub。
- **2026-09-29** · 发布 [V1 Technical Report](https://roboharness-lab.github.io/v1/)（[`v1` 分支](https://github.com/BinceQu/RoboHarness/tree/v1)，[▶ MP4](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/7e73016ce196802ffa89673b04905c605cbbf951/v1/docs/assets/method/roboharness-method.mp4)）。

  <p align="center">
    <a href="https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/7e73016ce196802ffa89673b04905c605cbbf951/v1/docs/assets/method/roboharness-method.mp4" title="点击观看 RoboHarness V1 演示视频 (MP4)">
      <img src="docs/assets/news/v1-video-card.jpg" alt="RoboHarness V1: A Simple Harness Outperforms VLA and World Action Models（点击观看视频）" width="68%">
    </a>
  </p>

---

## 论文核心内容简述

现有机器人 harness 普遍存在两大瓶颈：（1）**人工定义的黑盒动作工具限制了学习空间**，锁死了可达运动范围与回报上限；（2）**绑定特定本体的 API 割裂了训练数据**，阻碍跨本体轨迹聚合与规模化训练。

**RoboHarness** 提出以**极简编程工作空间（Minimal Coding Harness）**替代固定 API，把 harness 移到任务侧：**`Task = task + harness`**。

<div align="center">
<img src="docs/assets/paper/fig2-task-def.png" alt="Figure 2: Robot Coding Agent: Task = task + harness" width="76%">

<sub><b>图 2.</b> Robot Coding Agent（<code>Task = task + harness</code>）：每个机器人即一个由通用编程智能体直接操作的可编辑工作空间。</sub>
</div>

### 核心设计原则

1. **机器人即工程目录（Workspace as Harness）：** 每个 episode 从包含 `robot_config/`（URDF、关节序号与运动方向可视化）、`perception/`（按需读取的 RGB-D 与本体状态流）、可读源码 `tools/*.py` 和 `skills/` 的目录启动；切换机器人本体只需进入另一个工程。
2. **极简关节级硬件契约：** 每个机器人仅暴露最底层的关节控制接口（如 R1 Pro 为 27 维指令、双臂 ARX X5 为 14 维标量、Panda 为关节执行器接口），保证可达动作空间最大化，同时让不同工具集共享同一底层接口。
3. **工具是梯子而非围栏：** 工具实现以可读 Python 源码暴露给 agent，运行时既可以直接调用，也可以即时修补工具 bug 或降级编写自定义 IK / 关节控制脚本。
4. **传感器数据流落盘按需读取：** RGB、深度、追踪关键点和本体状态统一归档在 `perception/` 并由 `latest.json` 索引，避免 ReAct 风格堆叠图像稀释上下文，也支持 agent 自写感知脚本。
5. **后台异步执行与闭环伺服：** 耗时动作可在 shell 后台运行，agent 还能将感知脚本与控制脚本直接串联为闭环伺服程序，减少简单重复动作的大模型调用开销。

### 机器人 Harness 能力对比（表 1）

<div align="center">
<img src="docs/assets/paper/table1-comparison.png" alt="Table 1: 机器人 Harness 能力对比" width="100%">

<sub><b>表 1.</b> 机器人 Harness 能力对比（<code>✓</code> 支持；<code>✗</code> 不支持；<code>✓†</code> 附带条件支持）。</sub>
</div>

### 核心实验结果：零样本表达力、跨本体缩放与协同训练（图 9）

<div align="center">
<img src="docs/assets/paper/fig9-train-ablation.png" alt="Figure 9: 基准对比、混合训练数据、多域缩放及跨工具集/跨本体迁移消融" width="100%">

<sub><b>图 9.</b> <b>(a)</b> <b>RoboCoder-27B</b> 在严格留出评测集上与参考系统的综合对比：BEHAVIOR（<code>43.27%</code>）、RoboDojo（<code>31.64%</code>）、RoboCasa365（<code>46.0%</code>）。<b>(b)</b> 约 200M token 的五域混合 SFT 数据分布。<b>(c–d)</b> 多本体/多工具集混合 SFT 在 RoboDojo（<code>0.151 → 0.226</code>）与 RoboCasa365（<code>0.20 → 0.34</code>）上均显著超越单域 SFT。<b>(e–f)</b> 仅在 ARX X5 Agent-dev 上训练即可在未见工具集（URA）上降低 <code>8.8%</code> 验证损失、在未见机器人本体（Panda）上降低 <code>8.9%</code> 验证损失。</sub>
</div>

- **跨异构本体与第三方工具集的零样本表达力：** 将第三方 harness 移植进 RoboHarness 契约不掉点甚至反超——RoboDojo ARX X5 上 `uni-robot-agent` 原生 `31.39%` vs. RoboHarness 移植 `30.78%`；RoboCasa365 Panda 上 `HexaShell` 原生 `42%` vs. RoboHarness 同轮次对齐 `48%`（不截断轮次达 `62%`）；BEHAVIOR R1 Pro 上 GPT-6 Astra 100 任务零样本达 `45.7%`（Qwen3.8-Flash-Next 技能子集 `44.5%`）。
- **无冲突的跨本体 / 跨工具集数据缩放：** 聚合五部分约 200M token SFT 数据（`R1 Pro`、`ARX X5 Agent-dev`、`ARX X5 URA`、`Panda Agent-dev`、`Panda HexaShell`）后，全量混合 SFT 相比单域 SFT 在 RoboDojo 提升 **`+7.5` 分**（`0.151 → 0.226`，基座 `0.100`），在 RoboCasa365 提升 **`+14.0` 分**（`0.20 → 0.34`，基座 `0.15`）；单域训练还能向未见工具集与未见本体零样本迁移（验证损失分别下降 **`8.8%`** 与 **`8.9%`**）。
- **从零起步的 Harness–模型协同训练（Co-training）：** 从 `Qwen3.8-27B` 与空任务 harness 出发，meta-agent 自主构建并持续迭代工具与技能（结合错误掩码与 harness 剪枝防过拟合），且历史版本的轨迹跨迭代完全兼容可直接复用，在 RoboDojo 上持续推进至 **`0.2012`**。

完整图文简写版见项目主页 **[roboharness-lab.github.io/paper/](https://roboharness-lab.github.io/paper/)**。

---

## 仓库结构

```text
RoboHarness/
├── 3rd_party/               # 固定版本的外部仿真器子模块
│   ├── BEHAVIOR/            # StanfordVL/BEHAVIOR-1K
│   ├── RoboDojo/            # RoboDojo-Benchmark/RoboDojo
│   └── robocasa/            # robocasa/robocasa
├── harness/                 # 五个平级工作空间模板（一本体一工作空间）
│   ├── R1_pro/              # 人形双臂移动操作（BEHAVIOR-1K）
│   ├── ARX_X5_Agent-dev/    # 双臂桌面操作（RoboDojo）
│   ├── Panda_HexaShell_port/# 单臂移动操作（RoboCasa365）
│   ├── ShadowHand/          # 极简 Shadow 灵巧手工作空间（26 / 52 DoF）
│   └── SharpaWave/          # 极简 Sharpa Wave 22-DoF 灵巧手工作空间（28 DoF）
├── prompt/                  # 各工作空间的冻结任务提示词与 SHA-256 清单
│   ├── R1_pro/
│   ├── ARX_X5_Agent-dev/
│   ├── Panda_HexaShell_port/
│   ├── ShadowHand/
│   └── SharpaWave/
├── eval/                    # 自包含评测器与仿真接口
│   ├── behavior_r1pro/      # BEHAVIOR-1K 评测器（R1 Pro）
│   ├── robodojo_arx/        # RoboDojo 评测器与仿真桥接（ARX X5）
│   ├── robocasa_hexashell/  # RoboCasa365 OOD 评测器（Panda）
│   ├── dex/                 # 零真值 AF_UNIX MuJoCo 灵巧手评测桥接（ShadowHand & SharpaWave）
│   ├── behavior/            # BEHAVIOR RGB-D 接口与官方评测器封装
│   └── viewer/              # 只读轨迹查看器
├── configs/                 # 冻结基准配置清单与示例配置
├── scripts/                 # 启动脚本、资产下载、安装与主页构建脚本
└── docs/ tests/ website/    # 文档、自动化一致性/防泄露测试与项目主页源码
```

---

## 复现论文基准测试

克隆仓库并拉取仿真器子模块：

```bash
git clone --recurse-submodules https://github.com/BinceQu/RoboHarness.git
cd RoboHarness
```

每个论文基准均提供冻结工作空间、SHA-256 校验提示词/用例清单、`profile.example.json`（复制为 git 忽略的 `profile.local.json` 填入本机环境）以及一键启动脚本：

| 论文基准 | 模型 | 工作空间与提示词 | 仿真器（`3rd_party/`） | 评测器与启动入口 |
| :--- | :--- | :--- | :--- | :--- |
| **BEHAVIOR-1K**（9×5 = 45 用例） | `Qwen3.8-Flash-Next` | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_qwen3.8-flashnext_behavior.sh` |
| **BEHAVIOR-1K**（9×5 = 45 用例） | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_robocoder-27b_behavior.sh` |
| **RoboDojo**（42×3 = 126 用例） | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/ARX_X5_Agent-dev`](harness/ARX_X5_Agent-dev/) · [`prompt/ARX_X5_Agent-dev`](prompt/ARX_X5_Agent-dev/) | [`3rd_party/RoboDojo`](3rd_party/) | [`eval/robodojo_arx/`](eval/robodojo_arx/README.md)<br>`scripts/run_robocoder-27b_robodojo.sh` |
| **RoboCasa365**（50×2 = 100 OOD 用例） | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/Panda_HexaShell_port`](harness/Panda_HexaShell_port/) · [`prompt/Panda_HexaShell_port`](prompt/Panda_HexaShell_port/) | [`3rd_party/robocasa`](3rd_party/) | [`eval/robocasa_hexashell/`](eval/robocasa_hexashell/README.md)<br>`scripts/run_robocoder-27b_robocasa.sh` |

### 快速检查

```bash
# 1. 下载 SHA-256 固定的机器人网格与 CuRobo 二进制资产（assets.lock.json）
python3 scripts/fetch_assets.py --group v2-r1pro --group v2-x5

# 2. 零 GPU dry-run 校验全部四个基准清单与工作空间
bash scripts/run_qwen3.8-flashnext_behavior.sh --dry-run
bash scripts/run_robocoder-27b_behavior.sh --dry-run
bash scripts/run_robocoder-27b_robodojo.sh --task align_blocks --seed 0 --dry-run
bash scripts/run_robocoder-27b_robocasa.sh --tasks CloseBlenderLid CloseFridge --dry-run
```

各基准的完整环境准备（OmniGibson / Isaac Sim、RoboDojo、RoboCasa + robosuite + MuJoCo、SAM3、Pi 及 [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b) OpenAI 兼容部署）请见对应 README：
- **BEHAVIOR-1K（`R1_pro`）**：[`eval/behavior_r1pro/README.md`](eval/behavior_r1pro/README.md)
- **RoboDojo（`ARX_X5_Agent-dev`）**：[`eval/robodojo_arx/README.md`](eval/robodojo_arx/README.md)
- **RoboCasa365（`Panda_HexaShell_port`）**：[`eval/robocasa_hexashell/README.md`](eval/robocasa_hexashell/README.md)

---

## V1 Technical Report 归档（`v1` 分支）

**V1 Technical Report** 的完整旧版代码（含旧版 README、Claude Code / Codex 插件与 `./run.sh`）已独立保存在 **[`v1` 分支](https://github.com/BinceQu/RoboHarness/tree/v1)**，插件打包附件见 **[`v1.0-paper` Release](https://github.com/BinceQu/RoboHarness/releases/tag/v1.0-paper)**，`main` 分支仅保留最新完整论文的工作空间与复现评测代码。

---

## 引用

如果 RoboHarness 对你的研究有帮助，请引用我们的论文：

```bibtex
@misc{qu2026roboharness,
  title         = {RoboHarness: Minimal Coding Harness, General Robot Agents},
  author        = {Bince Qu and Xiyan Jiang and Zheng Liu and Wei Chen and Bo Zhang},
  year          = {2026},
  eprint        = {2610.14018},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2610.14018},
  url           = {https://arxiv.org/abs/2610.14018}
}
```

也可以点击 GitHub 仓库页右侧的 **Cite this repository**，获取由 [`CITATION.cff`](CITATION.cff) 生成的引用格式。

## 开发与许可

可运行 `pytest tests/test_workspace_catalog.py tests/test_setup_sources.py tests/test_runtime_storage_proc.py` 检查工作空间清单与防泄露规则，或运行 `./scripts/check.sh` 执行 CPU 检查。贡献指南见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

仓库代码采用 [MIT 许可证](LICENSE)，第三方组件许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。BEHAVIOR / RoboDojo / RoboCasa 资产、NVIDIA Isaac Sim 与模型权重遵循各自的使用条款。
