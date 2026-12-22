# A3 双臂机器人饼干装盒 Agent

这是**南方科技大学（SUSTech）AI305 课程第 8 组的期末项目**。我们在 MuJoCo 中研究双臂机器人如何分批将饼干装入指定的目标盒。面对缺列、倾斜、预填充和双目标盒等布局，机器人需要判断每批搬多少块、放到哪里，以及什么时候该换个视角再看。

本仓库是 **A25 控制器的源码发布版**，由本仓库作者与 [@Zhengzihui409](https://github.com/Zhengzihui409) 共同开发。项目从 [早期在线 Qwen 方案](https://github.com/Zhengzihui409/a3-qwen-cookie-agent) 迭代而来，保留规则、在线模型和本地模型三种决策入口。A3 是双臂平台，当前方案主要使用左臂抓放。

**项目后期的模型推理全部在本地完成。** 最终 A25 方案将经过 LoRA 微调的 Qwen3-4B-Instruct-2507 部署在运行仿真的工作站上。每轮决策时，控制器将最新观测整理成结构化状态和候选动作，模型在本地 GPU 上实时推理，无需联网调用云端 API。几何控制器负责动作复检、轨迹规划和异常恢复。仓库保留纯规则模式用于对照，也保留早期云端接口供复现。

## 从观测到执行

1. **定位。** 从正面和左右腕部获取 RGB-D 图像，通过深度反投影与手眼标定重建盒沿、饼干连续段及目标列余量。深度由 MuJoCo 额外渲染。
2. **列出动作。** 枚举每批 1 到 10 块的搬运方案，检查夹爪间隙、目标容量与可达性。比如 `M/5/S2/T1C1` 表示从源盒第 2 列取 5 块，放进目标盒 1 的第 1 列。
3. **选择下一步。** 本地 Qwen3-4B 读取结构化文本，每轮从菜单中选一次搬运或补看。模型可选择 `OS` 观察源盒，或选择 `OT1` 观察目标盒 1。模型输出越界时回退到规则选择。
4. **复检与执行。** 控制器根据最新画面复核动作，通过逆运动学规划接近、夹持、搬运与释放。放好后核验实际数量，再生成下一轮菜单。

### 两个关键改动

- **主动观察。** 单目标末批仍缺至少 4 块，唯一可见连续段恰好满足需求，但无可行搬运候选时，若只剩一次常规补看且计数一致等条件成立，选择 OS 后控制器把观察中心沿源盒局部 Y 轴偏移 25 mm。偏移量由程序设定。稀疏二十块种子 91713012 的单局对照从 12/20 提高到 20/20。
- **双盒定位恢复。** 初次补看后，若尚未搬运且持续无法确认目标盒边缘，程序检查历史位姿时效、夹爪开度和净空，尝试返回原观察位姿，再用新画面定位。历史位姿只用于找回视野。

## 快速运行

在仓库根目录使用 Linux、Python 3.12 和 Git。仿真器单独下载，启动时会按照 [版本锁](simulator.lock.json) 核对评分协议源码。无显示器的服务器需要可用的 EGL 环境。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/Eter0109/a3_dual_arm_sim.git .deps/a3_dual_arm_sim
git -C .deps/a3_dual_arm_sim checkout --detach 2c36be484fe4f3eb5abc1c73c03597a887ef68fd
python -m pip install -r requirements.txt -e .deps/a3_dual_arm_sim
# 无显示器且支持 EGL 时启用
export MUJOCO_GL=egl
python run.py --mode rule --task two-boxes --seed 0 --output runs/dual-0
```

规则模式不需要 API Key 或模型权重。已有仿真器可用 `--sim-root` 指定路径。每次使用未创建的输出目录。查看 `episode.json` 获取得分与成功标记，查看 `events.json` 追踪复检、补看和恢复事件。

### 本地微调模型

需要支持 BF16 的 CUDA 环境、与驱动匹配的 PyTorch、Qwen3-4B-Instruct-2507 基座及匹配的 PEFT LoRA 适配器。请自行准备权重。代码仅加载本地文件，仓库不含训练数据、权重或训练流水线。

```bash
python -m pip install torch 'transformers>=4.56,<5' peft accelerate
export A3_BASE_MODEL=/path/to/Qwen3-4B-Instruct-2507
export A3_LORA=/path/to/lora
python run.py --mode local --task two-boxes --seed 0 --output runs/model-0
```

逐轮选择记录在 `batch_decisions.jsonl`。仅有基座无法复现微调模型的成绩。

### 云端模型（早期方案，可选）

选择 `--mode agent` 前，在当前终端安全设置 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `OPENAI_MODEL`。需要支持视觉输入的兼容服务。该模式会向服务发送场景图像与状态，可能产生费用。不要提交密钥。

## 实验记录

以下为团队冻结版本的仿真自测结果，使用本地微调模型和额外渲染的深度图。成功要求达到目标配额并满足原生评分器的释放、直立及稳定条件。

| 测试范围 | A24 | A25 |
| --- | ---: | ---: |
| 课程默认种子严格成功局数 | 138/140 | 140/140 |
| 默认种子累计得分 | 1932/1952 | 1952/1952 |
| 默认双盒成功局数 | 3/5 | 5/5 |
| 额外双盒验证成功局数 | 6/10 | 7/10 |

默认双盒种子 0 和 4 各补回 10 分。额外双盒种子 2512210 至 2512219 中，一局改善，九局持平。额外样本参与过版本选择，不能据此推断所有未知布局的表现。以上数据不代表规则模式或本发布包的独立复测结果。

## 下一步优化方向

1. **优先提升模型的自主决策与多步规划能力。** 目前模型每轮只能从程序列出的菜单中选择一步。下一步计划让模型根据任务目标、各盒余量和执行历史，自主提出多批次搬运计划。例如，先处理容易被遮挡的一列，再为下一批保留夹爪入口。控制器逐步检查可达性和碰撞风险，执行结果偏离预期时由模型重新规划。
2. **让模型学习选择观察位置。** 当前模型可以请求补看，具体视角和偏移量由规则确定。后续可利用补看前后的可见范围和抓取结果训练模型，让它判断应该看哪里、移动多远。
3. **用未见布局验证改进。** 在未参与训练和选版的种子上，对比单步选择与多步规划的严格成功率、补看次数和决策耗时，重点检查双盒遮挡与末批抓取。

## 代码导航

| 路径 | 用途 |
| --- | --- |
| [run.py](run.py) | 组装控制器、校验仿真器、运行单局 |
| [sensor](sensor/) | RGB-D 定位、手眼标定、观测和执行循环 |
| [policy/batch_decision_policy.py](policy/batch_decision_policy.py) | 动作生成、复检、视角调整 |
| [policy/a15_e.py](policy/a15_e.py) | 本地模型、动作校验与规则回退 |
| [policy/tray_stage_recovery.py](policy/tray_stage_recovery.py) | 双盒观察位姿恢复 |

旧实验接口说明：`observed_source.py` 中的可选分支引用 `depth_surface`、`observed_gaps` 和 `outer_grasp`。这些实验模块未随冻结版提供，当前 A25 入口不启用对应分支。

## 合作与来源

- **本仓库作者**负责困难场景优化、决策样本整理、模型接入、主动观察、失败恢复和批量回归验证。
- **[@Zhengzihui409](https://github.com/Zhengzihui409)** 负责早期视觉与几何控制框架、在线 Agent 及受约束动作菜单。
- **刘思哲**负责本地模型微调和相关仿真对照。

感谢 [A3 仿真项目](https://github.com/Eter0109/a3_dual_arm_sim) 提供仿真环境与评分协议。相关代码来源及许可见 [NOTICE.md](NOTICE.md) 和 [LICENSE](LICENSE)。
