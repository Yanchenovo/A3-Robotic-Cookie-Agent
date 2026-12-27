# 代码来源和复现边界

- 原生仿真器、模型资源和评分协议来自 [Eter0109/a3_dual_arm_sim](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd)，按 README 单独获取。根目录的 LICENSE 保留上游 MIT 许可。
- `sensor/a3_continuability` 和 `sensor/a3_batch_skills` 包含本项目依赖的 A3 RGB-D V7 模块。来源为 A3 团队的定位器代码快照 `c430ff2867f1e2176526afab8533a40bfdb6c9f1` 下的 `examples/sensor_rgbd/bundles/v7/code` 及其 `vendor` 子目录。
- `policy/` 是饼干搬运项目经实测的图像决策与执行代码。分享版将工作目录、API 配置和运行结果输出改为可在独立仓库运行的形式。

- 本版本基于 Group 8 共同开发的 [Zhengzihui409/a3-qwen-cookie-agent](https://github.com/Zhengzihui409/a3-qwen-cookie-agent) 继续迭代。保留原有版权声明和许可文件。基座模型、仿真资产、原始训练样本及录像需单独获取。

- `adapters/sft549/` 是 AI305 第 8 组刘思哲微调的 PEFT 适配器与配置。基座为 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)，使用基座时请遵循其许可。适配器、报告和实验记录的署名及来源独立于上游仿真器的 MIT 声明。
- `docs/report.pdf` 为Haocheng Li、Zihui Zheng、Sizhe Liu的 AI305 英文课程报告。两份 CSV 来自该组冻结评测记录和复核后的配对实验。
