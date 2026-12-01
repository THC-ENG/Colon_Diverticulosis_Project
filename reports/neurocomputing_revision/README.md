# 可复算汇总与协议修补

本目录记录对既有实验产物的描述性复算。未开展新训练，未证明修补后的配置提升性能。三组历史 Student 均为单个 seed 42；历史教师实际输入 ID 尚不能由已存 checkpoint 完整确认。

## 当前结果

| 历史训练组 | 外测条目 | Dice | Boundary F1 | HD95 |
| --- | ---: | ---: | ---: | ---: |
| Expert only | 932 | 0.639944 | 0.381336 | 59.4570 |
| Expert + R1 | 932 | 0.657932 | 0.390023 | 58.0432 |
| Expert + R1 + R2 | 932 | 0.648655 | 0.406995 | 63.8427 |

R2 相对 R1 的总体 Dice 下降 0.928 个百分点。C5 下降 3.125 个百分点，C6 增加 0.068 个百分点。R2 的边界 F1 上升与 HD95 恶化同时发生，不能概括为边界质量全面改善。

3,785 个 manifest 图像条目中有 24 组图像文件字节重复，均在 external/test 内；932 个外测条目对应 891 个不同图像文件哈希。按哈希组等权、组内先对各条目的已存指标求均值后，L/R1/R1R2 Dice 为 0.636092/0.653895/0.645187，排序保持不变。11 组的掩膜文件哈希不同，这只能说明文件字节不同，不能直接认定标签像素冲突。尚未完成解码像素查重、近重复或患者/视频分组检查。

## 复算

在项目根目录、包含 torch/numpy/matplotlib/opencv 的研究环境运行：

```powershell
python tools/analyze_neurocomputing_assets.py
python tools/check_revision_protocol.py
```

前者需要本地原数据与 `runs/flywheel_full_manual_bridge_1500`，公开汇总文件不足以独立复现所有原始指标。后者使用合成张量，调用真实 `train._run_epoch` 检查梯度，不需要数据集或模型下载。实际验证环境为 Python 3.10.19 的 SAM_RSU 环境、PyTorch 2.5.1+cu121，梯度检查在 CPU 执行。

`python tools/profile_student_revision.py` 使用本地 R1 checkpoint 严格加载，无下载、无训练。RTX 4060 Laptop GPU 上，batch=1、256×256、float32、禁用 TF32/AMP，预热 20 次后同步测 100 次 forward，参数量 38,359,912，均值/中位数/P95 为 20.31/19.49/28.23 ms，峰值 PyTorch 已分配显存 190.40 MiB。包括已配置的辅助头，不含数据加载、预处理、后处理或教师。原始汇总保存在 `student_profile.json`，不能据此声称临床端到端实时性能。

`analysis/historical_metrics.csv` 为逐数据域指标；`paired_differences.csv` 为描述性配对差值；`duplicate_group_weighted_metrics.csv` 为重复组等权敏感性分析；`workflow_counts.csv`、`source_composition.csv` 和 `review_score_distributions.csv` 为监督处理工作量与分布；`figures/` 保存相应 PNG/PDF。人工通过/拒绝标签不能替代真实掩膜质量。

## 新协议接口

- `medsam_tools/finetune_lora.py` 默认只读 `train`。每次新训练将实际输入 ID、图像/掩膜哈希、基础/初始化权重哈希、manifest 哈希和参数写入 checkpoint 及相邻 `.inputs.json`。
- `tools/run_full_flywheel.py` 默认 T0 subset 为 `L_small`，T1 为 `L_small,pseudo_round1`，教师 split 为 `train`。可以显式改变参数，但必须按实际使用的数据报告。默认值不构成所有输入来源均已验证的保证。
- `train.py --deep-supervision-targets labeled_only` 在 StudentCompositeLoss 协议下，使辅助分割头只接受专家标签。历史默认 `all` 保留，便于复现旧训练。正式伪标签权重消融必须显式启用 `labeled_only` 或关闭 deep supervision。
- 修补后四项梯度检查通过：旧模式可观察到伪标签辅助梯度；新模式零伪标签权重时伪标签主/辅助梯度均为零；纯伪标签零权重 batch 不报错；正伪标签权重时主头获得梯度而辅助头仍隔离。

还需建立干净教师、统一按 optimizer steps 计量的训练入口、SSL 基线及多种子验证。该改动没有追溯修复旧 checkpoint，也没有把历史成绩改写为新协议成绩。

## 公开范围

公开分支仅保存代码及汇总统计/统计图，不包含本次论文、TeX、审稿文本、修订计划、原始图像、权重或逐图数据。完整来源索引与本地论文另外存档。
