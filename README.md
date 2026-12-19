# 垃圾短信识别 · SMS Spam Classification

《深度学习实践》基础题 2 的完整课程大作业：UCI SMS Spam Collection 数据清洗与划分、TF-IDF 线性基线、TextCNN / BiGRU-Attention / TextCNN-BiGRU-Attention 自建网络、DistilBERT 微调，以及字符 n-gram LinearSVC + DistilBERT 的验证集概率融合。

- 代码仓库：<https://github.com/shengli-13/sms-spam-classification>
- 实验报告：`report/学号_姓名_垃圾短信识别.docx` / `.pdf`（提交前请把封面学号和姓名替换为本人信息，并按“学号+姓名+选题题目”重命名文件）
- 模型权重发布：[`v1.0-model`](https://github.com/shengli-13/sms-spam-classification/releases/tag/v1.0-model)（含 `distilbert_seed42.pt`；基座 DistilBERT 由脚本下载）
- 演示视频：`demo/demo.mp4`（22 秒，H.264，内容为真实推理输出与测试集指标）

> 全部模型均在本机训练，未使用在线推理 API。数据、训练日志、预测明细、图表和 JSON 结果均保留在仓库中。

## 1. 结果摘要

数据：原始 5,572 条（README 标注 5,574 条），大小写无关去重后 5,157 条；分层 70/15/15 划分为 3,609 / 774 / 774。

| 模型 | 验证 F1 | 测试 Acc | 测试 P | 测试 R | 测试 F1 | 测试 PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 多数类基线 | 0.0000 | 0.8760 | 0.0000 | 0.0000 | 0.0000 | 0.1240 |
| MultinomialNB | 0.9630 | 0.9948 | 0.9894 | 0.9688 | 0.9789 | 0.9869 |
| LogisticRegression (char) | 0.9634 | 0.9974 | 1.0000 | 0.9792 | 0.9895 | 0.9997 |
| LinearSVC (char) | 0.9684 | 0.9974 | 1.0000 | 0.9792 | 0.9895 | 0.9999 |
| TextCNN | 0.9412 | 0.9935 | 0.9789 | 0.9688 | 0.9738 | 0.9981 |
| BiGRU-Attention | 0.9519 | 0.9845 | 0.9773 | 0.8958 | 0.9348 | 0.9852 |
| HybridSpamNet (3 seeds) | 0.9500 | 0.9854 | 0.9740 | 0.9062 | 0.9385±0.0167 | 0.9906±0.0047 |
| DistilBERT (3 seeds) | 0.9556 | 0.9927 | 0.9892 | 0.9514 | 0.9698±0.0093 | 0.9969±0.0018 |
| **Ensemble (LinearSVC + DistilBERT)** | **0.9735** | **0.9974** | **1.0000** | **0.9792** | **0.9895** | **0.9998** |

最终融合模型：`p = 0.65 p_SVC + 0.35 p_DistilBERT`，验证集阈值 0.480。测试集 774 条中 678 条 ham 全部正确、96 条 spam 中 94 条正确（0 个假正例、2 个假反例）。测试集 F1 的 bootstrap 95% 置信区间为 [0.9724, 1.0000]。融合模型在测试集上与最强单模型 LinearSVC 的预测完全一致（McNemar p=1.0），但将验证集 F1 从 0.9684 提升到 0.9735。

## 2. 快速开始

```powershell
# 1) 建议使用指定环境
$py = "D:\1_Environment\1_Anaconda_envs\ml\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:MKL_THREADING_LAYER = "SEQUENTIAL"

# 2) 一键复现全部数据、模型、结果、图表和 Word 报告
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Python $py

# 3) 只用命令行推理（需要已训练好的基线和 DistilBERT 检查点）
& $py src\predict.py --text "FREE entry! Call 09061701461 now to claim your £1000 prize."
& $py src\predict.py --text "Can you pick me up at 6? I'll be outside the station."
```

如果只安装了依赖、尚未训练 DistilBERT：

```powershell
& $py scripts\download_data.py
& $py src\train_baselines.py
& $py scripts\download_distilbert.py
& $py src\train_transformer.py --seed 42 --tag distilbert --epochs 4 --patience 2 --save-checkpoint
& $py src\evaluate_ensemble.py
```

或者从 GitHub Release 下载检查点，再运行融合评估：

```powershell
& $py scripts\download_checkpoint.py
& $py src\evaluate_ensemble.py
```

## 3. 项目结构

```text
sms-spam-classification/
├─ data/
│  ├─ raw/                    # UCI 原始语料、README、来源说明
│  └─ processed/              # train/val/test.csv、vocab.json、dataset_stats.json
├─ src/
│  ├─ config.py               # 路径与随机种子
│  ├─ env_setup.py            # 本机 MKL/cuDNN 适配
│  ├─ data_utils.py           # 规范化、分词、词表、字符预处理
│  ├─ prepare_data.py         # 去重、划分、词表、统计
│  ├─ models.py               # TextCNN / BiGRUAttention / HybridSpamNet
│  ├─ evaluation.py           # 指标、阈值、bootstrap、McNemar
│  ├─ train_baselines.py      # 69 组 TF-IDF 基线
│  ├─ train_neural.py         # 自建神经模型训练
│  ├─ train_transformer.py    # DistilBERT 微调
│  ├─ evaluate_ensemble.py    # Platt 校准 + 验证集融合/阈值选择
│  ├─ predict.py              # 推理 Demo
│  ├─ compile_results.py      # 汇总 results.json
│  └─ make_figures.py         # 生成报告图表
├─ scripts/
│  ├─ download_data.py
│  ├─ download_distilbert.py
│  ├─ download_checkpoint.py
│  ├─ run_all.ps1
│  ├─ build_report.py
│  └─ make_demo_video.py
├─ artifacts/
│  ├─ checkpoints/            # 基线/神经模型检查点（DistilBERT 见 Release）
│  ├─ metrics/                # 所有模型指标 JSON、experiment config
│  ├─ predictions/            # 验证集/测试集逐条预测
│  ├─ figures/                # 报告图片
│  └─ logs/                   # 训练日志
├─ report/
│  ├─ 学号_姓名_垃圾短信识别.docx
│  └─ 学号_姓名_垃圾短信识别.pdf
├─ demo/
│  ├─ demo.mp4                # 22 秒无声音演示（真实推理输出与指标）
│  └─ README.md
├─ results.json               # 汇总结果
├─ requirements.txt
└─ README.md
```

## 4. 数据与方法要点

- 原始语料来自 UCI SMS Spam Collection v.1；原始文件实际 5,572 行，README 写 5,574 行，项目以实际行数为准并记录校验值。
- 去重规则：NFKC + 空白合并 + 小写化后精确去重；未发现重复文本标签冲突。去重 415 条后为 5,157 条。
- 领域预处理：`<url>`、`<email>`、`<num>` 占位符保留联系方式/金额/回复号码等格式信号，标点不删除。
- 自建模型：Embedding 128；TextCNN 卷积核 2/3/4/5；BiGRU hidden=128（双向 256）+ 加性注意力；Hybrid 拼接 CNN 512 + attention 256 → FC 256 → 2。
- 预训练模型：DistilBERT-base（6 层、768 维、66.96M 参数），最大长度 160，lr=2e-5，AdamW，warmup+余弦退火，早停。
- 融合：验证集拟合 Platt 校准，搜索权重与阈值；测试集只最终评估。最终 `0.65/0.35`，阈值 `0.480`。

## 5. 环境与复现说明

- Python 3.11.17，PyTorch 2.13.0（CUDA 13.0），cuDNN 9.27.0，transformers 5.27.1，scikit-learn 1.9.1。
- GPU：NVIDIA RTX 4060 Laptop 8 GB；CPU：Intel i9-13900HX；RAM 15.7 GB。
- 本机直接调用 Python 时，MKL 默认线程层和 cuDNN 动态库路径需要适配；`src/env_setup.py` 会在导入前设置 `MKL_THREADING_LAYER=SEQUENTIAL` 并补充环境目录，脚本也会在训练前调用。
- 完整 3 个种子的自建模型与 DistilBERT 训练在 RTX 4060 上约需数分钟；基线网格搜索（69 组）约需数十秒。
- 报告中的全部数字均来自 `results.json`、`artifacts/metrics/*.json` 与 `artifacts/predictions/*.csv`。

## 6. 数据与代码引用

- 数据：Almeida T A, Hidalgo J M G, Yamakami A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. DocEng 2011: 259-262.
- 模型/工具：Kim (TextCNN, 2014)、Cho et al. (GRU, 2014)、Bahdanau et al. (attention, 2015)、Sanh et al. (DistilBERT, 2019)、Pedregosa et al. (scikit-learn, 2011)、Paszke et al. (PyTorch, 2019)、Wolf et al. (Transformers, 2020)。
- 本项目的数据处理、自建网络、训练/评估/融合/报告代码为自主实现；PyTorch、scikit-learn、Hugging Face Transformers 为公开库。未复制其他项目代码。
