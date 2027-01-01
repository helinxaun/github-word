# 深度学习课程设计：基于卷积神经网络的水果图像分类

- **课程**：深度学习　　**专业班级**：大数据2301
- **小组成员**：廖子洋（202310060104）、贺林轩（202310060108）、李佳俊（202310060125）
- **指导教师**：朱辉、雷杰、杨忠菲
- **完成日期**：2027-01-01
- **代码仓库**：https://github.com/<请填写实际 GitHub 仓库地址>/fruit-classification-cnn（提交前请替换为实际仓库地址，见文末“上传 GitHub”）

## 一、项目概述

围绕“基于卷积神经网络的水果图像分类”课题，基于 Kaggle 公开数据集（10 类水果，CC0 协议）完成：数据清点与质量审计 → 重复图像检测与去重 → 6∶2∶2 分层划分 → 统一预处理与数据增强 → 自实现小型卷积网络（FruitLeNet）与深层残差网络（ResNet-18，加载 ImageNet 官方预训练权重微调）→ 训练、早停与验证集最优权重保存 → 测试集评估、混淆矩阵、误判样本与置信度分析 → 17 组超参数/正则化/增强/预训练对照实验 → 单张/批量推理程序与 11 项健壮性测试 → 自动生成规范化课程设计报告。

## 二、主要结果摘要

### 1. 数据

- 原始图像 **3326** 张（train 2301 / test 1025），10 个类别，全部可解码；
- 剔除 1 张 1×1 像素异常图；基于 MD5 + dHash + 缩略图 RMSE + HSV 直方图交集联合判定重复，删除精确重复 124 张、近重复 70 张（共 188 个重复组）；
- 去重后保留 **3131** 张，固定种子 42 按类别分层 6∶2∶2 划分为训练集 1878、验证集 626、测试集 627；划分后跨集合重复 0 对；
- 类别轻度不平衡：最多 kiwi 335 张 / 最少 pineapple 256 张 ≈ 1.31∶1；原始尺寸共 287 种，统一为 3×224×224。

### 2. 两个主模型（测试集 627 张，不参与训练与调参）

| 模型 | 参数量 | MACs | 验证集最佳准确率 | 测试 Top-1 | 测试 Top-3 | 宏平均 F1 | 训练耗时 | GPU 单张时延 |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 预训练微调（主模型） | 11,181,642 | 1813.57 M | 96.81%（第 23 轮） | **95.69%** | 99.36% | 95.65% | 165.3 s | 3.61 ms |
| FruitLeNet 从头训练（基线） | 654,890 | 994.41 M | 77.64%（第 61 轮） | 74.16% | 94.42% | 73.64% | 372.8 s | 1.06 ms |

- 主模型 ResNet-18 共误判 27 张；基线共误判 162 张；
- 主模型错误率最高的类别组合：cherry→strawberry 4 张（占真实类 6.0%）; apple→mango 3 张（占真实类 5.8%）; kiwi→mango 3 张（占真实类 4.5%）；
- 主模型置信度：正确样本中位数 0.9105，错误样本中位数 0.5243，置信度 ≥0.9 的高置信误判 0 张。

### 3. 对照实验（统一预算：最多 15 轮、早停 patience=5，依据验证集选型）

验证集最优配置为 **A1（学习率 lr=1e-4）**，验证准确率 96.65%，测试准确率 95.06%。主实验超参数取自对照实验与预实验结果（ResNet-18：AdamW，lr=0.0001，batch=32，wd=0.0001，余弦退火，标签平滑 0.1，aug=full，30 轮、早停 8；FruitLeNet：AdamW，lr=0.001，Dropout 0.15，70 轮、早停 15；FruitLeNet 的 3 组学习率/Dropout 预实验见 `outputs/results/pilot_fruitlenet_summary.json`）。

| 组别 | 编号 | 配置 | 验证准确率 | 验证损失 | 测试准确率 | 最佳轮次 | 实际轮数 | 耗时(s) |
|---|---|---|---|---|---|---|---|---|
| 参考配置 | R0 | 参考配置 R0（AdamW, lr=3e-4, bs=32, full, 预训练微调） | 95.53% | 0.2439 | 94.90% | 11 | 15 | 233 |
| 学习率 | A1 | 学习率 lr=1e-4 | 96.65% | 0.2380 | 95.06% | 12 | 15 | 219 |
| 学习率 | A3 | 学习率 lr=1e-3 | 93.93% | 0.2603 | 93.46% | 15 | 15 | 245 |
| 学习率 | A4 | 学习率 lr=3e-3 | 79.55% | 0.6779 | 76.55% | 15 | 15 | 235 |
| 批大小 | B1 | 批大小 batch=16 | 95.53% | 0.2147 | 94.90% | 9 | 14（早停） | 231 |
| 批大小 | B3 | 批大小 batch=64 | 96.01% | 0.2408 | 95.06% | 12 | 15 | 246 |
| 优化器/正则化 | C1 | SGD+Momentum(0.9), lr=1e-3 | 95.53% | 0.2691 | 94.42% | 10 | 15（早停） | 238 |
| 优化器/正则化 | C2 | 优化器 Adam（lr=3e-4） | 95.69% | 0.2400 | 95.37% | 11 | 15 | 237 |
| 优化器/正则化 | C3 | 权重衰减 wd=1e-2 | 95.37% | 0.2291 | 95.22% | 15 | 15 | 238 |
| 优化器/正则化 | C4 | 关闭标签平滑 label_smoothing=0 | 95.05% | 0.1740 | 94.90% | 15 | 15 | 209 |
| 优化器/正则化 | C5 | 分类头 Dropout p=0.3 | 96.33% | 0.2210 | 95.69% | 11 | 15 | 151 |
| 数据增强 | D0 | 无数据增强 aug=none | 95.53% | 0.2932 | 94.26% | 11 | 15 | 89 |
| 数据增强 | D1 | 仅随机裁剪+翻转 aug=flip | 96.33% | 0.2312 | 94.58% | 15 | 15 | 90 |
| 数据增强 | D2 | 裁剪+翻转+旋转 aug=basic | 96.17% | 0.2186 | 94.90% | 13 | 15 | 87 |
| 数据增强 | D4 | 强增强 aug=strong | 94.41% | 0.2760 | 93.62% | 14 | 15 | 110 |
| 预训练/冻结 | E1 | ResNet-18 从头训练（无预训练权重） | 76.36% | 0.7489 | 74.96% | 15 | 15 | 106 |
| 预训练/冻结 | E2 | 预训练骨干冻结，仅训练分类头 | 91.85% | 0.4803 | 91.23% | 13 | 15 | 102 |
| 预训练/冻结 | E3 | FruitLeNet 小型 CNN 从头训练 | 61.34% | 1.1283 | 62.20% | 13 | 15 | 108 |

全部主实验与对照实验累计训练耗时约 61.9 分钟（远低于 4 小时约束）。结果文件见 `outputs/results/ablation_results.csv`，图见 `outputs/figures/fig16_ablation_results.png`。

### 4. 推理程序与健壮性

- `06_inference.py` 支持单张图片或整个文件夹，输出类别、置信度与 Top-3 候选并保存 CSV；与训练共用模型定义和预处理（检查点内保存类别顺序、输入尺寸与归一化参数）；
- 演示文件夹 `dataset/demo_images`（48 张）全部成功预测，结果见 `outputs/results/inference_demo.csv` 与 `outputs/figures/fig18_inference_demo.png`；
- 健壮性测试 **11/11 项通过**（损坏图像/空文件/异常尺寸/灰度/RGBA、权重缺失或损坏、类别目录缺失或为空、配置错误、输入路径不存在、空文件夹、显存不足自动降级），记录见 `outputs/logs/robustness_test.txt`。
- **显存不足自动降级**：`batch_size=8192` 触发 CUDA OOM 后清空缓存并把批大小减半重试，批大小序列 8192 → 4096 → 2048 → 1024 → 512 → 256，最终在 `batch_size=256` 下成功完成训练（记录见 `outputs/results/oom_fallback_summary.json`）。

## 三、实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 家庭版（64 位） |
| CPU / 内存 | Intel Core i5-13500HX（14 核 20 线程）/ 16 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU（6.00 GB 显存） |
| Python | 3.12.10 |
| PyTorch / torchvision | 2.9.1+cu128 / 0.24.1（CUDA 12.8） |
| 主要依赖 | numpy、pandas、scikit-learn、matplotlib、Pillow、PyYAML、python-docx、PyMuPDF、pywin32（固定版本见 `requirements.txt`） |

## 四、目录结构

```
实验资料/
├── README.md                     本文件
├── requirements.txt              依赖清单（固定版本）
├── 课程设计报告-基于卷积神经网络的水果分类方法.docx / .pdf
├── code/                         全部可复现代码（01～09 按步骤编号）
│   ├── config.py                 路径、类别映射、默认超参数
│   ├── configs/                  主实验配置文件（resnet18_finetune.json、fruitlenet.json）
│   ├── data_utils.py             预处理/增强、FruitDataset、DataLoader
│   ├── models.py                 FruitLeNet、FruitResNet18、预训练权重加载、参数量/MACs/感受野剖析
│   ├── engine.py                 训练/评估循环、早停、检查点、OOM 降级
│   ├── viz_style.py / report_docx.py / docx_template.py / make_formula_assets.py
│   ├── 01_prepare_data.py        审计、去重、6∶2∶2 划分、类别映射
│   ├── 02_analyze_data.py        统计与数据可视化（fig02～fig06）
│   ├── 03_train.py               配置驱动的训练入口
│   ├── 04_experiments.py         17 组对照实验（支持断点续跑）
│   ├── 05_evaluate.py            测试集评估、误差分析、时延与对比图（fig09～fig17）
│   ├── 06_inference.py           推理程序（单张/文件夹，Top-3 + CSV）
│   ├── 07_robustness_test.py     异常情况处理测试
│   ├── 08_make_diagrams.py       技术路线图、网络结构图（fig01、fig07、fig08）
│   ├── 09_build_report.py        自动生成报告 docx 并导出 PDF
│   └── make_readme.py            生成本 README
├── dataset/
│   ├── raw/                      原始下载包 fruit10.zip 与解压目录
│   ├── processed/{train,val,test}/<类别>/*.jpg   去重划分后的规范数据
│   ├── demo_images/              推理演示图片（48 张，无标签）
│   ├── robustness_cases/         异常测试样例
│   ├── class_mapping.json / split_manifest.csv / audit_records.csv / audit_summary.json
├── outputs/
│   ├── figures/                  fig01～fig18（PNG，200 dpi）
│   ├── logs/                     逐轮训练日志、运行配置、健壮性测试记录、推理日志
│   ├── models/                   验证集最优权重 resnet18_finetune_best.pth、fruitlenet_best.pth 等
│   └── results/                  指标、混淆矩阵、误判明细、对照实验、训练历史等
```

## 五、环境安装

```bash
# 1) GPU 版 PyTorch（CUDA 12.8 源；无 GPU 可改用 CPU 源或直接 pip install torch）
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
# 2) 其余依赖
pip install -r requirements.txt
```

## 六、数据获取与复现步骤

数据来源：[Fruit Classification (10 Class) — Kaggle](https://www.kaggle.com/datasets/karimabdulnabi/fruit-classification10-class)（CC0: Public Domain）。
压缩包 SHA-256：`a926c79095764086eadccd2a27c0c9e06d554a34260eb6b8a23c751373701a45`。

在 `实验资料/code` 目录下按顺序执行：

```bash
# （可选）重新下载原始数据并解压到 dataset/raw/extracted/MY_data/（若已附带则跳过）
curl -L -o ../dataset/raw/fruit10.zip https://www.kaggle.com/api/v1/datasets/download/karimabdulnabi/fruit-classification10-class
# 解压后应为 ../dataset/raw/extracted/MY_data/{train,test,predict}/

python 01_prepare_data.py          # 数据审计、去重、6:2:2 划分、类别映射（约 10~15 分钟）
python 02_analyze_data.py          # 数据分析与图表（fig02~fig06）
python 03_train.py --config resnet18_finetune.json   # 主模型 ResNet-18 迁移学习（约 3 分钟，首次自动下载官方预训练权重）
python 03_train.py --config fruitlenet.json          # 基线 FruitLeNet（约 6 分钟）
python 04_experiments.py           # 17 组对照实验（约 1 小时；可断点续跑，--groups / --only 可只跑部分）
python 05_evaluate.py              # 测试集指标、误差分析、时延与对比图（fig09~fig17）
python 06_inference.py --source ../dataset/processed/test/apple/apple_002.jpg --repeat 50 --output ../outputs/results/inference_single_test.csv
python 06_inference.py --source ../dataset/demo_images --output ../outputs/results/inference_demo.csv --demo-fig ../outputs/figures/fig18_inference_demo.png
python 07_robustness_test.py       # 11 项异常处理测试（含 OOM 降级演示，约 1~2 分钟）
python 08_make_diagrams.py && python make_formula_assets.py && python 09_build_report.py   # 生成报告 docx/pdf
```

- 所有路径与超参数均可通过 `--config configs/*.json` 与 `--set key=value` 覆盖（如 `--set lr=1e-4 --set epochs=20`），训练脚本中不硬编码；
- 随机种子固定为 42（Python/NumPy/PyTorch/cuDNN 确定性）；
- 模型权重生成方式：`03_train.py` 训练后在 `outputs/models/{run_name}_best.pth` 保存验证集最优检查点（含权重、类别列表、输入尺寸、归一化参数与配置），推理脚本可直接加载；对照实验的检查点可由 `04_experiments.py` 重新生成（提交版本已清理以控制体积）；官方 ResNet-18 预训练权重 resnet18-f37072fd.pth 首次训练自动缓存到 `~/.cache/torch/hub/checkpoints/`。

## 七、结果文件索引

| 内容 | 位置 |
|---|---|
| 课程设计报告 | `课程设计报告-基于卷积神经网络的水果分类方法.docx / .pdf` |
| 全部图表（18 幅） | `outputs/figures/` |
| 训练日志 / 配置记录 | `outputs/logs/train_*.csv`、`config_*.json` |
| 训练历史 | `outputs/results/history_*.json` |
| 测试集指标、每类指标、混淆矩阵、误判明细 | `outputs/results/test_metrics_*.json`、`per_class_*.csv`、`confusion_matrix_*.csv`、`confusion_pairs_*.csv`、`misclassified_*.csv`、`error_cases_*.csv` |
| 对照实验结果 | `outputs/results/ablation_results.csv`、`history_exp_*.json`（对照实验检查点在提交版本中已清理，可运行 `04_experiments.py` 复现） |
| 模型对比、时延 | `outputs/results/model_comparison.csv`、`latency.json` |
| 推理结果 | `outputs/results/inference_demo.csv`、`inference_single_test.csv` |
| 健壮性测试 | `outputs/logs/robustness_test.txt`、`outputs/results/robustness_results.json` |
| 显存不足降级演示 | `outputs/logs/oom_fallback_demo.txt`、`outputs/results/oom_fallback_summary.json`、`outputs/results/history_oom_fallback_demo.json` |
| FruitLeNet 预实验 | `outputs/results/pilot_fruitlenet_summary.json`、`outputs/logs/pilot_fl_*.log` |
| 数据审计 | `dataset/audit_records.csv`、`audit_summary.json`、`split_manifest.csv`、`class_mapping.json` |

## 八、引用与合规

- 数据集：Kaggle “Fruit Classification (10 Class)”（karimabdulnabi），CC0 公共领域许可，仅用于教学与科研；
- 预训练权重：torchvision 官方 ResNet-18 ImageNet 权重（https://download.pytorch.org/models/resnet18-f37072fd.pth）；网络结构（LeNet-5、ResNet-18）为自行实现，未调用 `torchvision.models` / `timm.create_model()` 高层接口；
- 参考文献见报告“参考文献”部分（LeCun 1998、He 2016、Loshchilov 2019 等 16 篇）。

## 九、上传 GitHub（提交前操作）

当前环境未配置 GitHub 账号与仓库，代码已整理为可直接上传的结构，请按以下步骤推送并将仓库链接填入报告 `code/09_build_report.py` 顶部的 `GITHUB_URL` 后重新运行 `python 09_build_report.py`：

```bash
cd 实验资料
git init
git add .
git commit -m "深度学习课程设计：基于卷积神经网络的水果图像分类"
git branch -M main
git remote add origin https://github.com/<你的用户名>/fruit-classification-cnn.git
git push -u origin main
```

> 说明：`dataset/raw/` 为原始压缩包与解压文件（约 190 MB），`dataset/processed/` 为划分后的数据，可按需保留或加入 `.gitignore`；权重文件 `outputs/models/resnet18_finetune_best.pth` 约 43 MB，低于 GitHub 单文件 100 MB 限制，可直接提交。
