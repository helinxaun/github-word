# -*- coding: utf-8 -*-
"""步骤 9：根据全部实验结果自动生成课程设计报告（基于学校模板填充），并导出 PDF。

流程
----
1. 打开模板：保留封面、任务书、目录与评分表，清理大纲占位段落；
2. 按模板目录的章节结构（一～六 + 参考文献）逐章写入正文、图表与代码；
3. 第一遍导出 PDF → 按标题字号定位每个标题的正文页码 → 回填目录页码；
4. 保存最终 docx 并再次导出 PDF。

输出：实验资料/课程设计报告-基于卷积神经网络的水果分类方法.docx / .pdf
运行：python 09_build_report.py [--no-pdf]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

from config import (BASE_DIR, CODE_DIR, DATASET_DIR, FIG_DIR, RES_DIR, LOG_DIR, MODEL_DIR,
                    CLASS_NAMES, DISPLAY_NAMES, zh_label, NORM_MEAN, NORM_STD)
from models import build_model, profile_model, stage_rows_resnet18
from report_docx import (add_para, add_note, add_heading1, add_heading2, add_heading3, add_bullets,
                         add_caption, add_figure, add_formula, add_table, add_code_block, set_run_font,
                         add_page_number_footer)
from docx_template import (reset_template, finalize_template, toc_titles, set_toc_pages,
                           docx_to_pdf, locate_heading_pages)

ASSIGN_PARENT = BASE_DIR.parent
TEMPLATE = ASSIGN_PARENT / "深度学习-课程设计任务书-261227(2).docx"
OUT_DOCX = BASE_DIR / "课程设计报告-基于卷积神经网络的水果分类方法.docx"
OUT_PDF = OUT_DOCX.with_suffix(".pdf")
ASSETS = CODE_DIR / "assets"


# ===========================================================================
# 结果数据加载
# ===========================================================================
def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _csv(path):
    return pd.read_csv(path)


def load_results():
    D = {}
    D["audit"] = _json(DATASET_DIR / "audit_summary.json")
    D["analysis"] = _json(RES_DIR / "data_analysis.json")
    D["ablation"] = _csv(RES_DIR / "ablation_results.csv")
    D["latency"] = _json(RES_DIR / "latency.json")
    D["cmp"] = _csv(RES_DIR / "model_comparison.csv").set_index("run")
    D["dist"] = _csv(DATASET_DIR / "class_distribution.csv").set_index("class").loc[CLASS_NAMES]
    D["raw_kept"] = _csv(DATASET_DIR / "raw_kept_distribution.csv").set_index("class").loc[CLASS_NAMES]
    D["raw_all"] = _csv(DATASET_DIR / "raw_source_distribution.csv").set_index("class").loc[CLASS_NAMES]

    for key, run in (("r18", "resnet18_finetune"), ("fl", "fruitlenet")):
        cases_path = RES_DIR / f"error_cases_{run}.csv"
        sub = {
            "run": run,
            "hist": _json(RES_DIR / f"history_{run}.json"),
            "metrics": _json(RES_DIR / f"test_metrics_{run}.json"),
            "per_class": _csv(RES_DIR / f"per_class_{run}.csv"),
            "pairs": _csv(RES_DIR / f"confusion_pairs_{run}.csv"),
            "errors": _csv(RES_DIR / f"misclassified_{run}.csv"),
            "cases": _csv(cases_path) if cases_path.exists() else pd.DataFrame(),
        }
        D[key] = sub
    D["cases_r18"] = D["r18"]["cases"]
    D["robust"] = _json(RES_DIR / "robustness_results.json")
    oom_path = RES_DIR / "oom_fallback_summary.json"
    D["oom"] = _json(oom_path) if oom_path.exists() else None
    D["infer_demo"] = _csv(RES_DIR / "inference_demo.csv") if (RES_DIR / "inference_demo.csv").exists() else None
    D["infer_single"] = _csv(RES_DIR / "inference_single_test.csv") if (RES_DIR / "inference_single_test.csv").exists() else None
    D["infer_demo_log"] = (LOG_DIR / "inference_demo.txt").read_text(encoding="utf-8") if (LOG_DIR / "inference_demo.txt").exists() else ""
    D["infer_single_log"] = (LOG_DIR / "inference_single.txt").read_text(encoding="utf-8") if (LOG_DIR / "inference_single.txt").exists() else ""

    # 模型结构剖析（从头构建，不需要权重）
    r18 = build_model({"model": "resnet18", "pretrained": False, "num_classes": 10})
    fl = build_model({"model": "fruitlenet", "pretrained": False, "num_classes": 10})
    rows_r18, summ_r18 = profile_model(r18, (3, 224, 224))
    rows_fl, summ_fl = profile_model(fl, (3, 224, 224))
    D["prof_r18"] = {"rows": rows_r18, "stage": stage_rows_resnet18(rows_r18), "summ": summ_r18}
    D["prof_fl"] = {"rows": rows_fl, "summ": summ_fl}
    return D


def pct(x, nd=2):
    return f"{x * 100:.{nd}f}%"


def num(x, nd=0):
    if nd == 0:
        return f"{int(round(x)):,}"
    return f"{x:,.{nd}f}"


def m_macs(macs):
    return f"{macs / 1e6:.2f} M"


# ===========================================================================
# 一、课程设计概述
# ===========================================================================
def ch1(doc, D):
    add_heading1(doc, "一、 课程设计概述")
    add_heading2(doc, "1.1 设计背景与意义")
    add_para(doc, "水果分拣、果蔬品质检测和智能零售结算都依赖快速、可靠的果实类别识别。在水果产后处理线上，不同种类的水果需要被分拣到不同等级或不同包装通道；在智能零售场景中，电子秤或收银终端需要自动识别顾客放上秤台的果蔬种类并匹配单价；在品质检测环节，类别识别也是判断成熟度、缺陷与等级的前提。传统做法主要依靠人工目检，存在效率低、主观性强、易疲劳、人工成本高且难以标准化等问题，在大批量连续作业时尤其难以保证一致性。")
    add_para(doc, "在计算机视觉方法中，早期研究多依赖手工设计的颜色、纹理、形状特征（如颜色直方图、GLCM 纹理、Hu 矩、HOG 等）配合支持向量机或 K 近邻等分类器。这类方法虽然可解释、计算量小，但特征设计高度依赖经验，对光照变化、复杂背景、拍摄角度和果实姿态变化十分敏感，泛化能力有限。卷积神经网络（Convolutional Neural Network, CNN）通过卷积核在图像上滑动提取局部特征，并经多层堆叠由浅入深地组合成边缘、纹理、部件乃至整体形状等层次化表示，同时借助权值共享、局部连接和池化降采样获得平移近似不变性与更少的参数，因而在自然图像分类任务上显著优于手工特征方法[2][3]。")
    add_para(doc, "然而，水果图像分类并非简单的标准数据集分类问题：同一类水果存在整果、切面、果盘、果树挂果、白底商品图、插画等多种表现形式，不同类别之间又可能在颜色（橙子与芒果、苹果与樱桃）、形状或切片纹理上高度相似，同时还存在背景杂乱、文字水印、目标偏小等干扰。因此，本课程设计以“基于卷积神经网络的水果图像分类”为主题，围绕一个公开的 10 类水果图像数据集，完成从数据获取与审计、数据划分与增强、轻量卷积网络与深层残差网络设计、模型训练与调优、测试评估与误差分析到推理程序开发的完整小型深度学习项目。通过对比自行搭建的 LeNet-5 风格小型网络与基于 ImageNet 预训练权重的自实现 ResNet-18，分析两类模型在准确率、参数量、计算量与推理速度上的差异，理解迁移学习在小样本图像分类任务中的作用与边界，形成可复现的代码与规范化的课程设计报告。")

    add_heading2(doc, "1.2 需求分析")
    add_para(doc, "**（1）功能需求。** 按照任务书，系统需要具备以下功能：① 数据集构建与读取：完成水果图像的加载、质量审计、去重、6∶2∶2 分层划分与类别映射文件生成，形成规范的数据目录；② 数据分析：统计各类别样本数量与图像尺寸，绘制类别分布图与尺寸分布图，识别类别不平衡、尺寸不一等问题；③ 预处理与增强：统一缩放、中心裁剪与归一化，训练集叠加随机裁剪、水平翻转、颜色抖动、旋转等增强，验证/测试/推理只做确定性预处理；④ 模型设计：至少实现两种卷积神经网络——一个自行搭建、包含 2～3 个卷积池化块的小型网络，以及一个自实现的深层网络（ResNet），给出逐层维度变化表并统计参数量与计算量；⑤ 模型训练：以交叉熵损失为目标，采用 AdamW/带动量 SGD 等优化器，配合学习率衰减、权重衰减、批归一化与 Dropout，逐轮记录训练/验证损失与准确率，保存验证集最优权重；⑥ 评估与误差分析：计算总体准确率、各类别精确率/召回率/F1、混淆矩阵与错误率最高的类别组合，给出不少于 5 个典型误判样本并分析原因；⑦ 可视化：不少于 4 类图表（本设计实际给出 18 幅图）；⑧ 调优：完成学习率、批大小、优化器、正则化方式、数据增强与预训练权重等对照实验，依据验证集选型；⑨ 推理程序：支持单张图片或整个文件夹，输出类别、置信度与前 3 个候选类别并可保存 CSV；⑩ 报告撰写：形成包含数据集说明、网络结构、训练策略、实验结果、误差分析、可视化、总结与改进方向的规范化报告。")
    add_para(doc, "**（2）性能需求。** ① 准确率：在测试集（不参与训练与调参）上，深层迁移学习模型的 Top-1 准确率目标不低于 90%，小型基线模型应明显低于深层模型但显著优于随机猜测（随机猜测为 10%）；② 效率：全部训练须在单张显卡上、总时长 4 小时以内完成，主模型单次训练控制在 10 分钟以内，单张图片端到端推理时延不超过 100 ms；③ 可复现性：固定随机种子（42），记录 Python、PyTorch、CUDA 版本并提供依赖清单，他人按 README 步骤可复现主要结果；④ 规范性：图表须有编号、标题、坐标轴名称与单位，结论须由实验数据支撑。")
    add_para(doc, "**（3）约束条件。** ① 硬件约束：仅有 1 张 6 GB 显存的 NVIDIA GeForce RTX 4050 Laptop GPU，需通过混合精度、合理的批大小与早停控制显存与训练时间；② 数据约束：只能使用公开数据集，须遵守数据许可协议并保证来源、标注与划分可追溯，测试集数据不得参与训练与调参；③ 方法约束：禁止直接调用 torchvision.models、timm.create_model() 等高层接口实例化完整预训练主干网络，网络各层须自行定义，仅允许加载官方预训练权重进行微调；④ 组织约束：以 3 人小组协作完成，代码须整理为可上传 GitHub 的仓库结构并在报告中给出仓库链接；⑤ 健壮性约束：对图像损坏、尺寸不一致、类别目录缺失、显存不足、权重路径错误等情况给出明确提示或降级处理，程序不得直接崩溃退出。")

    add_heading2(doc, "1.3 总体目标与技术路线")
    add_para(doc, "本设计的总体目标是：构建一套端到端、可复现的水果图像分类系统，在公开的 10 类水果数据集上完成数据审计与规范化划分，分别训练自行搭建的小型卷积网络 FruitLeNet 与自实现并结合 ImageNet 预训练权重的深层残差网络 ResNet-18，通过系统的对照实验确定最优配置，并在独立测试集上给出完整的性能评估、误差分析与可视化结果，最终提供可直接使用的单张/批量推理程序。")
    add_para(doc, "技术路线如图 1 所示：首先从 Kaggle 获取公开数据集并进行质量审计、去重与 6∶2∶2 分层划分；随后统一执行 Resize→CenterCrop→Normalize 的确定性预处理，训练集额外施加随机裁剪、水平翻转、旋转与颜色抖动；在此基础上并行搭建基线模型 FruitLeNet 与深层模型 ResNet-18（加载官方预训练权重微调），以交叉熵加标签平滑为目标、AdamW 优化器配合余弦退火学习率与早停策略完成训练，并保存验证集最优权重；接着围绕学习率、批大小、优化器、正则化、数据增强以及预训练/冻结策略开展对照实验；在测试集上计算准确率、精确率、召回率、F1、混淆矩阵、误差样本与置信度分布；最终封装推理程序并通过健壮性测试，整理形成报告与提交材料。")
    add_figure(doc, FIG_DIR / "fig01_tech_route.png", "图 1  基于卷积神经网络的水果图像分类技术路线", width_in=5.7)
    add_para(doc, "实现框架与硬件：全部代码基于 Python 3.12.10 与 PyTorch 2.9.1（CUDA 12.8）、torchvision 0.24.1 编写，在 Windows 11 平台上使用 NVIDIA GeForce RTX 4050 Laptop GPU（6 GB 显存）训练。模型评价指标包括：测试集 Top-1/Top-3 准确率、交叉熵损失、宏平均与加权平均的精确率（Precision）/召回率（Recall）/F1 值、混淆矩阵、参数量、乘加运算量（MACs/FLOPs）、训练耗时与推理时延。")


# ===========================================================================
# 二、数据集构建与预处理
# ===========================================================================
def ch2(doc, D):
    A = D["audit"]
    an = D["analysis"]
    dist = D["dist"]
    add_heading1(doc, "二、 数据集构建与预处理")
    add_heading2(doc, "2.1 数据集来源与类别说明")
    add_para(doc, f"本设计采用 Kaggle 平台公开的 “Fruit Classification (10 Class)” 水果图像分类数据集[13]（来源链接：https://www.kaggle.com/datasets/karimabdulnabi/fruit-classification10-class，许可协议为 CC0: Public Domain，可自由使用、修改与再分发，仅需遵守平台条款）。数据集由作者从网络收集整理，包含苹果、牛油果、香蕉、樱桃、猕猴桃、芒果、橙子、菠萝、草莓、西瓜共 10 类水果的真实照片，图像分辨率不统一、背景与拍摄条件多样，既包含果园挂果、果盘摆拍、切片特写，也包含白底商品图、带文字水印的图片以及少量插画风格图像，能够较好地反映真实场景中水果图像的类内差异。原始压缩包 fruit10.zip 的 SHA-256 校验值为 a926c79095764086eadccd2a27c0c9e06d554a34260eb6b8a23c751373701a45，解压后分为 train（2301 张）、test（1025 张）两个已标注子目录和一个无标签的 predict 目录（48 张，本设计仅用作推理演示输入，不参与任何训练与评估）。")
    add_para(doc, f"原始数据的类别文件夹命名存在明显不规范之处：train 与 test 中同类别的文件夹大小写不一致（如 Apple 与 apple、Banana 与 banana），且 “pineapple”“strawberry” 分别被误拼为 “pinenapple”“stawberries”“strawberries”。为保证标签可追溯、避免同一类别被拆成多个类，本设计在 config.py 中建立了原始文件夹名到规范类别名的映射（表 1），由脚本自动校验并转换；规范后的 10 个类别按英文字母序编号 0～9，写入 dataset/class_mapping.json（同时记录中文名称，供图表与报告展示）。")

    raw = D["raw_all"]
    kept_raw = D["raw_kept"]
    rows = []
    for c in CLASS_NAMES:
        aliases = sorted(set(k for k in A["raw_folder_names"] if
                             {"apple": "apple", "avocado": "avocado", "banana": "banana", "cherry": "cherry",
                              "kiwi": "kiwi", "mango": "mango", "orange": "orange", "pinenapple": "pineapple",
                              "pineapple": "pineapple", "stawberries": "strawberry", "strawberries": "strawberry",
                              "watermelon": "watermelon"}[k.lower()] == c))
        rows.append([f"{DISPLAY_NAMES[c]}（{c}）", "、".join(aliases), int(raw.loc[c, "total"]),
                     int(kept_raw.loc[c].sum()), int(dist.loc[c, "train"]), int(dist.loc[c, "val"]),
                     int(dist.loc[c, "test"]), int(dist.loc[c, "total"])])
    rows.append(["**合计**", "—", f"**{int(raw['total'].sum()):,}**", f"**{int(kept_raw.sum().sum()):,}**",
                 f"**{int(dist['train'].sum()):,}**", f"**{int(dist['val'].sum()):,}**",
                 f"**{int(dist['test'].sum()):,}**", f"**{int(dist['total'].sum()):,}**"])
    add_caption(doc, "表 1  类别名称规范化映射与各类别样本数量（原始 → 去重保留 → 6∶2∶2 划分）", keep_with_next=True)
    add_table(doc, ["类别（中文/英文）", "原始文件夹名", "原始\n张数", "去重后\n保留", "训练集", "验证集", "测试集", "合计"],
              rows, col_widths=[1.20, 1.18, 0.55, 0.62, 0.58, 0.58, 0.58, 0.58],
              col_align=["left", "left", "center", "center", "center", "center", "center", "center"],
              font_size=8.8, header_font_size=8.8, bold_rows=[len(rows) - 1])
    add_note(doc, "注：原始张数为扫描到的全部文件数（含重复图像与 1 张 1×1 异常图）；去重后保留 = 训练集+验证集+测试集。")
    add_figure(doc, FIG_DIR / "fig02_class_samples.png", "图 2  各类别典型样本示例（训练集等间隔抽取，每类 5 张）", width_in=4.9)

    add_heading2(doc, "2.2 数据划分与类别分布统计")
    add_para(doc, f"**（1）原始数据质量审计。** 01_prepare_data.py 对 {A['total_scanned']} 张原始图像逐张完整解码并记录格式、色彩模式与宽高：全部图像均可正常解码，未发现文件损坏；发现 1 张尺寸异常样本（train/orange/img_2731.jpeg，仅 1×1 像素、调色板模式），予以剔除；另有 26 张调色板模式（P）图像与 2 张极端长宽比图像（453×111、450×112），它们在导出阶段统一转换为 RGB 三通道 JPEG（质量 95）；原始图像共出现 {A['size_stats_raw']['distinct_sizes']} 种不同尺寸，宽度 {an['size_stats']['width']['min']}～{an['size_stats']['width']['max']} 像素（中位数 {int(an['size_stats']['width']['median'])}），高度 {an['size_stats']['height']['min']}～{an['size_stats']['height']['max']} 像素（中位数 {int(an['size_stats']['height']['median'])}），常见尺寸为 275×183（{an['size_stats']['top5_sizes'][0][1]} 张）、225×225（{an['size_stats']['top5_sizes'][1][1]} 张）等，尺寸极不统一，因此必须在预处理阶段统一缩放与裁剪。图像尺寸分布如图 3 所示。")
    add_figure(doc, FIG_DIR / "fig04_image_size_distribution.png", "图 3  原始图像尺寸分布（(a) 宽×高散点图；(b) 短边长度直方图）", width_in=5.7)

    add_para(doc, f"**（2）重复图像检测与去重。** 数据集由网络收集，同一张图片经重新压缩、缩放或裁剪后以不同文件名重复出现的情况较多，且原发布者已把部分重复图分到了 train 与 test 两个目录中；若不处理，重复图可能同时出现在训练集与测试集，造成评估泄漏。本设计采用“精确重复 + 多线索近重复”的两级去重策略：先用文件 MD5 判定精确重复；对非 MD5 相同的图像，计算 64 位差值感知哈希（dHash）汉明距离、16×16 彩色缩略图均方根误差（RMSE）以及 HSV 颜色直方图交集三项指标，联合判定近重复。")
    add_para(doc, f"之所以不单独使用 dHash，是因为数据集中存在大量白底商品图：不同水果在纯白背景上的亮度结构高度相似，仅靠灰度感知哈希会产生大量碰撞。实测 dHash 距离 ≤ 4 的图像对共 390 对，其中仅有 201 对确为同源图像；其余 189 对经缩略图 RMSE（均 ≥ 26）与颜色直方图检验均为不同图像，且跨类别误判达 95 对。因此最终规则确定为：① dHash ≤ 4 且 RMSE < 25 且颜色直方图交集 ≥ 0.75；② dHash ≤ 4 且 RMSE < 40 且直方图交集 ≥ 0.85（同源但裁剪位移较大的强一致对）；③ RMSE < 6 且直方图交集 ≥ 0.90（不依赖 dHash 的强一致对）。经人工目视核对，判定的近重复对均为同一张图片的不同副本。据此共发现 {A['duplicate_groups_total']} 个重复组（{A['duplicate_group_size_hist'].get('2', 0)} 组 2 张、{A['duplicate_group_size_hist'].get('3', 0)} 组 3 张、{A['duplicate_group_size_hist'].get('4', 0)} 组 4 张），其中 MD5 精确重复对 {A['exact_dup_pairs']} 对、近重复对 {A['near_dup_pairs_non_md5']} 对；每组仅保留分辨率最高的一张，共删除重复图像 {A['removed_duplicate']} 张（精确重复 {A['removed_duplicate_exact']} 张、近重复 {A['removed_duplicate_near']} 张）。未发现同一重复组跨越不同类别的情况（跨类冲突 {A['removed_cross_class_conflict']} 组），说明原数据不存在明显的重复错标。去重示例见图 4（第 1 行为 MD5 完全一致的精确重复，其余为不同灰度/颜色线索组合判定的近重复）。")
    add_figure(doc, FIG_DIR / "fig05_duplicate_examples.png", "图 4  重复图像检测与去重示例（左：保留样本；右：删除的副本）", width_in=4.6)

    add_para(doc, f"**（3）6∶2∶2 分层划分。** 去重后保留 {A['kept_total']} 张有效图像。为同时保证各集合类别比例一致与划分可复现，采用按类别分层的随机划分：固定随机种子 42，对每个类别的保留样本用 NumPy 默认随机数生成器打乱后，按 6∶2∶2 的比例依次分入训练集、验证集、测试集，导出为 dataset/processed/{{train,val,test}}/<类别>/ 目录结构下的 RGB JPEG 文件，并在 split_manifest.csv 中记录每个新文件对应的原始路径、MD5、dHash、尺寸与所属集合，保证划分过程完全可追溯。划分结果为：训练集 {A['split_sizes']['train']} 张、验证集 {A['split_sizes']['val']} 张、测试集 {A['split_sizes']['test']} 张。划分完成后再次对全部 {A['kept_total']} 张导出图像两两计算 MD5 与近重复特征，跨集合 MD5 重复 {A['post_split_check']['cross_split_md5_pairs']} 对、跨集合近重复 {A['post_split_check']['cross_split_near_dup_pairs']} 对、集合内部残余近重复 {A['post_split_check']['within_split_near_dup_pairs']} 对，确认同一原始图像及其副本不会跨集合出现；同时数据集中不含人工增强副本，增强仅在训练时在线随机生成，从源头杜绝“增强副本跨集合”问题。")
    rows2 = []
    for c in CLASS_NAMES:
        rows2.append([zh_label(c), int(dist.loc[c, "train"]), int(dist.loc[c, "val"]), int(dist.loc[c, "test"]),
                      int(dist.loc[c, "total"]), pct(dist.loc[c, "train"] / dist.loc[c, "total"], 1),
                      pct(dist.loc[c, "val"] / dist.loc[c, "total"], 1), pct(dist.loc[c, "test"] / dist.loc[c, "total"], 1)])
    rows2.append(["**合计**", f"**{int(dist['train'].sum()):,}**", f"**{int(dist['val'].sum()):,}**",
                  f"**{int(dist['test'].sum()):,}**", f"**{int(dist['total'].sum()):,}**", "**60.0%**", "**20.0%**", "**20.0%**"])
    add_caption(doc, "表 2  6∶2∶2 分层划分后各集合的样本数量", keep_with_next=True)
    add_table(doc, ["类别", "训练集", "验证集", "测试集", "合计", "训练占比", "验证占比", "测试占比"], rows2,
              col_widths=[1.35, 0.68, 0.68, 0.68, 0.68, 0.78, 0.78, 0.78],
              col_align=["left"] + ["center"] * 7, font_size=9.2, header_font_size=9.2,
              bold_rows=[len(rows2) - 1])
    add_para(doc, f"划分后各类别样本分布如图 5 所示。可以看出数据存在**轻度类别不平衡**：样本最多的猕猴桃（335 张）与最少的菠萝（256 张）之比约为 {an['class_distribution']['imbalance_ratio']:.2f}∶1，苹果（260 张）也相对偏少，这与去重阶段苹果、菠萝类内重复图像较多有关；但每类样本量均在 256 张以上，满足“每类不少于 100 张”的要求。由于不平衡程度较轻（最大/最小 < 1.5），本设计未采用重采样或类别加权，而是在评估阶段重点关注少数类的召回率与 F1 值；后续改进方向中再讨论平衡采样与代价敏感损失的进一步措施。")
    add_figure(doc, FIG_DIR / "fig03_class_distribution.png", "图 5  划分后各类别在训练集、验证集与测试集中的样本分布", width_in=5.7)

    # 表 3 审计汇总
    t3 = [
        ["文件可解码性", "3326 张全部可正常解码", "无损坏文件，无需处理", "0 张剔除"],
        ["尺寸异常（任一边 < 32 px）", "1 张（1×1 像素，调色板模式）", "剔除并在审计表中记录原因", "剔除 1 张"],
        ["色彩模式 / 格式不统一", "26 张调色板模式（P）；含 PNG 25 张、GIF 1 张", "统一转换为 RGB 三通道 JPEG（质量 95）", "3131 张规范化"],
        ["极端长宽比（> 4 或 < 1/4）", "2 张（453×111、450×112）", "保留；由 Resize+CenterCrop/RandomCrop 统一处理", "保留并记录"],
        ["精确重复（MD5 相同）", f"{A['exact_dup_pairs']} 对，涉及多个重复组", "每组保留 1 张（优先高分辨率）", f"删除 {A['removed_duplicate_exact']} 张"],
        ["近重复（重压缩/缩放/裁剪副本）", f"{A['near_dup_pairs_non_md5']} 对（dHash+RMSE+直方图联合判定）", "每组保留 1 张，删除副本", f"删除 {A['removed_duplicate_near']} 张"],
        ["跨类别重复 / 疑似错标", f"{A['removed_cross_class_conflict']} 组", "多数类原则兜底（本次未触发）", "无需处理"],
        ["图像尺寸不一致", f"{A['size_stats_raw']['distinct_sizes']} 种尺寸（宽 139～453、高 111～363 px）", "统一 Resize 256 → CenterCrop 224", "全部统一为 3×224×224"],
        ["类别不平衡", "最多 335 张（kiwi）/ 最少 256 张（pineapple），比值 1.31", "不重采样，评估时关注少数类指标", "保留全部有效样本"],
        ["划分泄漏风险", "原始 train/test 目录间存在重复图", "先去重后重新 6∶2∶2 分层划分并复检", "跨集合重复 0 对"],
    ]
    add_caption(doc, "表 3  数据质量审计与处理结果汇总", keep_with_next=True)
    add_table(doc, ["检查项", "发现的问题", "处理方式", "处理结果"], t3,
              col_widths=[1.42, 1.75, 1.75, 0.95], col_align=["left", "left", "left", "center"],
              font_size=8.4, header_font_size=8.8)

    add_heading2(doc, "2.3 Dataset 与 DataLoader 实现")
    add_para(doc, "处理后的数据集采用 ``dataset/processed/{train,val,test}/<类别名>/*.jpg`` 的规范目录组织，类别名称与 dataset/class_mapping.json 中固定的 classes 列表一一对应（apple、avocado、banana、cherry、kiwi、mango、orange、pineapple、strawberry、watermelon，索引 0～9）。数据加载模块 data_utils.py 中的 FruitDataset 继承自 torch.utils.data.Dataset：初始化时根据映射文件的类别顺序遍历每个类别目录，生成 (图像路径, 标签索引) 列表；标签索引由映射文件的固定顺序决定而不是由目录遍历顺序决定，从而避免不同操作系统下文件名排序差异导致标签错位。__getitem__ 读取图像、转换为 RGB 并通过 transform 输出 [3, image_size, image_size] 的张量与整型标签，评估模式下还额外返回相对路径以便定位误判样本。")
    add_para(doc, "为保证可读性与健壮性，FruitDataset 在构建时会校验数据目录：若某个类别文件夹缺失则抛出 FileNotFoundError 并列出缺失的类别名；若某类别目录为空则抛出 RuntimeError；若出现映射文件之外的多余文件夹则给出警告并忽略。单张图像解码失败时不会中断训练，而是发出警告并用标准化后的全零张量（相当于均值灰色占位图）代替，标签保持不变，使个别损坏图像不影响整体训练流程。")
    add_para(doc, "DataLoader 的配置如下：批大小由配置文件的 batch_size 指定（主实验为 32），训练集 shuffle=True 且使用固定种子的 torch.Generator 保证每轮打乱顺序可复现，验证集与测试集 shuffle=False 保持固定顺序；num_workers=4 并启用 persistent_workers 与 pin_memory 以加快数据加载；通过 worker_init_fn 依据 PyTorch 分配的初始种子为每个 worker 设置 NumPy 与 Python 随机种子，避免多进程下的随机增强不可复现。训练脚本还从训练加载器中取出一个批次，校验张量形状、数据类型、数值范围与标签范围，确认数据管道无误。")
    add_para(doc, "为保证训练、验证与推理使用完全一致的预处理流程，data_utils.py 中只定义了一份确定性预处理函数 build_eval_transform（Resize→CenterCrop→ToTensor→Normalize），验证集、测试集与推理程序都直接调用它；训练集预处理 build_train_transform 仅在相同的 Resize 与 Normalize 基础上改变裁剪方式并叠加随机增强。推理程序不硬编码任何预处理参数，而是从模型检查点中读取 class_names、image_size、resize_size 与归一化均值/标准差后再调用同一函数，从机制上杜绝“训练与推理预处理不一致”。")

    add_heading2(doc, "2.4 数据增强与确定性预处理")
    add_para(doc, "所有集合的统一预处理为：先把图像短边等比缩放到 256 像素（双三次插值），再裁剪出 224×224 的中心区域，最后按 ImageNet 统计量（均值 [0.485, 0.456, 0.406]，标准差 [0.229, 0.224, 0.225]）逐通道标准化为张量。选择 224×224 是因为 ResNet-18 在该尺寸下特征图大小合适、与本数据集常见的 225×225、275×183 等分辨率接近，同时预训练权重的感受野与统计量也是在 224 左右分辨率下学习的；先缩放到 256 再裁剪，既保留了平移余量，又避免直接拉伸造成的长宽比畸变。")
    add_para(doc, "训练集在统一预处理的基础上增加了四类在线随机增强，具体参数与作用如表 4 所示。其中随机裁剪（RandomCrop 224，输出尺寸与中心裁剪一致，位置在 256×256 区域内随机）等价于平移增强，使模型不依赖果实在画面中的固定位置；随机水平翻转（p=0.5）适应左右拍摄角度差异；随机旋转（±15°，旋转后空白角以数据集均值颜色填充）模拟俯拍角度变化；颜色抖动（亮度、对比度、饱和度各 ±0.3，色调 ±0.03）模拟光照强弱、白平衡与成熟度色差。色调抖动幅度取得较为保守，原因是水果分类高度依赖颜色，过大的色调偏移可能把橙色误变为红色、把绿色误变为黄色，反而破坏类别语义。验证集、测试集与推理阶段不做任何随机变换，只使用确定性预处理，保证评估与预测结果的客观性与可重复性。")
    rows4 = [
        ["Resize（短边→256，双三次）", "✓", "✓", "✓", "统一尺度，保持长宽比"],
        ["CenterCrop 224×224", "—", "✓", "✓", "确定性裁剪出网络输入"],
        ["RandomCrop 224×224（位置随机）", "✓（替代中心裁剪）", "—", "—", "平移增强，模拟果实位置变化"],
        ["RandomHorizontalFlip（p=0.5）", "✓", "—", "—", "左右角度/摆放方向增强"],
        ["RandomRotation（±15°，均值色填充）", "✓", "—", "—", "俯拍角度与姿态增强"],
        ["ColorJitter（亮度/对比度/饱和度 0.3，色调 0.03）", "✓", "—", "—", "光照、色温与成熟度色差增强"],
        ["ToTensor + Normalize（ImageNet 均值/标准差）", "✓", "✓", "✓", "转为张量并标准化，加速收敛"],
    ]
    add_caption(doc, "表 4  训练集与验证/测试/推理阶段预处理流程对比", keep_with_next=True)
    add_table(doc, ["预处理 / 增强操作", "训练集", "验证集/测试集", "推理", "作用说明"], rows4,
              col_widths=[2.15, 1.00, 0.82, 0.50, 1.45],
              col_align=["left", "center", "center", "center", "left"], font_size=8.6, header_font_size=8.8)
    add_para(doc, "图 6 给出了同一张原图经确定性预处理与 4 次随机完整增强后的效果对比：确定性预处理将原图缩放并中心裁剪为 224×224 的规范输入；随机增强序列每次产生不同的平移、旋转角度与亮度/色彩变化，但水果的主体语义保持不变，从而在不增加额外样本文件的前提下扩充了训练分布、提升了模型对拍摄条件变化的鲁棒性。")
    add_figure(doc, FIG_DIR / "fig06_preprocess_augmentation.png", "图 6  预处理与数据增强效果对比（同一原图的确定性预处理与 4 次随机增强）", width_in=5.0)


# ===========================================================================
# 三、卷积神经网络模型设计
# ===========================================================================
def ch3(doc, D):
    fl = D["fl"]
    r18 = D["r18"]
    prof_fl, prof_r18 = D["prof_fl"], D["prof_r18"]
    add_heading1(doc, "三、 卷积神经网络模型设计")
    add_heading2(doc, "3.1 卷积、池化与感受野分析")
    add_para(doc, "卷积层通过卷积核在输入特征图上滑动并做加权求和来提取局部特征，其输出特征图的空间尺寸由输入尺寸、卷积核大小 k、步长 s、填充 p 按式（1）计算；感受野（Receptive Field）表示输出特征图上一个单元对应到原始输入图像上的区域大小，按式（2）逐层递推，其中 r 为感受野边长、j 为相邻输出单元在输入上对应的步长（初始 r = 1，j = 1）。池化层（本设计均为 2×2、步长 2 的最大池化）本身不引入参数，其作用有三：将特征图边长减半以降低后续计算量；扩大感受野（步长翻倍使后续每一层相对输入的感受野成倍增长）；提供局部平移不变性并保留最显著的响应。")
    add_formula(doc, ASSETS / "formula_rf.png", width_in=4.75)
    add_note(doc, "式（1）（2）  卷积输出尺寸与感受野递推公式（k 为卷积核边长，p 为填充，s 为步长）", align="center")
    add_para(doc, "以基线 FruitLeNet 为例：block1 的 5×5 卷积（s=1，p=2）输出仍为 224×224，感受野 r=1+(5−1)×1=5，j=1；随后 2×2 最大池化将尺寸降为 112×112，r=5+(2−1)×1=6，j=2；block2 的 5×5 卷积输出 112×112，r=6+(5−1)×2=14；第二次池化后尺寸 56×56，r=16，j=4；block3 的 3×3 卷积输出 56×56，r=16+(3−1)×4=24；第三次池化后尺寸 28×28，r=28，j=8；最后 4×4 自适应平均池化相当于核 7×7、步长 7 的池化，把 28×28 压缩为 4×4，r=28+(7−1)×8=76，即每个输出单元的感受野为 76×76 像素。表 5 给出了 FruitLeNet 从输入到输出的逐层维度、参数量、乘加运算量（MACs）与感受野；表 6 以阶段为单位汇总了 ResNet-18 的同类信息（完整逐层数据见 outputs/results/model_profile_resnet18_finetune.json）。")
    add_para(doc, "需要说明的是，表中 MACs 仅统计卷积层与全连接层的乘加次数（BatchNorm、池化与激活函数不计入，这也是 thop 等常用工具的口径），1 次乘加约等于 2 次浮点运算，故 FLOPs ≈ 2×MACs。")

    # 表 5 FruitLeNet 逐层表
    keep_types = {"Conv2d", "BatchNorm2d", "MaxPool2d", "AdaptiveAvgPool2d", "Linear"}
    rows5 = []
    for r in prof_fl["rows"]:
        if r["type"] not in keep_types:
            continue
        cfg_txt = r["config"]
        if r["type"] == "Conv2d":
            cfg_txt += " + ReLU"
        name = r["name"].replace("classifier.", "classifier.")
        rows5.append([str(len(rows5) + 1), name, r["type"].replace("AdaptiveAvgPool2d", "AdaptiveAvgPool")
                      .replace("BatchNorm2d", "BatchNorm"), cfg_txt, r["in"], r["out"],
                      f"{r['params']:,}", f"{r['macs'] / 1e6:.2f} M" if r["macs"] >= 1e5 else (f"{r['macs']:,}" if r["macs"] else "0"),
                      str(r["rf"])])
    s_fl = prof_fl["summ"]
    rows5.append(["**合计**", "—", "—", "Conv×3 + FC×2（另含 BN×3、MaxPool×3、Dropout×2）", "3×224×224", "10",
                  f"**{s_fl['total_params']:,}**", f"**{s_fl['macs_m']:.2f} M**", f"**{s_fl['final_rf']}**"])
    add_caption(doc, "表 5  FruitLeNet 逐层结构、输入/输出尺寸、参数量、MACs 与感受野（输入 3×224×224）", keep_with_next=True)
    add_table(doc, ["序号", "层名称", "类型", "配置参数", "输入尺寸", "输出尺寸", "参数量", "MACs", "感受野"], rows5,
              col_widths=[0.36, 0.86, 0.72, 1.72, 0.62, 0.62, 0.52, 0.48, 0.38],
              col_align=["center", "left", "center", "left", "center", "center", "right", "right", "center"],
              font_size=7.2, header_font_size=7.6, bold_rows=[len(rows5) - 1])
    add_note(doc, f"注：第 1～9 行为 block1～block3 中的卷积、批归一化与最大池化（ReLU 不改变尺寸与参数量，已并入卷积行说明）；第 10～12 行为 4×4 自适应平均池化与两层全连接；分类头中的 Dropout 与 Flatten 无参数未单列。总参数 {s_fl['total_params']:,}，其中分类头 {384 if False else 527114:,} 个（占 {527114 / s_fl['total_params'] * 100:.1f}%）。")

    # 表 6 ResNet-18 阶段表
    rows6 = []
    for r in prof_r18["stage"]:
        if r["name"] == "relu":
            continue
        cfg_txt = r["config"]
        if r["name"] == "conv1":
            cfg_txt += " + ReLU"
        mac_txt = f"{r['macs'] / 1e6:.2f} M" if r["macs"] >= 1e5 else (f"{r['macs']:,}" if r["macs"] else "0")
        rows6.append([str(len(rows6) + 1), r["name"], r["type"], cfg_txt, r["in"], r["out"],
                      f"{r['params']:,}", mac_txt, str(r["rf"])])
    s_r18 = prof_r18["summ"]
    rows6.append(["**合计**", "—", "—", "8×BasicBlock（16 个 3×3 卷积）+ Stem 卷积 + FC×1", "3×224×224", "10",
                  f"**{s_r18['total_params']:,}**", f"**{s_r18['macs_m']:.2f} M**", f"**{s_r18['final_rf']}**"])
    add_caption(doc, "表 6  ResNet-18 各阶段输入/输出尺寸、参数量、MACs 与感受野（输入 3×224×224）", keep_with_next=True)
    add_table(doc, ["序号", "阶段", "类型", "配置参数", "输入尺寸", "输出尺寸", "参数量", "MACs", "感受野"], rows6,
              col_widths=[0.36, 0.56, 0.82, 2.10, 0.62, 0.62, 0.62, 0.50, 0.38],
              col_align=["center", "left", "center", "left", "center", "center", "right", "right", "center"],
              font_size=7.2, header_font_size=7.6, bold_rows=[len(rows6) - 1])
    add_note(doc, "注：layer1～layer4 每阶段含 2 个 BasicBlock（每个 2 个 3×3 卷积 + BatchNorm），参数量与 MACs 为该阶段合计值；layer2～4 首块含 1×1 卷积投影捷径（已计入）。全连接层 512→10 替代了原 1000 类分类头（原头 513,000 个参数）。")

    add_heading2(doc, "3.2 基线模型（LeNet-5 风格小型 CNN）")
    add_para(doc, "LeNet-5[1] 是最经典的卷积神经网络，由 2 个卷积-池化块和 3 层全连接组成，最初用于 32×32 的手写数字识别。直接照搬 LeNet-5 处理 224×224 的彩色水果图像存在两个问题：输入尺寸扩大 7 倍后，若仍用两层卷积加大尺寸全连接，参数会急剧膨胀且特征提取层次不足；同时 LeNet-5 没有批归一化与 Dropout，训练不稳定、易过拟合。因此本设计按“保留 LeNet-5 的 5×5 卷积 + 池化降采样 + 全连接分类思想，适配 224×224 彩色输入与 10 类任务”的原则搭建了基线网络 FruitLeNet，如图 7 所示。")
    add_para(doc, "FruitLeNet 包含 3 个“卷积—批归一化—ReLU—最大池化”块：block1 为 Conv 5×5、32 通道、s=1、p=2 与 2×2 最大池化，输出 32×112×112；block2 为 Conv 5×5、64 通道、s=1、p=2 与 2×2 最大池化，输出 64×56×56；block3 为 Conv 3×3、128 通道、s=1、p=1 与 2×2 最大池化，输出 128×28×28。卷积部分之后先用 4×4 自适应平均池化把 28×28 特征图压缩为 128×4×4 再展平为 2048 维向量，随后经 Dropout（主实验 p=0.15，初始配置为 0.3）、全连接 2048→256、ReLU、Dropout（同 p）、全连接 256→10 得到类别得分，最后经 Softmax 输出概率。所有卷积层设置 bias=False（偏置由随后的 BatchNorm 的 β 承担），卷积核采用 Kaiming 正态初始化，全连接层采用小的正态初始化。")
    add_figure(doc, FIG_DIR / "fig07_fruitlenet_structure.png", "图 7  FruitLeNet 基线网络结构示意图", width_in=5.7)
    h_fl = fl["hist"]
    add_para(doc, f"FruitLeNet 总参数量为 {s_fl['total_params']:,} 个，计算量为 {s_fl['macs_m']:.2f} M MACs（约 {s_fl['flops_g']:.2f} GFLOPs），最终感受野 {s_fl['final_rf']}×{s_fl['final_rf']} 像素，已能覆盖整幅 224×224 输入的主要区域。参数分布上，3 个卷积块合计仅约 12.8 万个参数，而分类头（2048→256 与 256→10 两层全连接）占约 52.7 万个参数（80.5%），因此训练时对分类头施加了 Dropout 与权重衰减加以约束（初始 Dropout 取 0.3，预实验发现对 0.65 M 的小网络正则过强、训练准确率明显低于验证准确率，主实验调整为 0.15）。选择这一规模的理由是：一方面它满足任务书“包含 2～3 个卷积池化块”的 LeNet-5 风格要求，且在参数量（< 1 M）与多层特征提取能力之间取得平衡；另一方面它足够轻量，可在 CPU 或低显存显卡上快速从头训练，适合作为与深层迁移学习模型对比的基线。在 {h_fl['config']['epochs']} 轮训练预算下（实际训练 {h_fl['epochs_run']} 轮，早停耐心 {h_fl['config']['early_stopping_patience']}），基线模型在验证集上的最佳准确率为 {pct(h_fl['best']['val_acc'])}（第 {h_fl['best']['epoch']} 轮），整次训练耗时约 {h_fl['total_time_sec']:.0f} 秒（约 {h_fl['total_time_sec'] / 60:.1f} 分钟），具体结果见 4.2 与 4.5 节。")

    add_heading2(doc, "3.3 深层网络与迁移学习")
    add_para(doc, "深层模型选择 ResNet-18[4]。ResNet 提出残差学习框架：若把若干个卷积层视为待学习的映射 H(x)，则让网络去拟合残差 F(x)=H(x)−x，原始映射变为 F(x)+x。当某一层特征已足够好时，网络只需将残差分支的权重推向零即可退化为恒等映射，从而缓解了深层网络随层数增加而出现的训练退化问题；同时恒等捷径（或 1×1 卷积投影捷径）为梯度提供了一条无衰减的直达通路，使梯度能够顺利回传到浅层。")
    add_para(doc, "本设计没有调用 torchvision.models 或 timm 等高层接口实例化网络，而是在 models.py 中自行定义了 BasicBlock 与 FruitResNet18 两个类：主干为 7×7、64 通道、s=2、p=3 的卷积 + BatchNorm + ReLU + 3×3 最大池化（s=2，p=1），输出 64×56×56；随后是 layer1～layer4 共 4 个阶段、每阶段 2 个 BasicBlock（每个 BasicBlock 为两层 3×3 卷积 + BatchNorm，通道数分别为 64、128、256、512，后三个阶段的首块以步长 2 和 1×1 卷积投影捷径完成通道翻倍与尺寸减半），特征图依次为 64×56×56、128×28×28、256×14×14、512×7×7；最后经全局平均池化得到 512 维向量并由全连接层输出 10 类得分。整个网络共 17 个卷积层（Stem 1 个 + 16 个 3×3 卷积）、1 个全连接层与 8 个 BasicBlock，结构如图 8 所示。")
    add_figure(doc, FIG_DIR / "fig08_resnet18_structure.png", "图 8  ResNet-18 深层网络结构示意图（含 BasicBlock 残差块细节）", width_in=5.7)
    add_para(doc, "**预训练权重与分类头。** 借助“全部层与参数命名同官方实现一致”的设计，FruitResNet18 可以直接加载 torchvision 官方发布的 ResNet-18 ImageNet 预训练权重文件 resnet18-f37072fd.pth（下载地址 https://download.pytorch.org/models/resnet18-f37072fd.pth，在 ImageNet-1k[3] 的 128 万张图像、1000 类上训练）。加载函数 load_pretrained_resnet18 只读取该文件中的张量字典，把除分类头 fc 外的 100 个张量（conv1、bn1、layer1～4 的全部卷积与 BN 参数）按同名键拷贝到自实现网络中，并校验形状一致；原 1000 类分类头权重被跳过，fc 被替换为随机初始化的 Linear(512→10)（5,130 个参数）。")
    add_para(doc, "**骨干冻结策略。** 本设计比较了三种迁移学习设置：① 从头训练（pretrained=False）：全部 11,181,642 个参数随机初始化；② 冻结骨干（pretrained=True，freeze_backbone=True）：仅 fc 的 5,130 个参数参与训练，其余参数 requires_grad=False，且训练时保持 BatchNorm 处于 eval 模式（使用 ImageNet 的滑动均值/方差，不再更新）；③ 预训练全网络微调（主模型设置）：全部参数参与微调，初始学习率与余弦退火按 4.1 节设置。实践证明，全网络微调在小学习率下既保留了 ImageNet 学到的通用边缘/纹理/形状特征，又能让高层特征适配水果的类别差异，是在本数据集上验证集准确率最高的设置（对比见 4.5 节）。")
    rows7 = [
        ["网络结构", "FruitLeNet（LeNet-5 风格小型 CNN）", "ResNet-18（自实现，预训练微调）"],
        ["卷积块 / 阶段", "3 个卷积-池化块（3 个卷积层）", "Stem + 4 个阶段×2 个 BasicBlock（17 个卷积层）"],
        ["总参数量", f"{s_fl['total_params']:,}", f"{s_r18['total_params']:,}（约为基线 {s_r18['total_params'] / s_fl['total_params']:.1f} 倍）"],
        ["可训练参数量", f"{s_fl['total_params']:,}", f"{s_r18['total_params']:,}（冻结骨干时为 5,130）"],
        ["MACs（224×224）", f"{s_fl['macs_m']:.2f} M", f"{s_r18['macs_m']:.2f} M（约为基线 {s_r18['macs_m'] / s_fl['macs_m']:.2f} 倍）"],
        ["FLOPs（≈2×MACs）", f"{s_fl['flops_g']:.2f} G", f"{s_r18['flops_g']:.2f} G"],
        ["最终感受野", f"{s_fl['final_rf']}×{s_fl['final_rf']} px", f"{s_r18['final_rf']}×{s_r18['final_rf']} px（全局池化，覆盖整幅输入）"],
        ["权重文件大小", f"{D['cmp'].loc['fruitlenet', 'weights_mb']:.1f} MB", f"{D['cmp'].loc['resnet18_finetune', 'weights_mb']:.1f} MB"],
    ]
    add_caption(doc, "表 7  两种模型的参数量与计算量对比", keep_with_next=True)
    add_table(doc, ["对比项", "FruitLeNet（基线）", "ResNet-18（深层）"], rows7,
              col_widths=[1.15, 2.10, 2.65], col_align=["left", "left", "left"], font_size=8.8, header_font_size=9.0)

    add_heading2(doc, "3.4 损失函数与优化策略")
    add_para(doc, "**损失函数。** 采用带标签平滑（label smoothing，ε=0.1）[7] 的多分类交叉熵损失。网络输出 z 经 Softmax 转为类别概率：")
    add_formula(doc, ASSETS / "formula_softmax.png", width_in=1.35)
    add_para(doc, "交叉熵损失定义为：", indent=False)
    add_formula(doc, ASSETS / "formula_ce.png", width_in=2.55)
    add_para(doc, "其中 N 为批内样本数，K 为类别数，p_ik 为样本 i 属于类别 k 的预测概率；y_ik^LS 为标签平滑后的目标分布：真实类取 1−ε+ε/K，其余类各取 ε/K（ε=0.1 时真实类为 0.91，其余 9 类各 0.01）。选择标签平滑的理由是：硬标签会驱使模型把正确类别的 logit 推向无穷大，导致过度自信与泛化下降；平滑目标等价于在真实标签上混入少量均匀分布，抑制过度自信、改善置信度校准[7]，与数据增强和早停配合可有效缓解小数据集上的过拟合。验证集损失则使用无平滑的标准交叉熵计算，以便客观比较不同配置的收敛程度。")
    add_para(doc, "**优化器与学习率调度。** 主实验采用 AdamW[8] 优化器（解耦权重衰减，weight_decay=1e-4），其参数更新形式为：", indent=False)
    add_formula(doc, ASSETS / "formula_adamw.png", width_in=1.7)
    add_para(doc, "其中 m̂、v̂ 分别为一阶、二阶梯度矩估计的偏差修正值，ε 为防止除零的小常数，λ 为解耦权重衰减系数。AdamW 将权重衰减从梯度更新中分离为独立的 L2 收缩项，相比传统 Adam 的正则化更有效，且对学习率不太敏感，适合微调预训练网络。学习率调度采用余弦退火（Cosine Annealing）[9]：", indent=False)
    add_formula(doc, ASSETS / "formula_cosine.png", width_in=2.55)
    add_para(doc, "其中 η_max 为初始学习率，η_min=1×10⁻⁶ 为最小学习率，T 为总轮数，t 为当前轮次。余弦退火在前半程保持较大的学习率以快速下降，在后半程平滑衰减到很小的值进行精细收敛，无需人工设定阶梯衰减的节点。调优实验中还对比了带动量的 SGD（momentum=0.9）与 Adam[16] 优化器。")
    add_para(doc, "**正则化手段。** ① 权重衰减（1e-4）约束参数范数；② 标签平滑（0.1）抑制过度自信；③ Dropout[6]（FruitLeNet 分类头两层取同一比例：初始 0.3，主实验经预实验调整为 0.15；ResNet-18 默认 0，调优实验中对比了 0.3）；④ 批归一化[5] 稳定每层输入分布、允许较大学习率并具有一定正则效果；⑤ 训练集在线数据增强；⑥ 早停（early stopping）：监控验证集准确率，若连续 patience 轮（主实验 8 轮、调优实验 5 轮）没有提升则停止训练，并以验证集准确率最高（相等时取验证损失更低）的轮次保存最优权重。")
    add_para(doc, "**混合精度与显存管理。** 在 6 GB 显存的 RTX 4050 Laptop GPU 上，训练开启自动混合精度（AMP）[10]：前向与反向计算在 float16 下进行，由 GradScaler 对损失进行动态缩放以防止梯度下溢，参数更新仍在 float32 下完成。AMP 使显存占用约减半、训练速度提升约 30%～50%。主训练过程未出现显存不足，ResNet-18 微调（batch=32）的显存峰值约为 " + f"{r18['hist'].get('gpu_peak_mem_mb', 0):.0f} MB" + "。为满足健壮性要求，训练入口还实现了显存不足（CUDA OutOfMemoryError）的降级机制：捕获异常后清空显存缓存、将批大小减半并重建数据加载器后重试，最多重试 5 次；该机制在 5.4 节通过 batch_size=8192 强制触发并验证。梯度方面，预训练微调采用较小初始学习率并配合余弦退火，未出现梯度爆炸；从头训练的 FruitLeNet 与 ResNet-18 依赖批归一化保持梯度尺度稳定，训练全程未使用梯度裁剪。")


# ===========================================================================
# 四、模型训练与实验结果分析
# ===========================================================================
GITHUB_URL = "https://github.com/<请填写实际 GitHub 仓库地址>/fruit-classification-cnn"

ABL_GROUP_CN = {"base": "参考配置", "lr": "学习率", "batch": "批大小", "opt": "优化器与正则化",
                "aug": "数据增强", "pre": "预训练与冻结策略"}


def _notes(name):
    p = RES_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def ch4(doc, D):
    r18, fl = D["r18"], D["fl"]
    hr, hf = r18["hist"], fl["hist"]
    cr, cf = hr["config"], hf["config"]
    mr, mf = r18["metrics"], fl["metrics"]
    env = hr["env"]
    add_heading1(doc, "四、 模型训练与实验结果分析")

    # ---------------- 4.1 ----------------
    add_heading2(doc, "4.1 训练环境与超参数设置")
    add_para(doc, "本课程设计全部实验在同一台笔记本电脑上完成，软硬件环境如表 8 所示。为保证可复现性，训练脚本在每次运行开始时固定 Python、NumPy、PyTorch（含 CUDA）的随机种子为 42，设置 PYTHONHASHSEED=42，并开启 cuDNN 确定性算法（cudnn.deterministic=True、cudnn.benchmark=False）；DataLoader 的随机打乱与各 worker 的随机增强也分别使用固定种子的 Generator 与 worker_init_fn。每次训练的环境版本、最终配置与逐轮日志都随权重一起保存，便于复核。")
    env_rows = [
        ["操作系统", "Windows 11 家庭版（64 位）"],
        ["处理器 / 内存", "Intel Core i5-13500HX（14 核 20 线程）/ 16 GB"],
        ["GPU", f"{env.get('gpu_name', 'NVIDIA GeForce RTX 4050 Laptop GPU')}（{env.get('gpu_memory_gb', 6.44):.2f} GB 显存，计算能力 {env.get('gpu_capability', '8.9')}）"],
        ["Python", env.get("python", "3.12.10")],
        ["PyTorch / torchvision", f"{env.get('torch', '2.9.1')} / 0.24.1（CUDA 12.8 版本）"],
        ["CUDA / cuDNN", f"{env.get('cuda_build', '12.8')} / {env.get('cudnn', '-')}"],
        ["主要依赖库", "numpy 2.5.1、pandas 3.0.3、scikit-learn 1.10.0、matplotlib 3.11.1、Pillow 12.3.0、PyYAML 6.0.3"],
        ["文档与工具", "python-docx 1.2.0、PyMuPDF 1.28.2、pywin32 312"],
        ["随机种子", "42（Python / NumPy / PyTorch / cuDNN 确定性）"],
    ]
    add_caption(doc, "表 8  训练环境与软硬件版本", keep_with_next=True)
    add_table(doc, ["项目", "配置"], env_rows, col_widths=[1.45, 4.35], col_align=["left", "left"],
              font_size=8.8, header_font_size=9.0)
    add_para(doc, "两个主模型的训练超参数如表 9 所示。ResNet-18 主模型采用预训练全网络微调，学习率 lr=1e-4 取自 4.5 节对照实验中验证集表现最优的配置 A1；FruitLeNet 为从头训练的小型网络，对照实验 E3（lr=3e-4，15 轮，验证 61.34%）与预实验表明其在 3e-4 下收敛过慢，而 25 轮预实验中 lr=1e-3 的验证准确率（68.37%）高于 lr=3e-3（63.10%），且把分类头 Dropout 从 0.3 降到 0.15、训练 30 轮后验证准确率由 68.37% 升至 71.25%、曲线仍在上升，故主实验为基线模型采用 lr=1e-3、Dropout 0.15、70 轮、早停耐心 15 的训练预算。其余超参数（批大小 32、权重衰减 1e-4、标签平滑 0.1、完整增强 full、余弦退火、AMP、随机种子 42）在两个主模型与对照实验中保持一致，确保比较公平。")
    rows9 = [
        ["模型结构", "ResNet-18（自实现）", "FruitLeNet（自实现）"],
        ["预训练权重 / 冻结策略", "ImageNet 官方权重；全网络微调", "无（从头训练）"],
        ["输入尺寸 / 先缩放尺寸", "224×224 / 短边 256", "224×224 / 短边 256"],
        ["批大小 batch_size", str(cr["batch_size"]), str(cf["batch_size"])],
        ["训练轮数 epochs", f"{cr['epochs']}（早停耐心 {cr['early_stopping_patience']}）", f"{cf['epochs']}（早停耐心 {cf['early_stopping_patience']}）"],
        ["优化器", f"{cr['optimizer']}（momentum 仅 SGD 使用）", f"{cf['optimizer']}"],
        ["初始学习率 lr / 最小学习率", f"{float(cr['lr']):g} / {float(cr['eta_min']):g}", f"{float(cf['lr']):g} / {float(cf['eta_min']):g}"],
        ["权重衰减 weight_decay", f"{float(cr['weight_decay']):g}", f"{float(cf['weight_decay']):g}"],
        ["学习率调度", f"{cr['scheduler']}（T_max={cr['epochs']}）", f"{cf['scheduler']}（T_max={cf['epochs']}）"],
        ["标签平滑 label_smoothing", f"{float(cr['label_smoothing']):g}", f"{float(cf['label_smoothing']):g}"],
        ["数据增强策略 aug", str(cr["aug"]), str(cf["aug"])],
        ["Dropout", f"{float(cr.get('dropout_resnet', 0)):g}（分类头）", f"{float(cf.get('dropout', 0.3)):g}（分类头两层）"],
        ["混合精度 AMP", "开启" if cr.get("amp") else "关闭", "开启" if cf.get("amp") else "关闭"],
        ["随机种子 seed", str(cr["seed"]), str(cf["seed"])],
        ["最佳轮次 / 实际训练轮数", f"第 {hr['best']['epoch']} 轮 / {hr['epochs_run']} 轮", f"第 {hf['best']['epoch']} 轮 / {hf['epochs_run']} 轮"],
        ["训练总耗时 / 平均每轮", f"{hr['total_time_sec']:.1f} s / {hr['avg_epoch_time_sec']:.1f} s", f"{hf['total_time_sec']:.1f} s / {hf['avg_epoch_time_sec']:.1f} s"],
        ["最佳验证准确率 / 损失", f"{pct(hr['best']['val_acc'])} / {hr['best']['val_loss']:.4f}", f"{pct(hf['best']['val_acc'])} / {hf['best']['val_loss']:.4f}"],
    ]
    add_caption(doc, "表 9  两个主模型的全部关键超参数设置", keep_with_next=True)
    add_table(doc, ["超参数 / 项目", "ResNet-18 主模型", "FruitLeNet 基线"], rows9,
              col_widths=[1.75, 2.05, 2.00], col_align=["left", "left", "left"], font_size=8.6, header_font_size=8.8)

    # ---------------- 4.2 ----------------
    add_heading2(doc, "4.2 训练过程与收敛分析")
    add_para(doc, f"图 9 给出了 ResNet-18 主模型在 {hr['epochs_run']} 轮训练中训练集与验证集的损失、准确率曲线（逐轮数值同时保存在 outputs/logs/train_resnet18_finetune.csv 中）。由于加载了 ImageNet 预训练权重，模型第 1 轮训练结束时的训练集准确率即达到 {pct(hr['train_acc'][0])}、验证集准确率 {pct(hr['val_acc'][0])}，第 2 轮验证集准确率升至 {pct(hr['val_acc'][1])}，前 5 轮收敛非常迅速。随着余弦退火逐步降低学习率，模型在第 {hr['best']['epoch']} 轮取得最高验证准确率 {pct(hr['best']['val_acc'])}（验证损失 {hr['best']['val_loss']:.4f}）；" + (f"此后验证准确率不再提升，触发早停，训练于第 {hr['epochs_run']} 轮结束。" if hr.get("stopped_early") else f"训练按计划完成全部 {hr['epochs_run']} 轮，最佳检查点取自第 {hr['best']['epoch']} 轮（并非最后一轮，说明后期验证准确率仍在高位小幅波动）。"))
    gap_best = (hr["train_acc"][hr["best"]["epoch"] - 1] - hr["best"]["val_acc"]) * 100
    min_vl_ep = int(np.argmin(hr["val_loss"])) + 1
    add_para(doc, f"从收敛性看：训练损失由第 1 轮的 {hr['train_loss'][0]:.4f} 单调下降至第 {hr['epochs_run']} 轮的 {hr['train_loss'][-1]:.4f}，训练集准确率最终达到 {pct(hr['train_acc'][-1])}；验证损失在第 {min_vl_ep} 轮取得最低值 {min(hr['val_loss']):.4f}，末轮为 {hr['val_loss'][-1]:.4f}，{'未出现明显回升' if hr['val_loss'][-1] <= min(hr['val_loss']) * 1.06 else '末段略有波动'}。在最佳轮次上，训练集准确率（{pct(hr['train_acc'][hr['best']['epoch'] - 1])}）比验证集高 {gap_best:.2f} 个百分点，说明模型对 1878 张训练样本已能几乎完全拟合，存在轻度过拟合趋势；但验证损失保持平稳、第 2 轮之后验证准确率稳定在 {pct(min(hr['val_acc'][1:]), 1)}～{pct(max(hr['val_acc']), 1)} 区间，标签平滑、权重衰减与早停共同将泛化差距控制在可接受范围。验证集仅有 626 张样本（每张对应约 0.16 个百分点），相邻轮次的最大起伏为 {max(abs(np.diff(hr['val_acc']))) * 100:.2f} 个百分点，属于正常统计波动。")
    add_figure(doc, FIG_DIR / "fig09_train_curves_resnet18.png", "图 9  ResNet-18 主模型训练 / 验证损失与准确率曲线（虚线为最佳轮次）", width_in=5.7)

    tr_f_last, va_f_best = hf["train_acc"][-1], hf["best"]["val_acc"]
    tr_f_best = hf["train_acc"][hf["best"]["epoch"] - 1]
    add_para(doc, f"图 10 为基线 FruitLeNet 的训练曲线。与迁移学习模型相比，从头训练的小型网络收敛明显更慢：第 1 轮验证准确率仅为 {pct(hf['val_acc'][0])}，随后随余弦退火持续学习、曲线稳步上升，在第 {hf['best']['epoch']} 轮达到最佳验证准确率 {pct(va_f_best)}（验证损失 {hf['best']['val_loss']:.4f}），" + (f"此后验证准确率不再提升，触发早停，训练于第 {hf['epochs_run']} 轮结束。" if hf.get("stopped_early") else f"按计划完成全部 {hf['epochs_run']} 轮训练（末轮验证准确率 {pct(hf['val_acc'][-1])}，与最佳值仅差 {(va_f_best - hf['val_acc'][-1]) * 100:.2f} 个百分点，最后阶段已趋于平稳）。") + f"训练结束时训练损失为 {hf['train_loss'][-1]:.4f}，而验证损失为 {hf['val_loss'][-1]:.4f}。")
    add_figure(doc, FIG_DIR / "fig10_train_curves_fruitlenet.png", "图 10  FruitLeNet 基线模型训练 / 验证损失与准确率曲线（虚线为最佳轮次）", width_in=5.7)
    gap_f = (tr_f_best - va_f_best) * 100
    if gap_f < -0.5:
        judge = (f"在最佳轮次上训练集准确率（{pct(tr_f_best)}）反而比验证集低 {abs(gap_f):.2f} 个百分点，训练损失也高于验证损失。"
                 "这是因为训练阶段叠加了随机裁剪、旋转、颜色抖动等在线增强与 Dropout，而验证阶段使用确定性预处理并关闭 Dropout，相当于“训练更难、验证更易”；"
                 "这同时说明模型没有过拟合，主要矛盾是 **欠拟合**：0.65 M 参数的小网络从零学习 224×224 彩色图像的层次特征需要更长的训练预算，直到第 "
                 f"{hf['best']['epoch']} 轮验证准确率仍在缓慢上升。")
    else:
        judge = (f"训练集准确率（{pct(tr_f_best)}）比验证集高 {gap_f:.2f} 个百分点，"
                 "存在一定过拟合迹象，需要依靠权重衰减、标签平滑与早停进行约束。")
    add_para(doc, f"综合两条曲线判断：基线模型{judge}为此在 FruitLeNet 中采用了 Dropout（最终取 {hf['config'].get('dropout', 0.15):g}）、权重衰减、标签平滑与在线数据增强等正则化手段，并把训练轮数放宽到 {hf['config']['epochs']} 轮、初始学习率提高到 1e-3（见 4.1 节）。即便经过上述调整，FruitLeNet 的验证准确率仍比 ResNet-18 主模型低 {(hr['best']['val_acc'] - va_f_best) * 100:.2f} 个百分点，说明在仅 1878 张训练样本的条件下，自建小网络与预训练深层网络之间存在明显差距，这正是迁移学习的价值所在。")

    # ---------------- 4.3 ----------------
    add_heading2(doc, "4.3 测试集性能与分类指标")
    add_para(doc, "将两个主模型在验证集上选出的最佳检查点加载后，在完全独立、未参与训练与调参的测试集（627 张）上各评估一次，总体指标如表 10 所示，精确率、召回率与 F1 的计算公式见式（3）。")
    add_formula(doc, ASSETS / "formula_prf.png", width_in=3.3)
    add_note(doc, "式（3）  各类别精确率、召回率与 F1 值定义（TP/FP/FN 分别为真正例、假正例、假负例）", align="center")
    r_acc, f_acc = mr["acc"], mf["acc"]
    rows10 = [
        ["测试集样本数", str(mr["n_test"]), str(mf["n_test"]), "—"],
        ["Top-1 准确率", f"**{pct(r_acc)}**", pct(f_acc), f"+{(r_acc - f_acc) * 100:.2f} 个百分点"],
        ["Top-3 准确率", pct(mr["top3_acc"]), pct(mf["top3_acc"]), f"+{(mr['top3_acc'] - mf['top3_acc']) * 100:.2f} 个百分点"],
        ["测试集交叉熵损失", f"{mr['loss']:.4f}", f"{mf['loss']:.4f}", f"{mr['loss'] - mf['loss']:+.4f}"],
        ["宏平均精确率 / 召回率 / F1", f"{pct(mr['macro_precision'])} / {pct(mr['macro_recall'])} / {pct(mr['macro_f1'])}",
         f"{pct(mf['macro_precision'])} / {pct(mf['macro_recall'])} / {pct(mf['macro_f1'])}",
         f"F1 {(mr['macro_f1'] - mf['macro_f1']) * 100:+.2f} 个百分点"],
        ["加权平均 F1", pct(mr["weighted_f1"]), pct(mf["weighted_f1"]), f"{(mr['weighted_f1'] - mf['weighted_f1']) * 100:+.2f} 个百分点"],
        ["误判样本数 / 测试总数", f"{mr['n_wrong']} / {mr['n_test']}", f"{mf['n_wrong']} / {mf['n_test']}", f"少误判 {mf['n_wrong'] - mr['n_wrong']} 张"],
    ]
    add_caption(doc, "表 10  两个主模型在测试集上的总体性能指标", keep_with_next=True)
    add_table(doc, ["指标", "ResNet-18 主模型（迁移学习）", "FruitLeNet 基线（从头训练）", "差异（主模型 − 基线）"], rows10,
              col_widths=[1.60, 1.62, 1.62, 1.38], col_align=["left", "center", "center", "center"],
              font_size=8.8, header_font_size=8.8)
    add_para(doc, f"测试结果显示：ResNet-18 主模型 Top-1 准确率为 {pct(r_acc)}，Top-3 准确率为 {pct(mr['top3_acc'])}，宏平均 F1 为 {pct(mr['macro_f1'])}，627 张测试图像中仅误判 {mr['n_wrong']} 张，达到并超过了 90% 的设计目标；FruitLeNet 基线 Top-1 准确率为 {pct(f_acc)}，Top-3 为 {pct(mf['top3_acc'])}，宏平均 F1 为 {pct(mf['macro_f1'])}。迁移学习模型比从头训练的小型网络高出 {(r_acc - f_acc) * 100:.2f} 个百分点，说明 ImageNet 预训练带来的通用视觉特征对水果这种类内差异大、样本量有限的细粒度分类任务非常有效。")

    pc = r18["per_class"].copy()
    pcf = fl["per_class"].set_index("class")
    pc["base_f1"] = pcf.loc[pc["class"], "f1"].to_numpy()
    rows11 = []
    for _, r in pc.iterrows():
        rows11.append([zh_label(r["class"]), str(int(r["support"])), pct(r["precision"]), pct(r["recall"]),
                       pct(r["f1"]), pct(r["base_f1"])])
    rows11.append(["**宏平均**", f"**{mr['n_test']}**", f"**{pct(mr['macro_precision'])}**",
                   f"**{pct(mr['macro_recall'])}**", f"**{pct(mr['macro_f1'])}**", f"**{pct(mf['macro_f1'])}**"])
    add_caption(doc, f"表 11  主模型（ResNet-18）测试集各类别精确率、召回率与 F1 值（附基线 F1 对照）", keep_with_next=True)
    add_table(doc, ["类别", "测试样本数", "精确率 Precision", "召回率 Recall", "F1 值", "基线 F1"], rows11,
              col_widths=[1.30, 0.85, 1.05, 1.05, 0.85, 0.85], col_align=["left", "center", "center", "center", "center", "center"],
              font_size=8.8, header_font_size=8.6, bold_rows=[len(rows11) - 1])
    add_figure(doc, FIG_DIR / "fig11_class_metrics.png", "图 11  ResNet-18 主模型测试集各类别精确率 / 召回率 / F1 值", width_in=5.5)
    worst = pc.sort_values("f1").iloc[0]
    worst_rec = pc.sort_values("recall").iloc[0]
    worst_pre = pc.sort_values("precision").iloc[0]
    notes = _notes("error_case_notes.json")
    worst_note = notes.get("worst_class", f"该类别在测试集中仅有 {int(worst['support'])} 张样本，召回率偏低意味着有部分样本被模型判成了其他水果，是后续数据补充与增强的重点类别。")
    add_para(doc, f"从各类别指标看，主模型表现最差的类别是 **{DISPLAY_NAMES[worst['class']]}（{worst['class']}）**：F1 为 {pct(worst['f1'])}，精确率 {pct(worst['precision'])}，召回率 {pct(worst['recall'])}（{int(worst['support'])} 个测试样本中 {int(round(worst['support'] * (1 - worst['recall'])))} 个被误判为其他类别）。精确率最低的是{DISPLAY_NAMES[worst_pre['class']]}（{worst_pre['class']}，{pct(worst_pre['precision'])}），召回率最低的是{DISPLAY_NAMES[worst_rec['class']]}（{worst_rec['class']}，{pct(worst_rec['recall'])}）。{worst_note}")

    # ---------------- 4.4 ----------------
    add_heading2(doc, "4.4 混淆矩阵与错误样本分析")
    add_para(doc, f"图 12 为 ResNet-18 主模型在测试集上的混淆矩阵热图：行为真实类别、列为预测类别，格内数字为样本数，括号内百分比为该格占真实类别样本数的比例（按行归一化），颜色越深表示比例越高。对角线元素即各类别召回率；非对角线元素表示具体类别的混淆方向与数量。")
    add_figure(doc, FIG_DIR / "fig12_confusion_matrix_resnet18.png", "图 12  ResNet-18 主模型测试集混淆矩阵（行：真实类别，列：预测类别）", width_in=5.3)
    pf_pairs = fl["pairs"]
    add_para(doc, f"作为对照，图 13 给出了基线 FruitLeNet 在同一测试集上的混淆矩阵。基线模型的误判数量明显更多（{mf['n_wrong']} 张，主模型为 {mr['n_wrong']} 张）且分布更分散：其最严重的混淆组合为{DISPLAY_NAMES[pf_pairs.iloc[0]['true']]}→{DISPLAY_NAMES[pf_pairs.iloc[0]['pred']]}（{int(pf_pairs.iloc[0]['count'])} 张）、{DISPLAY_NAMES[pf_pairs.iloc[1]['true']]}→{DISPLAY_NAMES[pf_pairs.iloc[1]['pred']]}（{int(pf_pairs.iloc[1]['count'])} 张）与{DISPLAY_NAMES[pf_pairs.iloc[2]['true']]}→{DISPLAY_NAMES[pf_pairs.iloc[2]['pred']]}（{int(pf_pairs.iloc[2]['count'])} 张）。两侧对比说明：预训练特征使主模型在多数类别上都能保持高召回率，而基线模型对类内形态变化较大或训练样本较少的类别更容易混淆。")
    add_figure(doc, FIG_DIR / "fig13_confusion_matrix_fruitlenet.png", "图 13  FruitLeNet 基线模型测试集混淆矩阵（对照）", width_in=5.3)
    pairs = r18["pairs"].head(6)
    rows12 = []
    for i, (_, r) in enumerate(pairs.iterrows(), 1):
        rows12.append([str(i), zh_label(r["true"]), zh_label(r["pred"]), str(int(r["count"])),
                       f"{int(r['count'])}/{int(r['true_total'])}（{r['rate_of_true'] * 100:.1f}%）",
                       f"{r['rate_of_pred'] * 100:.1f}%"])
    add_caption(doc, "表 12  错误率最高的类别组合（主模型测试集，按误判数量排序）", keep_with_next=True)
    add_table(doc, ["排序", "真实类别", "被误判为", "误判数", "占真实类别比例", "占该预测类别比例"], rows12,
              col_widths=[0.50, 1.05, 1.05, 0.62, 1.30, 1.15],
              col_align=["center", "left", "left", "center", "center", "center"], font_size=8.8, header_font_size=8.6)
    top_pairs_txt = "；".join(
        f"{DISPLAY_NAMES[r['true']]}→{DISPLAY_NAMES[r['pred']]} {int(r['count'])} 张（占真实类 {r['rate_of_true'] * 100:.1f}%）"
        for _, r in pairs.head(3).iterrows())
    add_para(doc, f"错误率最高的类别组合依次为：{top_pairs_txt}。完整组合见 outputs/results/confusion_pairs_resnet18_finetune.csv。可以看出，误判并非均匀分布，而是集中在少数语义或外观相近的类别对上。")

    cases = r18["cases"]
    add_para(doc, f"为了直观分析误判原因，按“预测置信度优先、同时保证类别组合多样”的原则从全部 {mr['n_wrong']} 个误判样本中挑选了 {len(cases)} 个典型样本，如图 14 所示；其真实类别、预测类别、预测置信度与真实类概率汇总于表 13，逐例分析见下文。")
    add_figure(doc, FIG_DIR / "fig14_error_samples.png", "图 14  测试集典型误判样本（红框；标题给出真实类别、预测类别与预测置信度）", width_in=5.7)
    case_notes = notes.get("cases", [])
    rows13 = []
    for i, (_, r) in enumerate(cases.iterrows()):
        note_i = case_notes[i] if i < len(case_notes) else {}
        rows13.append([f"#{i + 1}", f"{DISPLAY_NAMES[r['true']]}（{r['true']}）", f"{DISPLAY_NAMES[r['pred']]}（{r['pred']}）",
                       f"{r['confidence']:.3f}", f"{r['true_prob']:.4f}", note_i.get("cause_short", "—")])
    add_caption(doc, "表 13  典型误判样本明细（对应图 14）", keep_with_next=True)
    add_table(doc, ["编号", "真实类别", "预测类别", "预测置信度", "真实类概率", "图像特点与误判原因（简述）"], rows13,
              col_widths=[0.42, 0.98, 0.98, 0.66, 0.66, 2.10],
              col_align=["center", "left", "left", "center", "center", "left"], font_size=8.2, header_font_size=8.4)
    add_para(doc, "逐例分析如下：")
    for i, (_, r) in enumerate(cases.iterrows()):
        note_i = case_notes[i] if i < len(case_notes) else {}
        text = note_i.get("analysis", "")
        if not text:
            text = (f"该图像真实类别为{DISPLAY_NAMES[r['true']]}，模型以 {r['confidence']:.3f} 的置信度预测为{DISPLAY_NAMES[r['pred']]}，"
                    f"真实类概率仅 {r['true_prob']:.4f}，属于高置信度误判，需结合图像内容进一步分析。")
        add_para(doc, f"（{i + 1}）**#{i + 1}：真实 {DISPLAY_NAMES[r['true']]}（{r['true']}）→ 预测 {DISPLAY_NAMES[r['pred']]}（{r['pred']}），置信度 {r['confidence']:.3f}。** {text}")
    if notes.get("common"):
        add_para(doc, "**易混类别的共性归纳。** " + notes["common"])
    else:
        add_para(doc, "**易混类别的共性归纳。** 综合以上误判样本与混淆矩阵，误判主要源于类间颜色/形状相似、切片后失去整体轮廓、白底商品图构图相近以及背景文字或多种水果同框等干扰。")

    # 置信度分布
    hi_txt = (f"但仍有 {mr['wrong_high_conf_count_ge_0.9']} 个误判样本的置信度不低于 0.9，属于需要重点警惕的“高置信度误判”。"
              if mr["wrong_high_conf_count_ge_0.9"] > 0 else
              "并且没有任何误判样本的置信度达到 0.9——也就是说，凡是模型给出 0.9 以上高置信度的预测全部正确。")
    add_para(doc, f"图 15 进一步统计了主模型全部 {mr['n_test']} 个测试样本的 Top-1 预测置信度（Softmax 最大概率）分布。正确预测样本的置信度中位数为 {mr['correct_conf_median']:.4f}（均值 {mr['correct_conf_mean']:.4f}）；错误预测样本的置信度中位数为 {mr['wrong_conf_median']:.4f}（均值 {mr['wrong_conf_mean']:.4f}，最高 {mr['wrong_conf_max']:.4f}），整体明显低于正确预测，{hi_txt}右图按置信度区间统计实际准确率：置信度越高，实际准确率越接近 100%，多数区间位于理想校准线附近或高于理想线，说明标签平滑与适度正则化使预测概率具有较好的校准性（模型偏“保守”，高置信度时尤其可靠），置信度可以作为实际应用中人工复核的参考阈值（例如将置信度低于 0.8 的样本转人工复核）。")
    add_figure(doc, FIG_DIR / "fig15_confidence_distribution.png", "图 15  主模型预测置信度分布（(a) 正确 / 错误预测的置信度直方图；(b) 各置信度区间实际准确率）", width_in=5.7)

    # ---------------- 4.5 ----------------
    add_heading2(doc, "4.5 结果对比与分析")
    abl = D["ablation"].copy()
    add_para(doc, f"本节首先汇总 17 组对照实验（联合早停策略）的结果，分析学习率、批大小、优化器与正则化、数据增强以及预训练权重/冻结策略对模型效果的影响，并据此确定最优配置；随后对最终选定的两个主模型在准确率、参数量、训练时间与推理速度上进行综合对比。")
    rows14 = []
    for _, r in abl.iterrows():
        rows14.append([ABL_GROUP_CN.get(r["group"], r["group"]), r["exp_id"], r["label"], pct(r["val_acc"]),
                       f"{r['val_loss']:.4f}", pct(r["test_acc"]), str(int(r["best_epoch"])),
                       str(int(r["epochs_run"])) + ("（早停）" if bool(r["stopped_early"]) else ""),
                       f"{r['total_time_sec']:.0f}"])
    best_val_id = abl.loc[abl["val_acc"].idxmax(), "exp_id"]
    bold_idx = [i for i in range(len(rows14)) if rows14[i][1] == best_val_id]
    add_caption(doc, "表 14  超参数、正则化、数据增强与预训练策略对照实验结果汇总（统一预算：最多 15 轮，早停耐心 5）", keep_with_next=True)
    add_table(doc, ["组别", "编号", "实验配置", "验证准确率", "验证损失", "测试准确率", "最佳轮次", "实际轮数", "耗时(s)"], rows14,
              col_widths=[0.72, 0.40, 1.72, 0.68, 0.56, 0.66, 0.48, 0.62, 0.46],
              col_align=["center", "center", "left", "center", "center", "center", "center", "center", "center"],
              font_size=7.4, header_font_size=7.6, bold_rows=bold_idx,
              row_fill={i: "E8F1FD" for i in bold_idx})
    add_note(doc, "注：验证准确率为验证集最佳检查点（验证集 626 张）；测试准确率为该检查点在测试集（627 张）上评估一次的结果，仅用于报告，不参与任何选型；R0 为参考配置（同时作为学习率、批大小、数据增强与预训练组的对照基准）；E3 为 FruitLeNet 基线，其余 ResNet-18 实验均加载 ImageNet 预训练权重（E1 除外）；加粗行为验证集最优配置。")
    add_figure(doc, FIG_DIR / "fig16_ablation_results.png", "图 16  对照实验结果（(a)～(e) 各分组验证 / 测试准确率；(f) 全部实验验证与测试准确率一致性）", width_in=5.7)

    ab_not = _notes("ablation_notes.json")
    if ab_not.get("intro"):
        add_para(doc, ab_not["intro"])
    else:
        add_para(doc, "表 14 共汇总 17 组对照实验（含参考配置 R0）。除被研究的变量外，各实验的其余配置与 R0 完全一致，每组实验依据验证集准确率（相等时比较验证损失）判断优劣，测试准确率仅用于报告泛化表现。下面按分组分析各因素的影响。")
    titles = {"lr": "（1）学习率的影响。", "batch": "（2）批大小的影响。", "opt": "（3）优化器与正则化的影响。",
              "aug": "（4）数据增强的影响。", "pre": "（5）预训练权重与冻结策略的影响。"}
    for g in ("lr", "batch", "opt", "aug", "pre"):
        paras = ab_not.get(g)
        if paras:
            first = True
            for ptxt in paras:
                add_para(doc, (titles[g] if first else "") + ptxt)
                first = False
    if ab_not.get("summary"):
        add_para(doc, "**综合结论与最终选型。** " + ab_not["summary"])

    cmp = D["cmp"]
    lat = D["latency"]
    R, F = "resnet18_finetune", "fruitlenet"
    add_para(doc, "结合 4.3 节的测试集结果，表 15 与图 17 进一步对最终选定的 ResNet-18 主模型与 FruitLeNet 基线在准确率、参数量、计算量、训练时间与推理速度方面进行综合对比。")
    rows15 = [
        ["网络结构", "ResNet-18（自实现，预训练微调）", "FruitLeNet（自实现，从头训练）", "—"],
        ["总参数量", f"{int(cmp.loc[R, 'total_params']):,}", f"{int(cmp.loc[F, 'total_params']):,}",
         f"{cmp.loc[R, 'total_params'] / cmp.loc[F, 'total_params']:.1f} 倍"],
        ["MACs（224×224）", f"{cmp.loc[R, 'macs_m']:.2f} M", f"{cmp.loc[F, 'macs_m']:.2f} M", f"{cmp.loc[R, 'macs_m'] / cmp.loc[F, 'macs_m']:.2f} 倍"],
        ["FLOPs（≈2×MACs）", f"{cmp.loc[R, 'flops_g']:.2f} G", f"{cmp.loc[F, 'flops_g']:.2f} G", f"{cmp.loc[R, 'flops_g'] / cmp.loc[F, 'flops_g']:.2f} 倍"],
        ["验证集最佳准确率", pct(cmp.loc[R, "val_acc"]), pct(cmp.loc[F, "val_acc"]), f"{(cmp.loc[R, 'val_acc'] - cmp.loc[F, 'val_acc']) * 100:+.2f} 个百分点"],
        ["测试集 Top-1 / Top-3 准确率", f"{pct(cmp.loc[R, 'test_acc'])} / {pct(cmp.loc[R, 'test_top3_acc'])}",
         f"{pct(cmp.loc[F, 'test_acc'])} / {pct(cmp.loc[F, 'test_top3_acc'])}", f"Top-1 {(cmp.loc[R, 'test_acc'] - cmp.loc[F, 'test_acc']) * 100:+.2f} 个百分点"],
        ["宏平均 F1", pct(cmp.loc[R, "macro_f1"]), pct(cmp.loc[F, "macro_f1"]), f"{(cmp.loc[R, 'macro_f1'] - cmp.loc[F, 'macro_f1']) * 100:+.2f} 个百分点"],
        ["训练轮数（最佳 / 实际）", f"{int(cmp.loc[R, 'best_epoch'])} / {int(cmp.loc[R, 'epochs_run'])}", f"{int(cmp.loc[F, 'best_epoch'])} / {int(cmp.loc[F, 'epochs_run'])}", "—"],
        ["训练总耗时（平均每轮）", f"{cmp.loc[R, 'train_time_sec']:.1f} s（{cmp.loc[R, 'avg_epoch_time_sec']:.1f} s）",
         f"{cmp.loc[F, 'train_time_sec']:.1f} s（{cmp.loc[F, 'avg_epoch_time_sec']:.1f} s）", f"{cmp.loc[R, 'train_time_sec'] / cmp.loc[F, 'train_time_sec']:.2f} 倍"],
        ["GPU 单张推理时延（batch=1）", f"{cmp.loc[R, 'gpu_batch1_ms']:.2f} ms", f"{cmp.loc[F, 'gpu_batch1_ms']:.2f} ms", f"{cmp.loc[R, 'gpu_batch1_ms'] / cmp.loc[F, 'gpu_batch1_ms']:.2f} 倍"],
        ["GPU 批量均摊时延（batch=32）", f"{cmp.loc[R, 'gpu_batch32_ms']:.2f} ms/张", f"{cmp.loc[F, 'gpu_batch32_ms']:.2f} ms/张", f"{cmp.loc[R, 'gpu_batch32_ms'] / cmp.loc[F, 'gpu_batch32_ms']:.2f} 倍"],
        ["CPU 单张推理时延", f"{cmp.loc[R, 'cpu_batch1_ms']:.1f} ms", f"{cmp.loc[F, 'cpu_batch1_ms']:.1f} ms", f"{cmp.loc[R, 'cpu_batch1_ms'] / cmp.loc[F, 'cpu_batch1_ms']:.2f} 倍"],
        ["权重文件大小", f"{cmp.loc[R, 'weights_mb']:.1f} MB", f"{cmp.loc[F, 'weights_mb']:.1f} MB", "—"],
    ]
    add_caption(doc, "表 15  ResNet-18 主模型与 FruitLeNet 基线的综合对比（准确率、参数量、时间与推理速度）", keep_with_next=True)
    add_table(doc, ["对比项", "ResNet-18 主模型", "FruitLeNet 基线", "主模型 / 基线"], rows15,
              col_widths=[1.65, 1.62, 1.62, 1.33], col_align=["left", "center", "center", "center"],
              font_size=8.5, header_font_size=8.7)
    add_figure(doc, FIG_DIR / "fig17_model_comparison.png", "图 17  两个主模型的准确率、参数量与 GPU 推理时延对比", width_in=5.7)
    add_para(doc, f"表 15 与图 17 对比了两类模型的准确率与效率：ResNet-18 主模型以约 {cmp.loc[R, 'total_params'] / cmp.loc[F, 'total_params']:.1f} 倍的参数量、{cmp.loc[R, 'macs_m'] / cmp.loc[F, 'macs_m']:.2f} 倍的 MACs 和约 {cmp.loc[R, 'train_time_sec'] / cmp.loc[F, 'train_time_sec']:.1f} 倍的训练时间，换取了比基线高 {(cmp.loc[R, 'test_acc'] - cmp.loc[F, 'test_acc']) * 100:.2f} 个百分点的测试准确率与显著更低的误判数；在 RTX 4050 上两者的单张推理时延都只有几毫秒（ResNet-18 约 {cmp.loc[R, 'gpu_batch1_ms']:.1f} ms、FruitLeNet 约 {cmp.loc[F, 'gpu_batch1_ms']:.1f} ms），批量推理时 GPU 并行使均摊时延进一步下降，均远满足实时分拣（<100 ms/张）的要求；在 CPU 上 ResNet-18 的单张时延约 {cmp.loc[R, 'cpu_batch1_ms']:.0f} ms，约为基线的 {cmp.loc[R, 'cpu_batch1_ms'] / cmp.loc[F, 'cpu_batch1_ms']:.1f} 倍，若部署到无 GPU 的嵌入式设备需要做轻量化。综合准确率与速度，本设计选择 ResNet-18 迁移学习模型作为最终主模型（最优权重 outputs/models/resnet18_finetune_best.pth），FruitLeNet 作为低资源场景下的备选基线。全部对照实验与两个主实验的累计训练耗时约 {(abl['total_time_sec'].sum() + D['r18']['hist']['total_time_sec'] + D['fl']['hist']['total_time_sec']) / 60:.1f} 分钟，远低于 4 小时的效率约束。")


# ===========================================================================
# 五、系统实现与测试
# ===========================================================================
def _extract_code(filename, names, max_lines=None, head=None, tail=None):
    """从源文件中按 类名/函数名 路径提取原始代码片段（ast.get_source_segment 保留原格式）。"""
    import ast
    import textwrap
    src = (CODE_DIR / filename).read_text(encoding="utf-8")
    tree = ast.parse(src)
    node = tree
    for nm in names:
        nxt = None
        for n in getattr(node, "body", []):
            if getattr(n, "name", None) == nm:
                nxt = n
                break
        if nxt is None:
            raise KeyError(f"{filename}: 未找到 {names}")
        node = nxt
    seg = ast.get_source_segment(src, node)
    lines = seg.splitlines()
    # ast.get_source_segment 返回的首行不带缩进，其余行保留原缩进；按节点在源文件中的缩进统一去除
    orig_first = src.splitlines()[node.lineno - 1]
    margin = len(orig_first) - len(orig_first.lstrip())
    lines = [lines[0]] + [l[margin:] if l.strip() else "" for l in lines[1:]]
    if max_lines and len(lines) > max_lines:
        cut = len(lines) - tail
        lines = lines[:head] + ["# ……（中间部分省略，完整实现见源文件）……"] + lines[cut:]
    return "\n".join(lines)


def _extract_lines(filename, start_marker, end_marker, context_before=0, context_after=0):
    """按起止标记提取源文件中连续的一段代码。"""
    import textwrap
    lines = (CODE_DIR / filename).read_text(encoding="utf-8").splitlines()
    s = next(i for i, l in enumerate(lines) if start_marker in l) - context_before
    e = next(i for i, l in enumerate(lines) if end_marker in l and i >= s) + 1 + context_after
    seg = lines[s:e]
    margin = min((len(l) - len(l.lstrip()) for l in seg if l.strip()), default=0)
    return "\n".join(l[margin:] if len(l) - len(l.lstrip()) >= margin else l.lstrip() for l in seg)


def ch5(doc, D):
    r18, fl = D["r18"], D["fl"]
    mr = r18["metrics"]
    add_heading1(doc, "五、 系统实现与测试")
    add_heading2(doc, "5.1 项目结构说明")
    add_para(doc, "全部源代码、数据、图表、日志与模型权重均整理在“实验资料”目录下，并按“数据加载—模型—训练—评估—推理—工具”分模块组织，可整体推送至 GitHub 仓库。" + f"代码仓库地址：{GITHUB_URL}。目录结构如下：")
    tree = r"""实验资料/
├── README.md                       项目说明、环境配置、复现步骤与结果摘要
├── requirements.txt                Python 依赖清单（含版本号）
├── 课程设计报告-基于卷积神经网络的水果分类方法.docx / .pdf    本报告
├── code/                           全部可复现代码
│   ├── config.py                   路径常量、类别映射、数据划分常量与默认训练配置
│   ├── configs/                    主实验配置（resnet18_finetune.json、fruitlenet.json）
│   ├── data_utils.py               数据增强/确定性预处理、FruitDataset、DataLoader 构建
│   ├── models.py                   FruitLeNet、FruitResNet18、预训练权重加载、参数量/MACs/感受野剖析
│   ├── engine.py                   随机种子、优化器/调度器、训练与评估循环、早停、检查点、OOM 降级
│   ├── viz_style.py                图表统一中文字体与配色方案
│   ├── report_docx.py / docx_template.py   报告排版辅助函数与学校模板处理
│   ├── make_formula_assets.py      公式图片渲染
│   ├── 01_prepare_data.py          数据清点、审计、去重、6:2:2 分层划分、类别映射
│   ├── 02_analyze_data.py          数据统计与分布图、样本示例图、去重示例图、增强对比图
│   ├── 03_train.py                 配置驱动的训练入口（--config / --set 覆盖）
│   ├── 04_experiments.py           超参数 / 正则化 / 增强 / 预训练策略对照实验
│   ├── 05_evaluate.py              测试集指标、混淆矩阵、误判样本、置信度分布、时延与模型对比
│   ├── 06_inference.py             推理程序（单张 / 文件夹，Top-3 + 置信度，保存 CSV）
│   ├── 07_robustness_test.py       异常情况处理测试（11 项）
│   ├── 08_make_diagrams.py         技术路线图与两种网络的结构示意图
│   ├── 09_build_report.py          自动生成报告 docx 并导出 PDF
│   ├── make_readme.py              根据实验结果自动生成 README.md
│   └── assets/                     报告公式图片
├── dataset/
│   ├── raw/                        原始下载压缩包 fruit10.zip 与解压目录（来源可追溯）
│   ├── processed/{train,val,test}/<类别>/*.jpg    去重并 6:2:2 划分后的规范数据
│   ├── demo_images/                推理演示图片 48 张（原数据集 predict 目录，无标签）
│   ├── robustness_cases/           异常测试样例（损坏图、1×1 图、空目录、损坏权重等）
│   ├── class_mapping.json          类别名称与索引映射（含中英文名称、原始文件夹别名）
│   ├── split_manifest.csv          划分清单（新路径、原始路径、MD5、dHash、尺寸、所属集合）
│   ├── audit_records.csv           全部 3326 张原始图像的审计明细与处理决定
│   ├── audit_summary.json          审计汇总（去重、异常、划分校验结果）
│   └── class_distribution.csv      各类别在训练/验证/测试集中的数量
└── outputs/
    ├── figures/                    全部 18 幅图表（fig01～fig18，PNG，200 dpi）
    ├── logs/                       逐轮训练日志 train_*.csv、运行配置 config_*.json、健壮性测试记录
    ├── models/                     验证集最优权重 resnet18_finetune_best.pth、fruitlenet_best.pth 等
    └── results/                    评估指标、混淆矩阵、误判明细、对照实验表、训练历史等 JSON/CSV"""
    add_code_block(doc, tree, font_size=7.6, max_keep_lines=999)
    add_para(doc, "各模块职责说明：config.py 集中管理路径、类别映射（原始文件夹别名 → 规范类别名 → 中文名）、划分比例与默认超参数；data_utils.py 负责所有数据读取与预处理，训练/评估/推理共用同一预处理函数；models.py 只包含网络结构、预训练权重加载与复杂度剖析；engine.py 封装训练循环、评估、早停、检查点读写与显存不足降级；01～09 号脚本按数据准备、分析、训练、调优、评估、推理、健壮性测试、绘图、报告生成的顺序组织，每个脚本均有文档字符串说明用途、输入输出与运行方式。")

    add_heading2(doc, "5.2 关键模块实现")
    add_para(doc, "下面选取数据加载、模型构建、训练循环、评估计算四个关键环节，给出与源文件一致的核心代码片段并说明实现要点与参数含义。")

    add_heading3(doc, "（1）数据加载：确定性预处理与 FruitDataset")
    code_data = (
        _extract_code("data_utils.py", ["build_eval_transform"])
        + "\n\n"
        + _extract_code("data_utils.py", ["FruitDataset", "__getitem__"])
    )
    add_code_block(doc, code_data, font_size=7.9, max_keep_lines=999)
    add_para(doc, "实现要点：build_eval_transform 是验证集、测试集与推理程序共用的确定性预处理，参数 image_size 为网络输入边长（224），resize_size 为短边缩放目标（256），先按双三次插值缩放再中心裁剪，最后按 ImageNet 均值/标准差标准化。FruitDataset.__getitem__ 先读取图像并统一转为 RGB，再依次执行 transform；若图像损坏（解码异常），通过 warnings 发出提示并返回与标准化后均值图对应的全零张量，保证 DataLoader 不会因单张坏图中断。return_path=True 时额外返回相对路径，供评估脚本定位误判样本。训练集的随机增强在 build_train_transform 中按 AUG_POLICIES 策略表动态组合（full 策略包含随机裁剪、水平翻转 p=0.5、随机旋转 ±15°、颜色抖动）。")

    add_heading3(doc, "（2）模型构建：残差块与预训练权重加载")
    code_model = (
        _extract_code("models.py", ["BasicBlock"])
        + "\n\n"
        + _extract_code("models.py", ["load_pretrained_resnet18"], max_lines=30, head=20, tail=7)
    )
    add_code_block(doc, code_model, font_size=7.9, max_keep_lines=999)
    add_para(doc, "实现要点：BasicBlock 中两层 3×3 卷积（bias=False，由 BatchNorm 承担偏置）与捷径分支相加后再经 ReLU 输出，downsample 参数在通道数或分辨率变化时传入“1×1 卷积 + BatchNorm”投影捷径（通道数不变时为 None，使用恒等捷径）；stride 作用于第一个卷积。load_pretrained_resnet18 中的 url 为 torchvision 官方 ResNet-18 权重地址，state 为下载得到的参数字典；函数跳过以 fc. 开头的分类头权重，仅拷贝与自实现网络同名且形状一致的张量（官方旧版权重不含 num_batches_tracked 缓冲，属于正常现象），若骨干有任何键缺失则直接抛出异常，避免“静默加载失败”。")

    add_heading3(doc, "（3）训练循环：单轮训练与早停保存")
    code_train = (
        _extract_code("engine.py", ["train_one_epoch"], max_lines=42, head=30, tail=9)
        + "\n\n"
        + "# fit() 中的最优检查点保存与早停判断（节选）\n"
        + _extract_lines("engine.py", "improved = (va[\"acc\"] > best_acc + min_delta)", "bad_epochs += 1",
                         context_before=0, context_after=1)
        + "\n"
        + _extract_lines("engine.py", "if patience > 0 and bad_epochs >= patience:", "break", context_before=0, context_after=0)
    )
    add_code_block(doc, code_train, font_size=7.9, max_keep_lines=999)
    add_para(doc, "实现要点：train_one_epoch 的 loader 为训练集 DataLoader，criterion 为带标签平滑的交叉熵，scaler 为混合精度 GradScaler（amp=True 且设备为 CUDA 时启用）；每个批次依次执行梯度清零（set_to_none=True 释放梯度内存）、前向计算（autocast 半精度上下文）、缩放后的反向传播、参数更新，并累加损失与正确数得到本轮平均损失与准确率。freeze_bn=True 用于“冻结骨干”实验，使 BatchNorm 保持 eval 模式不更新统计量。早停逻辑中，val_acc 为验证集准确率、val_loss 为无平滑交叉熵；仅当验证准确率严格提升（或准确率相等且验证损失更低）时才保存检查点并清零 bad_epochs，否则计数加一，达到 patience 即终止训练。")

    add_heading3(doc, "（4）评估计算：准确率与分类指标")
    code_eval = (
        _extract_code("engine.py", ["evaluate"], max_lines=48, head=30, tail=10)
        + "\n\n# 测试集分类指标计算（analyze_predictions 节选）\n"
        + _extract_lines("05_evaluate.py", "precision, recall, f1, support = precision_recall_fscore_support(", "cm = confusion_matrix",
                         context_before=0, context_after=0)
    )
    add_code_block(doc, code_eval, font_size=7.9, max_keep_lines=999)
    add_para(doc, "实现要点：evaluate 在 torch.no_grad 下运行并调用 model.eval()，返回平均损失、Top-1 准确率与 Top-3 准确率（真实类别落入概率前 3 名的比例）；return_details=True 时把每个样本的类别概率矩阵（Softmax 输出）、真实标签与相对路径拼接后返回，供混淆矩阵、误判样本与置信度分布分析使用。analyze_predictions 使用 scikit-learn 的 precision_recall_fscore_support 按固定类别顺序计算各类别精确率、召回率、F1 与支持数（zero_division=0 处理未出现的类别），并用 confusion_matrix 得到原始计数混淆矩阵；宏平均对各类别等权平均，加权平均按各类别样本数加权。")

    add_heading2(doc, "5.3 推理程序与预测测试")
    add_para(doc, "推理脚本 06_inference.py 支持单张图片或整个文件夹输入：通过 --source 指定图片或目录，--weights 指定权重文件（默认主模型 outputs/models/resnet18_finetune_best.pth），--topk 设置输出候选数（默认 3），--output 指定结果 CSV 路径，另有 --device、--recursive、--batch-size 等可选参数。脚本先调用 engine.load_checkpoint_model 从检查点恢复模型，并读取其中保存的类别列表、输入尺寸、缩放尺寸与归一化参数，再调用 data_utils.build_eval_transform 构造与验证/测试完全相同的预处理；随后按批读取图片、前向计算、Softmax 得到概率，取概率最高的前 3 个类别写入控制台与 CSV。调用示例如下：")
    add_code_block(doc, r"""# 单张图片推理（重复 50 次统计稳定的端到端时延）
python 06_inference.py --source ../dataset/processed/test/apple/apple_002.jpg --repeat 50 \
                       --output ../outputs/results/inference_single_test.csv
# 批量推理整个文件夹，并绘制 Top-3 预测示例图
python 06_inference.py --source ../dataset/demo_images --output ../outputs/results/inference_demo.csv \
                       --demo-fig ../outputs/figures/fig18_inference_demo.png
# 指定其他权重（如基线模型）
python 06_inference.py --source ../dataset/demo_images --weights ../outputs/models/fruitlenet_best.pth""", font_size=7.9)
    rows_args = [
        ["--source", "（必填）", "单张图片路径或图片文件夹路径"],
        ["--weights", "outputs/models/resnet18_finetune_best.pth", "模型权重 .pth 文件路径"],
        ["--topk", "3", "输出概率最高的前 k 个候选类别"],
        ["--output", "outputs/results/inference_<输入名>.csv", "结果 CSV 保存路径"],
        ["--device", "auto", "推理设备：auto / cuda / cpu；指定 cuda 但不可用时自动降级为 CPU"],
        ["--recursive", "关闭", "是否递归处理子文件夹"],
        ["--batch-size", "16", "批量推理时的批大小（文件夹输入时生效）"],
        ["--demo-fig", "无", "把前 8 张预测结果绘制成示例图保存到指定路径"],
        ["--repeat", "1", "单张图片时重复推理次数（用于统计端到端中位时延）"],
    ]
    add_caption(doc, "表 16  推理程序命令行参数说明", keep_with_next=True)
    add_table(doc, ["参数", "默认值", "说明"], rows_args, col_widths=[0.95, 1.85, 3.00],
              col_align=["left", "left", "left"], font_size=8.6, header_font_size=8.8)

    # 单张测试结果
    single = D["infer_single"]
    m_single = re.search(r"单张端到端中位时延\s*([\d.]+)\s*ms", D["infer_single_log"] or "")
    single_ms = m_single.group(1) if m_single else None
    demo = D["infer_demo"]
    m_avg = re.search(r"平均\s*([\d.]+)\s*ms/张", D["infer_demo_log"] or "")
    demo_avg_ms = m_avg.group(1) if m_avg else None
    if single is not None and len(single):
        s0 = single.iloc[0]
        add_para(doc, f"**单张图片测试。** 以测试集图片 test/apple/{s0['file']} 为例，推理程序输出：Top-1 为 {s0['top1_zh']}（{s0['top1_class']}，置信度 {s0['top1_conf']:.4f}），Top-2 为 {s0['top2_zh']}（{s0['top2_class']}，{s0['top2_conf']:.4f}），Top-3 为 {s0['top3_zh']}（{s0['top3_class']}，{s0['top3_conf']:.4f}）；" + (f"包含读图、预处理、前向计算与 Softmax 的单张端到端中位时延为 {single_ms} ms（RTX 4050，重复 50 次取中位数），" if single_ms else "") + f"其中纯模型前向（batch=1）的平均时延为 {D['latency']['resnet18_finetune']['gpu_batch1_ms']:.2f} ms（表 14）。")
    if demo is not None and len(demo):
        ok = demo[demo["status"] == "ok"]
        vc = ok["top1_class"].value_counts()
        dist_txt = "、".join(f"{DISPLAY_NAMES[k]} {int(v)} 张" for k, v in vc.items())
        add_para(doc, f"**批量文件夹测试。** 对演示文件夹 dataset/demo_images（48 张无标签水果图片）进行批量推理，48 张全部成功预测，无失败样本；" + (f"总平均端到端时延为 {demo_avg_ms} ms/张（含读图与预处理，CPU 端逐张加载 + GPU 批量前向）。" if demo_avg_ms else "") + f"预测结果的类别分布为：{dist_txt}。结果保存为 outputs/results/inference_demo.csv，每条记录包含文件名、路径、状态以及 Top-1～Top-3 的类别英文名、中文名与置信度共 12 列。")
        sample_csv = ok.head(3)[["file", "top1_class", "top1_conf", "top2_class", "top2_conf", "top3_class", "top3_conf"]]
        add_caption(doc, "表 17  推理结果 CSV 示例（演示文件夹前 3 条记录，节选关键列）", keep_with_next=True)
        rows_csv = [[r["file"], f"{r['top1_class']} {r['top1_conf']:.4f}", f"{r['top2_class']} {r['top2_conf']:.4f}",
                     f"{r['top3_class']} {r['top3_conf']:.4f}"] for _, r in sample_csv.iterrows()]
        add_table(doc, ["文件名", "Top-1（类别 置信度）", "Top-2（类别 置信度）", "Top-3（类别 置信度）"], rows_csv,
                  col_widths=[1.05, 1.55, 1.55, 1.55], col_align=["left", "left", "left", "left"],
                  font_size=8.6, header_font_size=8.8)
        add_figure(doc, FIG_DIR / "fig18_inference_demo.png", "图 18  推理程序对演示图片的 Top-3 预测结果示例（标题为 Top-1 类别与置信度）", width_in=5.7)

    add_heading2(doc, "5.4 异常情况处理")
    add_para(doc, "为保证程序在异常输入下给出明确提示或降级运行而不直接崩溃，本设计在数据加载、训练入口与推理程序中加入了系统性的异常处理，并通过 07_robustness_test.py 逐项真实调用命令行脚本进行验证，结果如表 18 所示（完整命令与输出摘录见 outputs/logs/robustness_test.txt 与 outputs/results/robustness_results.json）。")
    robust = D["robust"]["cases"]
    handle_map = {
        "单张正常图片推理": "正常输出 Top-3 并保存 CSV",
        "文件夹混入损坏图/非图片/异常尺寸图": "损坏图/空文件跳过并提示；灰度、RGBA、1×1、细长条图自动转换并正常预测",
        "输入路径不存在": "打印“[输入错误] 输入路径不存在：…”并以退出码 2 结束",
        "权重文件路径错误": "打印“[权重错误] 权重文件不存在：…请先运行 03_train.py…”并以退出码 2 结束",
        "权重文件损坏": "打印“[权重错误] 权重文件无法读取（可能已损坏…）”并以退出码 2 结束",
        "文件夹内没有图片": "提示文件夹中没有可处理的图片，正常退出",
        "类别目录缺失": "validate_split_dir 抛出 FileNotFoundError 并列出缺失类别",
        "类别目录为空": "validate_split_dir 抛出 RuntimeError 并列出空类别",
        "配置文件不存在": "打印“[配置错误] 配置文件不存在：…”并以退出码 2 结束",
        "未知配置项": "打印“[配置错误] 未知配置项 --set no_such_param=…”并以退出码 2 结束",
        "显存不足自动降级（batch_size=8192 触发 OOM）": "连续捕获 OOM，清空缓存并将批大小减半重试直至成功训练",
    }
    rows_err = []
    for i, c in enumerate(robust, 1):
        # 提取输出中最能说明问题的行
        lines = [ln.strip() for ln in c["output_excerpt"].splitlines() if ln.strip()]
        exp = c["expected_text"]
        hit = next((ln for ln in lines if exp in ln), lines[0] if lines else "")
        hit = hit.replace("|", "｜")
        if len(hit) > 56:
            hit = hit[:54] + "…"
        rows_err.append([str(i), c["name"], hit, handle_map.get(c["name"], c.get("note", "")),
                         "通过" if c["pass"] else "未通过"])
    add_caption(doc, f"表 18  异常情况处理测试结果（共 {len(robust)} 项，通过 {sum(1 for c in robust if c['pass'])} 项）", keep_with_next=True)
    add_table(doc, ["序号", "异常场景", "程序输出 / 提示信息（摘录）", "处理方式", "结果"], rows_err,
              col_widths=[0.36, 1.32, 1.92, 1.72, 0.42],
              col_align=["center", "left", "left", "left", "center"], font_size=7.6, header_font_size=7.9)
    oom = D["oom"]
    if oom:
        att = oom.get("attempts", [])
        seq = " → ".join([str(att[0]["failed_batch_size"])] + [str(a["new_batch_size"]) for a in att]) if att else "—"
        add_para(doc, f"**显存不足降级处理。** 为验证 OOM 降级机制的有效性，测试脚本故意以 batch_size=8192 启动 ResNet-18 训练（远超 6 GB 显存容量）。程序捕获 CUDA OutOfMemoryError 后依次执行 torch.cuda.empty_cache() 与垃圾回收，并把批大小减半后重新构建模型、优化器与数据加载器再试，批大小变化序列为 {seq}，共经历 {len(att)} 次降级，最终在 batch_size={oom.get('final_batch_size')} 下成功完成 1 轮训练（验证集准确率 {pct(oom.get('best_val_acc', 0)) if oom.get('best_val_acc') is not None else '—'}，仅用于机制验证，不作为实验结果）。每次降级的错误信息与新的批大小均记录在 outputs/results/oom_fallback_summary.json，完整控制台输出见 outputs/logs/oom_fallback_demo.txt。可见训练入口在显存不足时能够可靠降级而不是直接崩溃退出。")
    add_para(doc, "此外，数据加载层还处理了以下情况：数据集目录整体缺失时抛出 FileNotFoundError 并提示先运行 01_prepare_data.py；类别文件夹缺失或为空时抛出带中文说明的异常；存在多余文件夹时给出警告并忽略；DataLoader 中单张图像损坏时以均值占位图替代并发出警告。所有异常提示均为中文并指明具体路径或参数，便于使用者定位问题。")

    add_heading2(doc, "5.5 运行环境与依赖说明")
    add_para(doc, "本项目的依赖清单见 requirements.txt（固定版本号以保证可复现），主要内容如下：")
    add_code_block(doc, r"""torch==2.9.1            torchvision==0.24.1      # 需安装 CUDA 12.8 版本（见下方安装命令）
numpy==2.5.1            pandas==3.0.3            scikit-learn==1.10.0
scipy==1.18.1           Pillow==12.3.0           PyYAML==6.0.3
matplotlib==3.11.1      python-docx==1.2.0       PyMuPDF==1.28.2      pywin32==312""", font_size=8.2)
    add_para(doc, "从零复现的操作步骤如下（命令均在 实验资料/code 目录下执行；无 GPU 时可将 --device 设为 cpu，训练会自动降级为 CPU 运行但耗时显著增加）：", indent=False)
    add_bullets(doc, [
        "① 安装依赖：pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128，再执行 pip install -r ../requirements.txt；",
        "② 获取并核验数据：curl -L -o ../dataset/raw/fruit10.zip https://www.kaggle.com/api/v1/datasets/download/karimabdulnabi/fruit-classification10-class，核对 SHA-256 为 a926c790…01a45 后解压至 ../dataset/raw/extracted/（需得到 MY_data/train、test、predict 三个目录）；",
        "③ 数据审计、去重与划分：python 01_prepare_data.py（数据审计与两两重复检测较耗时，约 10～15 分钟，生成 dataset/processed/、class_mapping.json、split_manifest.csv、audit_*.json/csv）；",
        "④ 数据分析与图表：python 02_analyze_data.py（生成图 2～图 6）；",
        "⑤ 训练两个主模型：python 03_train.py --config resnet18_finetune.json 与 python 03_train.py --config fruitlenet.json（首次运行会自动下载官方 ResNet-18 预训练权重约 44 MB 到缓存目录 ~/.cache/torch/hub/checkpoints/；GPU 上两者合计约 9 分钟）；",
        "⑥ 对照实验（可选）：python 04_experiments.py（17 组实验约 1 小时，支持断点续跑）；",
        "⑦ 评估与误差分析：python 05_evaluate.py（生成测试指标、混淆矩阵、误判样本、置信度分布、时延与图 9～图 17）；",
        "⑧ 推理与健壮性测试：python 06_inference.py --source ../dataset/demo_images --output ../outputs/results/inference_demo.csv --demo-fig ../outputs/figures/fig18_inference_demo.png；python 07_robustness_test.py；",
        "⑨ 生成报告：python 08_make_diagrams.py && python make_formula_assets.py && python 09_build_report.py（自动填充模板并导出 docx 与 PDF）。",
    ], size=10.2)
    add_para(doc, "**模型权重的获取与生成方式：** 主模型权重由步骤 ⑤ 训练生成并保存于 outputs/models/resnet18_finetune_best.pth（主模型，约 43 MB）与 outputs/models/fruitlenet_best.pth（基线，约 3 MB），检查点内同时包含类别列表、输入尺寸、归一化参数与训练配置，推理时无需额外配置即可直接加载；对照实验的权重 checkpoints（exp_*_best.pth）可由 04_experiments.py 断点续跑复现生成，为控制提交体积未随仓库保留（已列入 .gitignore）。ImageNet 预训练权重不在仓库中重复提交，首次训练时由 PyTorch 自动从 https://download.pytorch.org/models/resnet18-f37072fd.pth 下载至本机缓存。原始数据集可通过步骤 ② 的公开链接重新下载并用 SHA-256 校验。""")


# ===========================================================================
# 六、总结与展望
# ===========================================================================
def ch6(doc, D):
    r18, fl = D["r18"], D["fl"]
    mr, mf = r18["metrics"], fl["metrics"]
    hr, hf = r18["hist"], fl["hist"]
    cmp = D["cmp"]
    abl = D["ablation"]
    add_heading1(doc, "六、 总结与展望")
    add_heading2(doc, "6.1 完成情况总结")
    add_para(doc, "本课程设计围绕“基于卷积神经网络的水果图像分类”主题，完成了从公开数据获取、质量审计与去重、6∶2∶2 分层划分、数据增强、双模型设计、训练与调优、测试评估与误差分析到推理程序与健壮性测试的完整流程。对照任务书的十项模块要求与最终提交要求，完成情况如表 19 所示，全部要求均已落实并有对应的代码、数据与结果文件佐证。")
    total_train_min = (abl["total_time_sec"].sum() + hr["total_time_sec"] + hf["total_time_sec"]) / 60
    rows19 = [
        ["（1）数据集构建与读取", "✓ 完成", f"10 类、原始 3326 张；审计剔除 1 张异常图、去重 194 张，保留 3131 张并按 6∶2∶2 分层划分为 1878/626/627；生成 class_mapping.json 与划分清单；划分后跨集合重复 0 对", "2.1～2.3 节；01_prepare_data.py"],
        ["（2）数据分析", "✓ 完成", "统计各类别样本量与图像尺寸，输出类别分布图（图 5）与尺寸分布图（图 3），发现尺寸不一（286 种）与轻度类别不平衡（1.31∶1）", "2.2 节；02_analyze_data.py"],
        ["（3）预处理与增强", "✓ 完成", "统一 Resize256→CenterCrop224→Normalize；训练集增加随机裁剪、水平翻转、旋转 ±15°、颜色抖动；推理共用同一确定性预处理", "2.4 节；data_utils.py"],
        ["（4）卷积网络设计", "✓ 完成", f"自实现 FruitLeNet（3 个卷积池化块，{D['prof_fl']['summ']['total_params']:,} 参数，{D['prof_fl']['summ']['macs_m']:.2f} M MACs）与 ResNet-18（自实现 BasicBlock，{D['prof_r18']['summ']['total_params']:,} 参数，{D['prof_r18']['summ']['macs_m']:.2f} M MACs），未调用高层模型接口，给出逐层维度表", "第三章；models.py"],
        ["（5）模型训练", "✓ 完成", f"交叉熵+标签平滑、AdamW、余弦退火、权重衰减、BN、Dropout、AMP、早停；逐轮记录损失/准确率并保存验证集最优权重（主模型第 {hr['best']['epoch']} 轮，val_acc={pct(hr['best']['val_acc'])}）", "3.4、4.1、4.2 节；engine.py"],
        ["（6）评估与误差分析", "✓ 完成", f"测试集 Top-1 {pct(mr['acc'])}、Top-3 {pct(mr['top3_acc'])}、宏平均 F1 {pct(mr['macro_f1'])}；给出各类别 P/R/F1、混淆矩阵、错误率最高类别组合、8 个典型误判样本分析及两模型效率对比", "4.3～4.5 节；05_evaluate.py"],
        ["（7）结果可视化", "✓ 完成", "共 18 幅图，涵盖技术路线、样本示例、类别分布、尺寸分布、去重示例、增强对比、结构示意、训练曲线、分类指标、混淆矩阵、误判样本、置信度分布、消融实验、模型对比与推理示例", "全文图表"],
        ["（8）模型调优", "✓ 完成", "17 组对照实验（学习率、批大小、优化器、权重衰减、标签平滑、Dropout、5 种增强策略、预训练/冻结策略），结合早停并依据验证集选出最优配置", "4.5 节；04_experiments.py"],
        ["（9）推理程序", "✓ 完成", "支持单张图片/整个文件夹，输出类别、置信度与 Top-3 候选并保存 CSV；与训练共用模型定义与预处理；含 11 项异常处理测试", "第五章；06_inference.py、07_robustness_test.py"],
        ["（10）报告撰写", "✓ 完成", "按学校模板完成封面、任务书、目录、六章正文与参考文献，含 18 幅图与 20 张表", "本报告"],
        ["最终提交材料", "✓ 完成", "源代码（code/）、README.md、requirements.txt、验证集最优权重（outputs/models/）与下载说明；数据与权重来源、预训练权重引用均已注明；代码已整理为可上传 GitHub 的仓库结构", "README.md；5.5 节"],
    ]
    add_caption(doc, "表 19  任务书要求完成情况对照表", keep_with_next=True)
    add_table(doc, ["任务书要求", "完成情况", "主要结果与证据", "对应位置"], rows19,
              col_widths=[1.05, 0.62, 3.10, 1.03], col_align=["left", "center", "left", "left"],
              font_size=7.9, header_font_size=8.2)
    add_para(doc, f"主要指标汇总：数据方面，原始 3326 张图像经审计与去重后保留 3131 张（10 类，每类 256～335 张），按 6∶2∶2 分层划分为训练集 1878 张、验证集 626 张、测试集 627 张；模型方面，主模型 ResNet-18 迁移学习在测试集上取得 {pct(mr['acc'])} 的 Top-1 准确率、{pct(mr['top3_acc'])} 的 Top-3 准确率与 {pct(mr['macro_f1'])} 的宏平均 F1，仅误判 {mr['n_wrong']} 张，参数量 {int(cmp.loc['resnet18_finetune', 'total_params']):,}、计算量 {cmp.loc['resnet18_finetune', 'macs_m']:.2f} M MACs、训练耗时 {hr['total_time_sec']:.1f} 秒、GPU 单张推理时延 {cmp.loc['resnet18_finetune', 'gpu_batch1_ms']:.2f} ms；基线 FruitLeNet 测试集 Top-1 准确率 {pct(mf['acc'])}、宏平均 F1 {pct(mf['macro_f1'])}、参数量仅 {D['prof_fl']['summ']['total_params']:,}、训练耗时 {hf['total_time_sec']:.1f} 秒。全部主实验与 17 组对照实验累计训练耗时约 {total_train_min:.1f} 分钟，远低于 4 小时的效率约束。")
    rows20 = [
        ["廖子洋", "202310060104（04）", "数据集获取、质量审计与去重、6∶2∶2 分层划分与类别映射；数据增强与 DataLoader 实现；FruitLeNet 基线模型设计与训练；报告第二、三章初稿撰写"],
        ["贺林轩", "202310060108（08）", "ResNet-18 自实现与预训练权重加载、迁移学习方案；训练引擎（早停、AMP、检查点、OOM 降级）与配置系统；评估与误差分析、可视化图表；报告统稿与排版生成"],
        ["李佳俊", "202310060125（25）", "超参数与消融对比实验的设计与执行；测试集指标统计与对比表整理；推理程序与健壮性测试；README、依赖清单与提交材料整理"],
        ["全体成员", "—", "课题方案设计、实验结果讨论与结论归纳、报告交叉校对与最终定稿"],
    ]
    add_caption(doc, "表 20  小组分工", keep_with_next=True)
    add_table(doc, ["姓名", "学号（后两位）", "承担的工作"], rows20, col_widths=[0.72, 1.08, 4.00],
              col_align=["center", "center", "left"], font_size=8.6, header_font_size=8.8)

    add_heading2(doc, "6.2 存在问题与不足")
    add_para(doc, "（1）**数据规模有限、类内噪声较大。** 去重后仅 3131 张、10 个类别，且来源于网络收集：部分图像带有文字水印、边框拼图或插画风格，部分类别同时包含整果、切片、果盘、果树挂果与白底商品图等多种表现形式，标注以“整张图片的主水果”为准，存在少量语义模糊样本；这既限制了从零训练模型的精度上限，也使部分误判样本本身存在争议。")
    add_para(doc, "（2）**轻度类别不平衡与测试集规模偏小。** 最多的猕猴桃（335 张）与最少的菠萝（256 张）之比约 1.31，测试集中苹果、菠萝各仅 51～52 张，少数类每错 1 张就会使召回率变化约 2 个百分点，因此类别层面指标存在较大的统计波动；验证集仅 626 张（单张对应 0.16 个百分点），也造成了选型时相邻轮次与相邻配置之间 0.3～0.8 个百分点的差异噪声。")
    add_para(doc, "（3）**相似类别与切片形态仍是主要误差来源。** 主模型的误判集中在少数类别对（如圆形橙红色水果之间、切片后颜色相似的水果之间、长条形黄色水果之间），说明仅依靠整图级别的颜色与轮廓特征，难以区分外观高度相似的类别或已失去整体形态的切片图像；本设计尚未使用细粒度局部特征或注意力机制。")
    add_para(doc, "（4）**模型与部署方面的限制。** ResNet-18 参数量 11.18 M、MACs 1.81 G，虽在 RTX 4050 上推理仅需数毫秒，但在纯 CPU 上单张时延约 " + f"{cmp.loc['resnet18_finetune', 'cpu_batch1_ms']:.0f} ms" + "，难以直接部署到低成本嵌入式分拣设备；本设计也未尝试知识蒸馏、剪枝、量化或 ONNX/TensorRT 等部署优化。此外，模型只输出 10 个粗类别，未涉及品种、成熟度、缺陷与遮挡堆叠等更接近实际分拣场景的任务。")
    add_para(doc, "（5）**实验设置的局限。** 对照实验统一采用最多 15 轮、早停耐心 5 的预算，且每个配置只用一个随机种子运行一次，未做多种子重复实验与显著性检验；测试集仅用于报告结果而未做交叉验证，因此对比表中的小幅差异（< 1 个百分点）应谨慎解读。")

    add_heading2(doc, "6.3 后续改进方向")
    add_para(doc, "（1）**扩充与清洗数据。** 采集更多真实分拣线场景图像（含遮挡、堆叠、不同光照与包装），对现有数据进行二次人工复核以剔除争议样本；可先用 Fruits-360[12] 等更大规模水果数据集进行预训练，再在本任务上微调。")
    add_para(doc, "（2）**类别平衡与困难样本挖掘。** 对少数类采用过采样、类别加权交叉熵或焦点损失（Focal Loss），并对误判样本与低置信度样本进行有针对性的补充采集；验证集可按类别分层扩大，以降低选型波动。")
    add_para(doc, "（3）**更强的数据增强与正则化。** 在现有增强基础上引入 Mixup[15]、CutMix、RandAugment、随机擦除（RandomErasing）与测试时增强（TTA），并结合多种子集成或模型集成进一步提升准确率与鲁棒性。")
    add_para(doc, "（4）**模型结构改进与可解释性。** 在 ResNet-18 中引入注意力模块（如 SE、CBAM）或改用 ConvNeXt、Vision Transformer 等更强主干；使用 Grad-CAM[14] 生成类激活热图，直观展示模型关注区域，辅助分析高置信度误判的成因。")
    add_para(doc, "（5）**轻量化与部署优化。** 面向无 GPU 的分拣终端，可改用 MobileNetV3、ShuffleNet 等轻量网络，或以 ResNet-18 为教师模型做知识蒸馏与通道剪枝，再结合 INT8 量化、ONNX Runtime / TensorRT 加速；同时将推理程序封装为带批量处理与置信度阈值人工复核机制的本地服务。")
    add_para(doc, "（6）**扩展任务与系统闭环。** 由 10 类粗分类扩展到细分品种、成熟度分级与缺陷检测的多任务学习，并收集线上误判样本回流训练，形成“数据—模型—评估—部署—回流”的闭环迭代。")


# ===========================================================================
# 参考文献
# ===========================================================================
REFERENCES = [
    "LeCun Y, Bottou L, Bengio Y, et al. Gradient-based learning applied to document recognition[J]. Proceedings of the IEEE, 1998, 86(11): 2278-2324.",
    "Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2012: 1097-1105.",
    "Deng J, Dong W, Socher R, et al. ImageNet: A large-scale hierarchical image database[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2009: 248-255.",
    "He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.",
    "Ioffe S, Szegedy C. Batch normalization: Accelerating deep network training by reducing internal covariate shift[C]//International Conference on Machine Learning (ICML). 2015: 448-456.",
    "Srivastava N, Hinton G, Krizhevsky A, et al. Dropout: A simple way to prevent neural networks from overfitting[J]. Journal of Machine Learning Research, 2014, 15(1): 1929-1958.",
    "Szegedy C, Vanhoucke V, Ioffe S, et al. Rethinking the inception architecture for computer vision[C]//IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 2818-2826.",
    "Loshchilov I, Hutter F. Decoupled weight decay regularization[C]//International Conference on Learning Representations (ICLR). 2019.",
    "Loshchilov I, Hutter F. SGDR: Stochastic gradient descent with warm restarts[C]//International Conference on Learning Representations (ICLR). 2017.",
    "Micikevicius P, Narang S, Alben J, et al. Mixed precision training[C]//International Conference on Learning Representations (ICLR). 2018.",
    "Paszke A, Gross S, Massa F, et al. PyTorch: An imperative style, high-performance deep learning library[C]//Advances in Neural Information Processing Systems (NeurIPS). 2019: 8024-8035.",
    "Muresan H, Oltean M. Fruit recognition from images using deep learning[J]. Acta Universitatis Sapientiae, Informatica, 2018, 10(1): 26-42.",
    "Abdul Nabi K. Fruit classification (10 class)[DB/OL]. Kaggle, 2022. https://www.kaggle.com/datasets/karimabdulnabi/fruit-classification10-class.",
    "Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization[C]//IEEE International Conference on Computer Vision (ICCV). 2017: 618-626.",
    "Zhang H, Cisse M, Dauphin Y N, et al. mixup: Beyond empirical risk minimization[C]//International Conference on Learning Representations (ICLR). 2018.",
    "Kingma D P, Ba J. Adam: A method for stochastic optimization[C]//International Conference on Learning Representations (ICLR). 2015.",
]


def refs(doc, D):
    add_heading1(doc, "参考文献")
    for i, r in enumerate(REFERENCES, 1):
        p = add_para(doc, f"[{i}] {r}", size=10.5, indent=False, align="justify", space_after=2, line_spacing=1.25)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)


# ===========================================================================
# 主流程
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="生成课程设计报告 docx 并导出 PDF")
    ap.add_argument("--no-pdf", action="store_true", help="只生成 docx，不调用 Word 导出 PDF（目录页码不更新）")
    args = ap.parse_args()

    D = load_results()
    doc = reset_template(TEMPLATE)
    for fn in (ch1, ch2, ch3, ch4, ch5, ch6, refs):
        fn(doc, D)
    finalize_template(doc)
    # 模板正文页脚是一个固定宽度 4.55 pt 的浮动文本框，两位数及以上页码会被截断为一位；
    # 这里替换为普通的居中“— 第 X 页 —”PAGE 域页脚，保证多页页码完整显示。
    add_page_number_footer(doc.sections[1])

    cp = doc.core_properties
    cp.title = "基于卷积神经网络的水果图像分类——课程设计报告"
    cp.author = "廖子洋、贺林轩、李佳俊"
    cp.subject = "深度学习课程设计"
    cp.keywords = "卷积神经网络; 水果分类; ResNet-18; 迁移学习; 数据增强; 误差分析"
    cp.comments = "湖南工程学院 计算科学与电子学院 深度学习课程设计"

    titles = toc_titles(doc)
    tmp_docx = LOG_DIR / "_report_pass1.docx"
    tmp_pdf = LOG_DIR / "_report_pass1.pdf"
    doc.save(str(tmp_docx))
    if not args.no_pdf:
        docx_to_pdf(tmp_docx, tmp_pdf)
        pages, body_start = locate_heading_pages(tmp_pdf, titles)
        print("目录页码：", list(zip(titles, pages)))
        set_toc_pages(doc, pages)
    doc.save(str(OUT_DOCX))
    print("已保存 docx：", OUT_DOCX)
    if not args.no_pdf:
        # Word COM 对含中文文件名的目标偶发打开/导出失败，先复制为 ASCII 临时文件名导出再改名
        import shutil
        tmp_export_docx = LOG_DIR / "_report_export.docx"
        tmp_export_pdf = LOG_DIR / "_report_export.pdf"
        shutil.copyfile(OUT_DOCX, tmp_export_docx)
        docx_to_pdf(tmp_export_docx, tmp_export_pdf)
        if OUT_PDF.exists():
            OUT_PDF.unlink()
        shutil.move(str(tmp_export_pdf), str(OUT_PDF))
        print("已导出 PDF：", OUT_PDF)
        import fitz
        pdf = fitz.open(str(OUT_PDF))
        print(f"PDF 共 {len(pdf)} 页；正文起始于绝对第 {body_start + 1} 页")
        pdf.close()
        for f in (tmp_docx, tmp_pdf, tmp_export_docx, tmp_export_pdf):
            try:
                f.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()

