# -*- coding: utf-8 -*-
"""步骤 5：性能评估与误差分析模块。

对两个主模型（验证集最优检查点）在测试集上计算：
  总体准确率、Top-3 准确率、各类别精确率/召回率/F1、宏平均与加权平均、混淆矩阵、
  错误率最高的类别组合、典型误判样本（>=5 个）、预测置信度分布；
并统计参数量、MACs、训练耗时与推理速度，生成对比表与全部评估图表。

输出
----
outputs/results/test_metrics_{run}.json / per_class_{run}.csv / confusion_matrix_{run}.csv
outputs/results/confusion_pairs_{run}.csv / misclassified_{run}.csv / error_cases_{run}.csv
outputs/results/confidence_stats_{run}.json / latency.json / model_comparison.csv
outputs/figures/fig09_train_curves_resnet18.png, fig10_train_curves_fruitlenet.png,
               fig11_class_metrics.png, fig12_confusion_matrix_resnet18.png,
               fig13_confusion_matrix_fruitlenet.png, fig14_error_samples.png,
               fig15_confidence_distribution.png, fig17_model_comparison.png
运行：python 05_evaluate.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (classification_report, confusion_matrix, precision_recall_fscore_support)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import (PROCESSED_DIR, FIG_DIR, RES_DIR, MODEL_DIR, CLASS_NAMES, DISPLAY_NAMES, zh_label,
                    BASE_DIR)
from viz_style import (apply_style, savefig, panel_title, BLUE, ORANGE, AQUA, CRITICAL, GOOD, VIOLET,
                       TEXT_PRIMARY, TEXT_SECONDARY, GRID, SEQ_BLUE)
from data_utils import build_dataloaders
from engine import load_checkpoint_model, resolve_device, evaluate
from models import build_model, profile_model, count_parameters

apply_style()

MAIN_MODELS = {
    "resnet18_finetune": {"label": "ResNet-18 迁移学习（主模型）", "color": BLUE, "short": "ResNet-18"},
    "fruitlenet": {"label": "FruitLeNet 小型 CNN（基线）", "color": ORANGE, "short": "FruitLeNet"},
}


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def analyze_predictions(name, probs, targets, paths, class_names, criterion_loss=None):
    """由概率矩阵与真实标签计算全部评估指标与表格。"""
    n_cls = len(class_names)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    top3_idx = np.argsort(-probs, axis=1)[:, :3]
    top3_acc = float(np.mean([t in row for t, row in zip(targets, top3_idx)]))
    acc = float((preds == targets).mean())
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=list(range(n_cls)), zero_division=0)
    macro = precision_recall_fscore_support(targets, preds, labels=list(range(n_cls)),
                                            average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(targets, preds, labels=list(range(n_cls)),
                                               average="weighted", zero_division=0)
    cm = confusion_matrix(targets, preds, labels=list(range(n_cls)))

    per_class = pd.DataFrame({
        "class": class_names, "class_zh": [DISPLAY_NAMES[c] for c in class_names],
        "precision": precision, "recall": recall, "f1": f1, "support": support,
    })
    per_class.to_csv(RES_DIR / f"per_class_{name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        RES_DIR / f"confusion_matrix_{name}.csv", encoding="utf-8-sig")

    # 错误率最高的类别组合：真实类 i 被误判为 j 的数量 / 真实类 i 的样本数
    pairs = []
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": class_names[i], "pred": class_names[j], "count": int(cm[i, j]),
                              "true_total": int(cm[i].sum()), "rate_of_true": float(cm[i, j] / cm[i].sum()),
                              "pred_total": int(cm[:, j].sum()), "rate_of_pred": float(cm[i, j] / cm[:, j].sum())})
    pairs_df = pd.DataFrame(pairs).sort_values(["count", "rate_of_true"], ascending=False)
    pairs_df.to_csv(RES_DIR / f"confusion_pairs_{name}.csv", index=False, encoding="utf-8-sig")

    # 全部误判样本明细
    wrong_idx = np.where(preds != targets)[0]
    err_rows = []
    for k in wrong_idx:
        order = np.argsort(-probs[k])
        err_rows.append({
            "relpath": paths[k], "true": class_names[targets[k]], "pred": class_names[preds[k]],
            "confidence": float(conf[k]),
            "second": class_names[order[1]], "second_conf": float(probs[k, order[1]]),
            "true_prob": float(probs[k, targets[k]]),
            "top3": "|".join(f"{class_names[i]}:{probs[k, i]:.3f}" for i in order[:3]),
        })
    err_df = pd.DataFrame(err_rows).sort_values("confidence", ascending=False)
    err_df.to_csv(RES_DIR / f"misclassified_{name}.csv", index=False, encoding="utf-8-sig")

    # 置信度统计
    conf_stats = {
        "n_test": int(len(targets)), "n_correct": int((preds == targets).sum()), "n_wrong": int(len(wrong_idx)),
        "acc": acc, "top3_acc": top3_acc, "loss": criterion_loss,
        "correct_conf_mean": float(conf[preds == targets].mean()),
        "correct_conf_median": float(np.median(conf[preds == targets])),
        "wrong_conf_mean": float(conf[preds != targets].mean()) if len(wrong_idx) else None,
        "wrong_conf_median": float(np.median(conf[preds != targets])) if len(wrong_idx) else None,
        "wrong_conf_max": float(conf[preds != targets].max()) if len(wrong_idx) else None,
        "wrong_high_conf_count_ge_0.9": int(((conf >= 0.9) & (preds != targets)).sum()),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
    }
    metrics = {
        **conf_stats, "class_names": class_names,
        "per_class": per_class.to_dict("records"),
        "confusion_matrix": cm.tolist(),
        "top_confused_pairs": pairs_df.head(8).to_dict("records"),
    }
    (RES_DIR / f"test_metrics_{name}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"preds": preds, "conf": conf, "top3_idx": top3_idx, "cm": cm, "per_class": per_class,
            "pairs": pairs_df, "errors": err_df, "metrics": metrics,
            "report_txt": classification_report(targets, preds, labels=list(range(n_cls)),
                                                target_names=class_names, digits=4, zero_division=0)}


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------
def fig_train_curves(run_name, fname):
    hist = json.loads((RES_DIR / f"history_{run_name}.json").read_text(encoding="utf-8"))
    ep = hist["epoch"]
    best_ep = hist["best"]["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    # (a) 损失曲线
    ax = axes[0]
    ax.plot(ep, hist["train_loss"], color=BLUE, marker="o", markersize=3.5, label="训练集损失")
    ax.plot(ep, hist["val_loss"], color=ORANGE, marker="s", markersize=3.5, label="验证集损失")
    ax.axvline(best_ep, color="#bdbdbd", linestyle="--", linewidth=1.2, zorder=0)
    ylo, yhi = ax.get_ylim()
    ax.text(best_ep + 0.3, ylo + (yhi - ylo) * 0.04, f"最佳轮次 {best_ep}", fontsize=8.5,
            color=TEXT_SECONDARY, va="bottom")
    ax.set_xlabel("训练轮次 (epoch)"); ax.set_ylabel("交叉熵损失")
    ax.legend(loc="upper right")
    panel_title(ax, "(a) 训练 / 验证损失曲线")
    # (b) 准确率曲线
    ax = axes[1]
    ax.plot(ep, [v * 100 for v in hist["train_acc"]], color=BLUE, marker="o", markersize=3.5, label="训练集准确率")
    ax.plot(ep, [v * 100 for v in hist["val_acc"]], color=ORANGE, marker="s", markersize=3.5, label="验证集准确率")
    ax.scatter([best_ep], [hist["best"]["val_acc"] * 100], s=60, facecolor="white", edgecolor=ORANGE,
               linewidth=1.6, zorder=5)
    ax.annotate(f"最佳 val_acc={hist['best']['val_acc'] * 100:.2f}%\n(第 {best_ep} 轮)",
                xy=(best_ep, hist["best"]["val_acc"] * 100),
                xytext=(max(1, best_ep - len(ep) * 0.42), max(40, hist["best"]["val_acc"] * 100 - 16)),
                fontsize=8.8, color=TEXT_PRIMARY,
                arrowprops=dict(arrowstyle="->", color=TEXT_SECONDARY, lw=0.9))
    ax.set_xlabel("训练轮次 (epoch)"); ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    panel_title(ax, "(b) 训练 / 验证准确率曲线")
    fig.tight_layout()
    savefig(fig, FIG_DIR / fname)


def fig_class_metrics(per_class, run_label, fname):
    n = len(per_class)
    y = np.arange(n)[::-1]
    h = 0.26
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    for k, (col, color, lab) in enumerate([("precision", BLUE, "精确率 Precision"),
                                           ("recall", ORANGE, "召回率 Recall"),
                                           ("f1", AQUA, "F1 值")]):
        vals = per_class[col].to_numpy() * 100
        bars = ax.barh(y + (1 - k) * h, vals, height=h * 0.9, color=color, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.3,
                    color=TEXT_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels([zh_label(c) for c in per_class["class"]], fontsize=9.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("指标取值（%）")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.13), fontsize=9.2)
    ax.set_title(f"测试集各类别精确率 / 召回率 / F1（{run_label}）", loc="left", fontsize=12,
                 fontweight="bold", pad=10)
    savefig(fig, FIG_DIR / fname)


def fig_confusion(cm, class_names, run_label, fname):
    n = len(class_names)
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row_sum, 1)
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(norm, cmap=SEQ_BLUE, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v == 0:
                continue
            pct = norm[i, j] * 100
            color = "white" if norm[i, j] > 0.55 else TEXT_PRIMARY
            ax.text(j, i, f"{v}\n({pct:.0f}%)" if i != j else f"{v}\n{pct:.0f}%",
                    ha="center", va="center", fontsize=8.2, color=color,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([zh_label(c) for c in class_names], rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels([zh_label(c) for c in class_names], fontsize=9)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("按真实类别归一化的比例（颜色越深表示占比越高）", fontsize=9)
    cb.ax.tick_params(labelsize=8.5)
    ax.set_title(f"测试集混淆矩阵（{run_label}，n={int(cm.sum())}；格内为样本数，括号内为占真实类别的比例）",
                 loc="left", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    savefig(fig, FIG_DIR / fname)


def select_error_cases(err_df, k=8):
    """从误判样本中挑选 k 个典型样本：优先高置信度误判，同时保证 (真实,预测) 组合与真实类别尽量分散。"""
    picked, pair_count, class_count = [], {}, {}
    for _, r in err_df.iterrows():
        pair = (r["true"], r["pred"])
        if pair_count.get(pair, 0) >= 1:
            continue
        if class_count.get(r["true"], 0) >= 2:
            continue
        picked.append(r)
        pair_count[pair] = pair_count.get(pair, 0) + 1
        class_count[r["true"]] = class_count.get(r["true"], 0) + 1
        if len(picked) >= k:
            break
    # 若不够 k 个再放宽组合限制
    if len(picked) < k:
        for _, r in err_df.iterrows():
            if len(picked) >= k:
                break
            if any((p["relpath"] == r["relpath"]) for p in picked):
                continue
            picked.append(r)
    return pd.DataFrame(picked)


def fig_error_samples(err_cases, name, fname):
    n = len(err_cases)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    cell = 2.25
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * cell + 0.2, nrows * (cell + 0.45) + 0.2))
    axes = np.atleast_2d(axes)
    for k in range(nrows * ncols):
        ax = axes[k // ncols, k % ncols]
        ax.axis("off")
        if k >= n:
            continue
        r = err_cases.iloc[k]
        img = Image.open(PROCESSED_DIR / r["relpath"]).convert("RGB")
        ax.imshow(img)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=CRITICAL,
                               linewidth=2.2, clip_on=False))
        ax.set_title(f"#{k + 1} 真实: {DISPLAY_NAMES[r['true']]}  预测: {DISPLAY_NAMES[r['pred']]}\n"
                     f"置信度 {r['confidence']:.3f}  |  真实类概率 {r['true_prob']:.4f}",
                     fontsize=8.6, color=TEXT_PRIMARY, pad=5)
    fig.suptitle("典型误判样本（测试集，边框标红；标题给出真实类别、预测类别与预测置信度）",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.2)
    savefig(fig, FIG_DIR / fname)


def fig_confidence(probs, targets, preds, conf, run_label, fname):
    correct = preds == targets
    c_conf, w_conf = conf[correct], conf[~correct]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    ax = axes[0]
    bins = np.linspace(0.0, 1.0, 41)
    ax.hist(c_conf, bins=bins, color=BLUE, alpha=0.85, label=f"预测正确（n={len(c_conf)}）",
            edgecolor="white", linewidth=0.6, zorder=3)
    ax.hist(w_conf, bins=bins, color=CRITICAL, alpha=0.75, label=f"预测错误（n={len(w_conf)}）",
            edgecolor="white", linewidth=0.6, zorder=4)
    ax.axvline(np.median(c_conf), color=BLUE, linestyle="--", linewidth=1.2, zorder=5)
    ymax = ax.get_ylim()[1]
    ax.annotate(f"正确样本置信度中位数 {np.median(c_conf):.3f}", xy=(np.median(c_conf), ymax * 0.52),
                xytext=(0.02, 0.95), textcoords="axes fraction", fontsize=8.4, color=TEXT_PRIMARY,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    if len(w_conf):
        ax.axvline(np.median(w_conf), color=CRITICAL, linestyle="--", linewidth=1.2, zorder=5)
        ax.annotate(f"错误样本置信度中位数 {np.median(w_conf):.3f}", xy=(np.median(w_conf), ymax * 0.08),
                    xytext=(0.02, 0.50), textcoords="axes fraction", fontsize=8.4, color=TEXT_PRIMARY,
                    arrowprops=dict(arrowstyle="->", color=CRITICAL, lw=0.9))
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Top-1 预测置信度（Softmax 最大概率）"); ax.set_ylabel("样本数量（张）")
    ax.legend(loc="upper left", fontsize=8.4, bbox_to_anchor=(0.01, 0.80))
    panel_title(ax, "(a) 正确 / 错误预测的置信度分布")

    ax = axes[1]
    edges = np.linspace(0.0, 1.0, 11)
    centers, accs, counts = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf >= a) & (conf < b + (1e-9 if b == 1.0 else 0))
        centers.append((a + b) / 2)
        accs.append(correct[m].mean() * 100 if m.sum() else np.nan)
        counts.append(int(m.sum()))
    bars = ax.bar(centers, [0 if np.isnan(a) else a for a in accs], width=(edges[1] - edges[0]) * 0.82,
                  color=BLUE, zorder=3)
    for b, a, c in zip(bars, accs, counts):
        if c == 0:
            continue
        av = 0 if np.isnan(a) else a
        ax.text(b.get_x() + b.get_width() / 2, av + 2.0, f"{av:.0f}%", ha="center", va="bottom",
                fontsize=8, color=TEXT_PRIMARY)
        ax.text(b.get_x() + b.get_width() / 2, 4.0 if av >= 14 else av + 9.5, f"n={c}", ha="center",
                va="bottom", fontsize=7.2, color="white" if av >= 14 else TEXT_SECONDARY)
    ax.plot([0, 1], [0, 100], linestyle="--", color=TEXT_SECONDARY, linewidth=1.0, zorder=4,
            label="理想校准线（准确率 = 置信度）")
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0, 108)
    ax.set_xlabel("置信度区间"); ax.set_ylabel("该区间内的实际准确率（%）")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92, facecolor="white", edgecolor="none")
    panel_title(ax, "(b) 各置信度区间的实际准确率")
    fig.tight_layout()
    savefig(fig, FIG_DIR / fname)


def fig_model_comparison(comp, lat, fname):
    comp = comp.reset_index(drop=True)
    runs = list(comp["run"])
    labels = [MAIN_MODELS[r]["short"] for r in runs]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    # (a) 准确率分组柱状图：颜色按指标分配（指标是“系列”），模型分组
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.25
    series = [("val_acc", "验证集最优准确率", BLUE), ("test_acc", "测试集 Top-1 准确率", ORANGE),
              ("test_top3_acc", "测试集 Top-3 准确率", AQUA)]
    for i, (col, lab, c) in enumerate(series):
        vals = comp[col].to_numpy() * 100
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.88, color=c, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", fontsize=8.0,
                    color=TEXT_PRIMARY)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 114); ax.set_ylabel("准确率（%）")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.13), fontsize=8.0)
    panel_title(ax, "(a) 准确率对比")
    # (b) 参数量（百万个）
    ax = axes[1]
    params_m = comp["total_params"].to_numpy() / 1e6
    bars = ax.bar(x, params_m, width=0.5, color=[MAIN_MODELS[r]["color"] for r in runs], zorder=3)
    for b, v in zip(bars, params_m):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.2f} M", ha="center", fontsize=8.4,
                color=TEXT_PRIMARY)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("参数量（百万个）"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(params_m) * 1.2)
    panel_title(ax, "(b) 参数量对比")
    # (c) GPU 推理时延
    ax = axes[2]
    for i, (key, lab, c) in enumerate([("gpu_batch1_ms", "batch=1（单张）", BLUE),
                                        ("gpu_batch32_ms", "batch=32（批量）", ORANGE)]):
        vals = [lat[r][key] for r in runs]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, width=0.32, color=c, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", fontsize=8.0,
                    color=TEXT_PRIMARY)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("GPU 平均单张推理时延（ms / 张）"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(lat[r]["gpu_batch1_ms"] for r in runs) * 1.3)
    ax.legend(loc="upper right", fontsize=8.0)
    panel_title(ax, "(c) GPU 推理时延对比")
    fig.tight_layout()
    savefig(fig, FIG_DIR / fname)


def fig_ablation(fname="fig16_ablation_results.png"):
    """消融实验图：5 个分组哑铃图（验证/测试准确率）+ 全部实验的验证-测试一致性散点图。"""
    path = RES_DIR / "ablation_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    groups = [
        ("lr", "(a) 学习率", ["A1", "R0", "A3", "A4"], ["lr=1e-4", "lr=3e-4 (R0)", "lr=1e-3", "lr=3e-3"], False),
        ("batch", "(b) 批大小", ["B1", "R0", "B3"], ["batch=16", "batch=32", "batch=64"], False),
        ("opt", "(c) 优化器与正则化", ["R0", "C2", "C1", "C3", "C4", "C5"],
         ["AdamW(参考)", "Adam", "SGD+M", "wd=1e-2", "无标签平滑", "Dropout0.3"], False),
        ("aug", "(d) 数据增强", ["D0", "D1", "D2", "R0", "D4"],
         ["无增强", "翻转", "裁剪+翻转+旋转", "完整增强(full)", "强增强(strong)"], False),
        ("pre", "(e) 预训练与冻结策略", ["E1", "E2", "E3", "R0"],
         ["ResNet从头训练", "冻结骨干", "FruitLeNet基线", "预训练全微调"], False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    axes = axes.flatten()
    for k, (g, title, ids, labels, is_log) in enumerate(groups):
        ax = axes[k]
        sub = df.set_index("exp_id")
        ys = np.arange(len(ids))[::-1]
        vals_v = np.array([sub.loc[i, "val_acc"] * 100 for i in ids])
        vals_t = np.array([sub.loc[i, "test_acc"] * 100 for i in ids])
        for y, v, xx in zip(ys, vals_v, vals_t):
            ax.plot([v, xx], [y, y], color="#c9c9c9", linewidth=1.6, zorder=1)
        ax.scatter(vals_v, ys, s=46, color=BLUE, zorder=3, label="验证集准确率",
                   edgecolors="white", linewidths=1.0)
        ax.scatter(vals_t, ys, s=46, color=ORANGE, zorder=3, label="测试集准确率",
                   edgecolors="white", linewidths=1.0)
        lo = min(vals_v.min(), vals_t.min())
        hi = max(vals_v.max(), vals_t.max())
        pad = max(1.2, (hi - lo) * 0.25)
        ax.set_xlim(lo - pad, hi + pad)
        for y, v, xx in zip(ys, vals_v, vals_t):
            ax.text(v, y + 0.24, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color=BLUE)
            ax.text(xx, y - 0.26, f"{xx:.1f}", ha="center", va="top", fontsize=7.6, color="#b4530f")
        ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=8.6)
        ax.set_ylim(-0.6, len(ids) - 0.4)
        ax.set_xlabel("准确率（%）", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        panel_title(ax, title)
        if k == 0:
            ax.legend(loc="lower right", fontsize=8.0)
    # (f) 全部实验验证-测试一致性
    ax = axes[5]
    vv, tt = df["val_acc"].to_numpy() * 100, df["test_acc"].to_numpy() * 100
    ax.scatter(vv, tt, s=42, color=VIOLET, zorder=3, edgecolors="white", linewidths=1.0)
    lim_lo, lim_hi = min(vv.min(), tt.min()) - 2, max(vv.max(), tt.max()) + 1.5
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color=TEXT_SECONDARY, linewidth=1.0)
    rng = lim_hi - lim_lo
    ax.text(lim_lo + rng * 0.64, lim_lo + rng * 0.16, "虚线：测试准确率 = 验证准确率", ha="center", fontsize=8.2,
            color=TEXT_SECONDARY)
    if len(df):
        best = df.loc[df["val_acc"].idxmax()]
        ax.annotate(f"验证集最优：{best['exp_id']}", xy=(best["val_acc"] * 100, best["test_acc"] * 100),
                    xytext=(best["val_acc"] * 100 - 15, best["test_acc"] * 100 - 6.5), fontsize=8.4,
                    color=TEXT_PRIMARY, arrowprops=dict(arrowstyle="->", color=TEXT_SECONDARY, lw=0.8))
    ax.set_xlim(lim_lo, lim_hi); ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("验证集最佳准确率（%）"); ax.set_ylabel("测试集准确率（%）")
    panel_title(ax, "(f) 全部实验的验证 / 测试准确率一致性")
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    savefig(fig, FIG_DIR / fname)


# ---------------------------------------------------------------------------
# 推理速度与模型复杂度
# ---------------------------------------------------------------------------
def measure_latency(model, device, image_size=224, batch_size=1, n_runs=100, warmup=20):
    model.eval()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return dt / (n_runs * batch_size) * 1000.0


def main():
    device = resolve_device("auto")
    cpu = torch.device("cpu")
    latency = {}
    comp_rows = []
    for run in MAIN_MODELS:
        ckpt = MODEL_DIR / f"{run}_best.pth"
        if not ckpt.exists():
            print(f"[跳过] 未找到主模型权重 {ckpt}")
            continue
        print(f"\n===== 评估 {run} =====")
        model, meta = load_checkpoint_model(ckpt, device)
        cfg = dict(meta["config"])
        cfg["device"] = "auto"
        loaders, class_names = build_dataloaders(cfg, batch_size=64)
        # 测试集评估（无平滑交叉熵 + 详细概率）
        criterion = torch.nn.CrossEntropyLoss()
        res = evaluate(model, loaders["test"], criterion, device, num_classes=cfg["num_classes"],
                       return_details=True)
        ana = analyze_predictions(run, res["probs"], res["targets"], res["paths"], class_names,
                                  criterion_loss=float(res["loss"]))
        m = ana["metrics"]
        print(f"测试集 n={m['n_test']}  acc={m['acc']:.4f}  top3={m['top3_acc']:.4f}  loss={m['loss']:.4f}")
        print(f"宏平均 P/R/F1 = {m['macro_precision']:.4f}/{m['macro_recall']:.4f}/{m['macro_f1']:.4f}"
              f"   加权 F1 = {m['weighted_f1']:.4f}")
        print("错误率最高的类别组合：")
        for p in m["top_confused_pairs"][:5]:
            print(f"  {p['true']} → {p['pred']}: {p['count']} 张（占真实类 {p['rate_of_true'] * 100:.1f}%）")
        (RES_DIR / f"classification_report_{run}.txt").write_text(ana["report_txt"], encoding="utf-8")

        hist = json.loads((RES_DIR / f"history_{run}.json").read_text(encoding="utf-8"))
        # 复杂度剖析（CPU 上前向即可）
        rows, summ = profile_model(model, input_size=(3, cfg["image_size"], cfg["image_size"]), device="cpu")
        model.to(device)                 # profile_model 结束时模型在 CPU 上，测时延前移回 GPU
        (RES_DIR / f"model_profile_{run}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")
        # 时延
        lat = {
            "gpu_batch1_ms": measure_latency(model, device, cfg["image_size"], 1, 150, 30),
            "gpu_batch32_ms": measure_latency(model, device, cfg["image_size"], 32, 60, 20),
            "cpu_batch1_ms": measure_latency(model.to(cpu), cpu, cfg["image_size"], 1, 20, 5),
            "device": str(device), "weights_mb": round(ckpt.stat().st_size / 1024 ** 2, 2),
        }
        model.to(device)
        latency[run] = lat
        comp_rows.append({
            "run": run, "model_label": MAIN_MODELS[run]["label"], "model": meta["model_name"],
            "pretrained": bool(cfg.get("pretrained")), "freeze_backbone": bool(cfg.get("freeze_backbone")),
            "total_params": hist["total_params"], "trainable_params": hist["trainable_params"],
            "macs_m": summ["macs_m"], "flops_g": summ["flops_g"], "final_rf": summ["final_rf"],
            "input_size": cfg["image_size"],
            "best_epoch": hist["best"]["epoch"], "epochs_run": hist["epochs_run"],
            "val_acc": hist["best"]["val_acc"], "val_loss": hist["best"]["val_loss"],
            "test_acc": m["acc"], "test_top3_acc": m["top3_acc"], "test_loss": m["loss"],
            "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "train_time_sec": hist["total_time_sec"], "avg_epoch_time_sec": hist["avg_epoch_time_sec"],
            "gpu_batch1_ms": lat["gpu_batch1_ms"], "gpu_batch32_ms": lat["gpu_batch32_ms"],
            "cpu_batch1_ms": lat["cpu_batch1_ms"], "weights_mb": lat["weights_mb"],
            "batch_size": cfg["batch_size"], "epochs_planned": cfg["epochs"],
            "optimizer": cfg["optimizer"], "lr": cfg["lr"], "weight_decay": cfg["weight_decay"],
            "scheduler": cfg["scheduler"], "label_smoothing": cfg["label_smoothing"], "aug": cfg["aug"],
            "seed": cfg["seed"], "amp": bool(cfg.get("amp")),
        })
        # 图表
        if run == "resnet18_finetune":
            fig_train_curves(run, "fig09_train_curves_resnet18.png")
            fig_class_metrics(ana["per_class"], MAIN_MODELS[run]["label"], "fig11_class_metrics.png")
            fig_confusion(ana["cm"], class_names, MAIN_MODELS[run]["label"], "fig12_confusion_matrix_resnet18.png")
            err_cases = select_error_cases(ana["errors"], 8)
            err_cases.to_csv(RES_DIR / f"error_cases_{run}.csv", index=False, encoding="utf-8-sig")
            fig_error_samples(err_cases, run, "fig14_error_samples.png")
            fig_confidence(res["probs"], res["targets"], ana["preds"], ana["conf"],
                           MAIN_MODELS[run]["label"], "fig15_confidence_distribution.png")
        elif run == "fruitlenet":
            fig_train_curves(run, "fig10_train_curves_fruitlenet.png")
            fig_confusion(ana["cm"], class_names, MAIN_MODELS[run]["label"], "fig13_confusion_matrix_fruitlenet.png")

    (RES_DIR / "latency.json").write_text(json.dumps(latency, ensure_ascii=False, indent=2), encoding="utf-8")
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(RES_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    if len(comp) == 2:
        fig_model_comparison(comp, latency, "fig17_model_comparison.png")
    fig_ablation()
    print("\n模型对比表已写入 outputs/results/model_comparison.csv")
    if len(comp):
        print(comp[["run", "total_params", "macs_m", "val_acc", "test_acc", "macro_f1",
                    "train_time_sec", "gpu_batch1_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
