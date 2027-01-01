# -*- coding: utf-8 -*-
"""步骤 2：数据分析模块 —— 生成类别样本示例、类别分布、图像尺寸分布、去重示例与数据增强对比图。

输入：dataset/split_manifest.csv、dataset/audit_records.csv、dataset/class_distribution.csv、
      dataset/processed/
输出：outputs/figures/fig02_class_samples.png
      outputs/figures/fig03_class_distribution.png
      outputs/figures/fig04_image_size_distribution.png
      outputs/figures/fig05_duplicate_examples.png
      outputs/figures/fig06_preprocess_augmentation.png
      outputs/results/data_analysis.json

运行：python 02_analyze_data.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import (DATASET_DIR, PROCESSED_DIR, FIG_DIR, RES_DIR, CLASS_NAMES, DISPLAY_NAMES, zh_label,
                    NORM_MEAN, NORM_STD, MIN_SIDE)
from viz_style import (apply_style, savefig, panel_title, SERIES, BLUE, ORANGE, AQUA, CRITICAL,
                       TEXT_PRIMARY, TEXT_SECONDARY, GRID, SEQ_BLUE)
from data_utils import build_eval_transform, build_train_transform, denormalize

apply_style()


# ---------------------------------------------------------------------------
# 图 2：各类别典型样本示例
# ---------------------------------------------------------------------------
def fig_class_samples(n_cols=5):
    n_cls = len(CLASS_NAMES)
    cell = 1.5
    fig, axes = plt.subplots(n_cls, n_cols, figsize=(n_cols * cell + 0.9, n_cls * cell))
    for r, cls in enumerate(CLASS_NAMES):
        files = sorted((PROCESSED_DIR / "train" / cls).glob("*.jpg"))
        # 在训练集中等间隔抽取 n_cols 张，覆盖不同拍摄条件
        idx = np.linspace(0, len(files) - 1, n_cols).round().astype(int)
        for c, k in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(Image.open(files[k]).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(zh_label(cls), fontsize=10.5, rotation=0, ha="right", va="center",
                              labelpad=10, color=TEXT_PRIMARY)
    fig.suptitle("各类别典型样本示例（训练集随机抽取，每类 5 张）", fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.95, bottom=0.01, wspace=0.04, hspace=0.06)
    savefig(fig, FIG_DIR / "fig02_class_samples.png")


# ---------------------------------------------------------------------------
# 图 3：划分后各类别样本分布
# ---------------------------------------------------------------------------
def fig_class_distribution():
    dist = pd.read_csv(DATASET_DIR / "class_distribution.csv", index_col=0)
    dist = dist.loc[CLASS_NAMES]
    splits = ["train", "val", "test"]
    split_cn = {"train": "训练集", "val": "验证集", "test": "测试集"}
    colors = {"train": BLUE, "val": ORANGE, "test": AQUA}
    x = np.arange(len(CLASS_NAMES))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    for i, sp in enumerate(splits):
        vals = dist[sp].to_numpy()
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.88, color=colors[sp], label=split_cn[sp],
                      edgecolor="white", linewidth=0.8, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 3, str(int(v)), ha="center", va="bottom",
                    fontsize=8, color=TEXT_SECONDARY)
    totals = dist["total"].to_numpy()
    for xi, t in zip(x, totals):
        ax.text(xi, max(dist.loc[CLASS_NAMES[xi], splits]) + 26, f"共 {int(t)}", ha="center",
                va="bottom", fontsize=9.2, color=TEXT_PRIMARY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{DISPLAY_NAMES[c]}" for c in CLASS_NAMES], fontsize=8.4)
    ax.set_ylabel("样本数量（张）")
    ax.set_ylim(0, dist[splits].to_numpy().max() * 1.28 + 30)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.10))
    ratio = totals.max() / totals.min()
    ax.set_title(f"划分后各类别样本分布（总计 {int(totals.sum())} 张，最多/最少≈{ratio:.2f}）",
                 loc="left", fontsize=12, fontweight="bold", pad=22)
    savefig(fig, FIG_DIR / "fig03_class_distribution.png")
    return {"total": int(totals.sum()), "max_class": CLASS_NAMES[int(totals.argmax())],
            "min_class": CLASS_NAMES[int(totals.argmin())], "imbalance_ratio": float(ratio)}


# ---------------------------------------------------------------------------
# 图 4：原始图像尺寸分布
# ---------------------------------------------------------------------------
def fig_size_distribution():
    audit = pd.read_csv(DATASET_DIR / "audit_records.csv")
    v = audit[audit["ok"] & ~audit["flag_tiny"]].copy()
    w, h = v["width"].to_numpy(), v["height"].to_numpy()
    short = np.minimum(w, h)
    aspect = w / h
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.scatter(w, h, s=10, alpha=0.35, color=BLUE, edgecolors="none", zorder=3)
    lim = max(w.max(), h.max()) * 1.05
    ax.plot([0, lim], [0, lim], linestyle="--", color=TEXT_SECONDARY, linewidth=1.0, zorder=2)
    ax.text(lim * 0.72, lim * 0.80, "宽 = 高", color=TEXT_SECONDARY, fontsize=9, rotation=36)
    ax.axhline(np.median(h), color=ORANGE, linewidth=1.0, linestyle=":", zorder=2)
    ax.axvline(np.median(w), color=ORANGE, linewidth=1.0, linestyle=":", zorder=2)
    ax.scatter([np.median(w)], [np.median(h)], s=45, color=ORANGE, zorder=4)
    ax.annotate(f"中位数 ({int(np.median(w))}, {int(np.median(h))})",
                xy=(np.median(w), np.median(h)), xytext=(np.median(w) + 35, np.median(h) - 55),
                fontsize=9, color=TEXT_PRIMARY,
                arrowprops=dict(arrowstyle="-", color=TEXT_SECONDARY, lw=0.8))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("图像宽度（像素）"); ax.set_ylabel("图像高度（像素）")
    panel_title(ax, f"(a) 宽×高散点图（n={len(v):,}）")

    ax = axes[1]
    bins = np.arange(0, short.max() + 20, 20)
    ax.hist(short, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(np.median(short), color=ORANGE, linestyle="--", linewidth=1.2, zorder=4)
    ax.text(np.median(short) + 6, ax.get_ylim()[1] * 0.86, f"中位数 {int(np.median(short))} px",
            color=TEXT_PRIMARY, fontsize=9)
    ax.set_xlabel("图像短边长度（像素）"); ax.set_ylabel("图像数量（张）")
    panel_title(ax, "(b) 短边尺寸直方图")
    fig.text(0.5, -0.02,
             f"原始有效图像共 {len(v):,} 张，出现 {v.groupby(['width', 'height']).ngroups} 种不同尺寸；"
             f"另有 1 张 1×1 像素异常图（已剔除，未画入）。",
             ha="center", fontsize=9, color=TEXT_SECONDARY)
    fig.tight_layout()
    savefig(fig, FIG_DIR / "fig04_image_size_distribution.png")
    return {"n_valid": int(len(v)), "distinct_sizes": int(v.groupby(["width", "height"]).ngroups),
            "width": {"min": int(w.min()), "median": float(np.median(w)), "max": int(w.max())},
            "height": {"min": int(h.min()), "median": float(np.median(h)), "max": int(h.max())},
            "short_side": {"min": int(short.min()), "median": float(np.median(short)), "max": int(short.max())},
            "aspect_ratio": {"min": float(aspect.min()), "median": float(np.median(aspect)),
                             "max": float(aspect.max())},
            "top5_sizes": [(f"{int(a)}x{int(b)}", int(c)) for (a, b), c in
                           v.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()]}


# ---------------------------------------------------------------------------
# 图 5：重复图像去重示例
# ---------------------------------------------------------------------------
def fig_duplicate_examples():
    audit = pd.read_csv(DATASET_DIR / "audit_records.csv")
    raw_root = DATASET_DIR / "raw"
    rem = audit[audit["decision"] == "remove"].copy()

    def raw_path(rel):
        return raw_root / rel

    # 精确重复：取 1 组
    exact = rem[rem["reason"].str.startswith("精确重复")].iloc[0]
    exact_keep_rel = re.search(r"MD5 与 (.+?) 相同", exact["reason"]).group(1)
    exact_keep = audit[audit["relpath"] == exact_keep_rel].iloc[0]
    examples = [("精确重复：MD5 完全一致", exact_keep, exact, "同一文件的不同副本")]

    # 近重复：挑选 dHash / RMSE 各不相同的 3 组
    near = rem[rem["reason"].str.startswith("近重复")].copy()
    nr = near["reason"].str.extract(r"dHash=(\d+), RMSE=([\d.]+), 颜色交集=([\d.]+)")
    near["d"], near["rmse"], near["hist"] = nr[0].astype(float), nr[1].astype(float), nr[2].astype(float)
    near["keep_rel"] = near["reason"].str.extract(r"与 (.+?) 同源")[0]
    # 按 dHash 距离去重挑选，保证示例多样
    picked, used_d = [], set()
    for pref_d in [1, 3, 4, 2]:
        cand = near[(near["d"] == pref_d) & (~near["class"].isin([p["class"] for p in picked]))]
        cand = cand[cand["hist"] >= 0.78] if len(cand[cand["hist"] >= 0.78]) else cand
        if len(cand) and pref_d not in used_d:
            picked.append(cand.iloc[0]); used_d.add(pref_d)
        if len(picked) == 3:
            break
    for p in picked:
        k = audit[audit["relpath"] == p["keep_rel"]].iloc[0]
        examples.append((f"近重复：dHash={int(p['d'])}, RMSE={p['rmse']:.2f}, 颜色交集={p['hist']:.2f}",
                         k, p, f"保留 {int(k['width'])}×{int(k['height'])}，删除 {int(p['width'])}×{int(p['height'])}"))

    n = len(examples)
    cell = 2.35
    fig, axes = plt.subplots(n, 2, figsize=(cell * 2 + 0.7, n * cell + 0.45))
    for r, (title, keep, drop, note) in enumerate(examples):
        for c, (row, tag) in enumerate([(keep, "保留"), (drop, "删除")]):
            ax = axes[r, c]
            im = Image.open(raw_path(row["relpath"])).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{tag} {row['filename']}  ({int(row['width'])}×{int(row['height'])})",
                         fontsize=8.6, color=TEXT_PRIMARY if c == 0 else CRITICAL, pad=4)
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                                   edgecolor=AQUA if c == 0 else CRITICAL, linewidth=2.2))
        axes[r, 0].set_ylabel(title, fontsize=8.8, rotation=0, ha="right", va="center", labelpad=8,
                              color=TEXT_PRIMARY)
    fig.suptitle("重复图像检测示例（左：保留样本；右：删除的副本）", fontsize=12.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.26, right=0.99, top=0.935, bottom=0.01, wspace=0.06, hspace=0.20)
    savefig(fig, FIG_DIR / "fig05_duplicate_examples.png")


# ---------------------------------------------------------------------------
# 图 6：预处理与数据增强效果对比
# ---------------------------------------------------------------------------
def _tensor_to_hwc(t):
    return denormalize(t).permute(1, 2, 0).numpy()


def fig_preprocess_augmentation(seed=42):
    eval_tf = build_eval_transform(224, 256)
    train_tf = build_train_transform("full", 224, 256)
    picks = [("apple", 0), ("banana", 3), ("strawberry", 5)]
    row_labels = ["原始图像", "确定性预处理\n(Resize256+CenterCrop224)", "随机增强 ①\n(完整训练流程)",
                  "随机增强 ②", "随机增强 ③", "随机增强 ④"]
    n_row, n_col = 6, len(picks)
    cell = 1.75
    fig, axes = plt.subplots(n_row, n_col, figsize=(n_col * cell + 1.55, n_row * cell + 0.3))
    for c, (cls, _) in enumerate(picks):
        files = sorted((PROCESSED_DIR / "train" / cls).glob("*.jpg"))
        img = Image.open(files[len(files) // 2]).convert("RGB")
        axes[0, c].imshow(img)
        axes[1, c].imshow(_tensor_to_hwc(eval_tf(img)))
        for k in range(4):
            torch_seed = seed + 100 * c + k
            import torch
            torch.manual_seed(torch_seed)
            np.random.seed(torch_seed)
            axes[2 + k, c].imshow(_tensor_to_hwc(train_tf(img)))
        for r in range(n_row):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    for r in range(n_row):
        axes[r, 0].set_ylabel(row_labels[r], fontsize=9, rotation=0, ha="right", va="center",
                              labelpad=8, color=TEXT_PRIMARY)
    fig.suptitle("预处理与数据增强效果对比（同一原图经确定性预处理与 4 次随机增强）",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.20, right=0.99, top=0.94, bottom=0.01, wspace=0.05, hspace=0.08)
    savefig(fig, FIG_DIR / "fig06_preprocess_augmentation.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fig_class_samples()
    print("[图] fig02_class_samples.png")
    cls_info = fig_class_distribution()
    print("[图] fig03_class_distribution.png", cls_info)
    size_info = fig_size_distribution()
    print("[图] fig04_image_size_distribution.png")
    fig_duplicate_examples()
    print("[图] fig05_duplicate_examples.png")
    fig_preprocess_augmentation()
    print("[图] fig06_preprocess_augmentation.png")

    summary = json.loads((DATASET_DIR / "audit_summary.json").read_text(encoding="utf-8"))
    analysis = {
        "class_distribution": cls_info,
        "split_sizes": summary["split_sizes"],
        "per_class_stats": summary["per_class_stats"],
        "size_stats": size_info,
        "raw_size_stats": summary["size_stats_raw"],
        "palette_mode_count": summary["palette_mode_count"],
        "extreme_aspect_count": summary["extreme_aspect_count"],
        "normalization": {"mean": NORM_MEAN, "std": NORM_STD},
    }
    (RES_DIR / "data_analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print("已写入 outputs/results/data_analysis.json")


if __name__ == "__main__":
    main()
