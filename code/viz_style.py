# -*- coding: utf-8 -*-
"""图表统一风格：中文字体、配色方案（经色觉友好校验的定性色板与单色顺序色带）与常用辅助函数。

配色约定（全文图表保持一致）：
  系列 1 蓝 #257de0  → 深层模型 / 训练集 / 正确预测
  系列 2 橙 #f47230  → 基线模型 / 验证集
  系列 3 青 #00b894  → 测试集 / 辅助系列
  强调 红 #dc3c3d    → 错误预测 / 警示
  混淆矩阵热图使用单一蓝色顺序色带（浅→深表示数量由少到多）。
"""
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")

# 定性色板（固定顺序，不循环）
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e3e3e3"
SURFACE = "#ffffff"
CRITICAL = "#dc3c3d"
GOOD = "#0aac23"

# 顺序色带：蓝色 100→700（浅 = 接近 0，深 = 数值大）
_BLUE_RAMP = ["#f4f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", _BLUE_RAMP)
# 发散色带：蓝 ↔ 红，中性灰为 0 点
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f7b0b0", "#e66060", "#b32626"])

CN_FONTS = ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DengXian", "DejaVu Sans"]


def apply_style():
    """全局 matplotlib 样式：中文字体、去上/右边框、浅灰网格、统一字号。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": CN_FONTS,
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#9a9a9a",
        "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def savefig(fig, path, dpi=200):
    """统一保存图片（白底、200 dpi、紧凑边距）。"""
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor=SURFACE)
    plt.close(fig)


def panel_title(ax, text):
    """子图标题：左对齐、加粗。"""
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=TEXT_PRIMARY, pad=8)
